from __future__ import annotations

import math
import time
import warnings
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.Metadata import Metadata
from imageanalysis.general.shared import (
    im2uint8,
    imadjust,
    imfilter,
    imwrite,
    matlabCast,
    matlabRound,
    sprintf,
)
from imageanalysis.general.xcorr2fft import xcorr2fft
from imageanalysis.preprocessing._imageGrid import newRandomState
from imageanalysis.preprocessing.applyRandomIndices import applyRandomIndices
from imageanalysis.preprocessing.flatFieldCorrection import flatFieldCorrection
from imageanalysis.preprocessing.randomIndicesDistWeighted import (
    randomIndicesDistWeighted,
)
from imageanalysis.preprocessing.registerImageGrid_nominal import (
    registerImageGrid_nominal,
)
from imageanalysis.preprocessing.registerImageGrid_v3 import registerImageGrid_v3
from imageanalysis.preprocessing.stitchedlim import stitchedlim
from imageanalysis.preprocessing.stitchImageGridDistWeighted import (
    stitchImageGridDistWeighted,
)
from imageanalysis.preprocessing.stitchImageGridIntensityWeighted import (
    stitchImageGridIntensityWeighted,
)
from imageanalysis.preprocessing.stitchImageGridRandSample import (
    stitchImageGridRandSample,
)

if TYPE_CHECKING:
    from bioio import BioImage

# microscope image file formats looked for when opts has no ext
_EXTS = (".ims", ".nd2", ".lif")
# channels with a gain matrix in correctionMats.mat (Gps), in order
_FFCHANNELS = ("405-DGRI", "488-DGRI", "561-DGRI", "640-DGRI")
_BARE = "_p%.4d_w%.4d_t%.4d.tif"
# MATLAB VideoWriter Quality 100 has no x264 equivalent; crf 10 is near lossless
_MP4_CRF = "10"


def stitchImageMontages(
    dataDir: str | Path,
    opts: Mapping[str, Any],
    rng: np.random.RandomState | None = None,
) -> NDArray[np.int64] | None:
    """
    Stitch the image grids of an experiment into one image per grid.

    Reads one file per position (or one file with a series per position for .nd2 and
    .lif), registers the tiles of each grid on the nuclear channel, stitches every
    channel and z-slice, and writes into dataDir:

    - ``stitched_p%.4d_w%.4d_t%.4d.tif``: z-stacks, uint16 (0-based grid, channel and
      time in the name)
    - ``MIP/stitched_MIP_p%.4d_w%.4d_t%.4d<mipext>``: max projections
    - ``previews/stitched_preview_p%.4d_w%.4d_t%.4d.jpg``: contrast adjusted MIPs of
      the first and last time point
    - ``previews/stitchedPreview_p%.4d_w%.4d.<previewFormat>``: subsampled time lapse
      per channel, when there is more than one time point
    - ``filenames.txt``: raw files per stitched grid
    - ``meta.mat``: updates nPositions, montageGridSize, montageOverlap,
      filenameFormat, fileNames, xSize, ySize

    If fewer files exist than the next grid needs, waits ``nseconds`` and lists the
    folder again, so stitching can run during acquisition. The overlap measured on the
    first time point of a grid is used for all its time points.

    Parameters
    ----------
    dataDir : str or pathlib.Path
        folder with the raw files and ``meta.mat``
    opts : mapping
        MATLAB's option fields; None or a missing key takes the default:

        - gridsize (required): grid (rows, columns)
        - montageOverlap (required): percent overlap between adjacent images
        - ext: image file extension; default looks for .ims, .nd2, .lif
        - nseconds: seconds to wait for new files during acquisition (60)
        - nucChannel: 0-based nuclear channel used for registration (0, with a warning)
        - ngrids: number of grids; default from the number of files or series
        - tmax: maximum number of time points (all)
        - montageFusionGrid: positions from multiMontageFusion, row by row (False)
        - snakeorder: 'leftright' or 'bottomtop' acquisition order ('leftright')
        - mipext: MIP file type, '.jpg', '.tif' or '.png' ('.jpg')
        - stitchmode: 'weightedsample', 'distweight', 'intensityweight' or
          'randomsample' ('weightedsample')
        - registrationmode: 'automatic' or 'nominal' ('automatic')
        - doFlatFieldCorrection: Nikon (.nd2) files only (False)
        - flatFieldMode: 'full' or 'darkfieldsub' ('full')
        - correctionMatsFile: path of ``correctionMats.mat`` (Python only; MATLAB
          finds it on the path in ``preprocessing/``)
        - makePreviewVideos: (True)
        - margin: pixels cropped from each side of the preview video (0)
        - ss: preview video subsampling factor (2 if meta.xSize <= 1024, else 4)
        - previewFormat: 'mp4' or 'avi' ('mp4')
        - FrameRate: preview video frames per second (5)
        - orderFromFilename: grid position from file names ending in
          ``_<column>_<row>``, 1-based, as Nikon-split images are named (False)
        - startPosition: 0-based first grid to stitch (0; MATLAB's 1)
        - bigTIFF: write BigTIFF, for stitched images over 4 GB (False)
    rng : numpy.random.RandomState or None
        generator for the 'weightedsample' and 'randomsample' modes;
        RandomState(seed) reproduces MATLAB's ``rng(seed, 'twister')``

    Returns
    -------
    numpy.ndarray or None
        upperleft of the last stitched time point, m x n x 2; None if no grid was
        stitched (MATLAB fails with an unassigned output)
    """
    from bioio import BioImage

    dataDir = Path(dataDir)
    stream = newRandomState(rng)

    # %% parse options
    mipdir = dataDir / "MIP"  # folder in which to save MIPs
    mipdir.mkdir(exist_ok=True)
    meta = Metadata.load(filename=dataDir / "meta.mat")
    previewdir = dataDir / "previews"  # folder in which to save previews
    previewdir.mkdir(exist_ok=True)

    listing: list[str] | None = None
    if opts.get("ext"):
        # manually specify the image file extension
        ext = str(opts["ext"])
    else:
        # look for files from a list of microscope image file formats
        ext = _EXTS[-1]
        for candidate in _EXTS:
            ext = candidate
            listing = _listing(dataDir=dataDir, ext=ext)
            if listing:
                break

    # amount of time in seconds to wait for updates if stitching is being done while
    # images are taken and transferred
    nseconds = float(_option(opts, "nseconds", 60))
    if "nucChannel" in opts:
        nucChannel = int(opts["nucChannel"])
    else:
        warnings.warn(
            "no nuclear channel specified, assuming first channel", stacklevel=2
        )
        nucChannel = 0
    ngridsOpt = _option(opts, "ngrids", None)
    tmax = float(_option(opts, "tmax", math.inf))
    # True if the matlab script multiMontageFusion was used to generate positions
    montageFusionGrid = bool(_option(opts, "montageFusionGrid", False))
    snakeorder = str(_option(opts, "snakeorder", "leftright"))
    mipext = str(_option(opts, "mipext", ".jpg"))
    stitchmode = str(_option(opts, "stitchmode", "weightedsample"))
    registrationmode = str(_option(opts, "registrationmode", "automatic"))

    gridsize = tuple(int(g) for g in np.asarray(opts["gridsize"]).ravel())
    ppg = gridsize[0] * gridsize[1]  # positions per grid
    montageOverlap = float(opts["montageOverlap"])  # percent overlap

    # flat field correction
    doFlatFieldCorrection = bool(_option(opts, "doFlatFieldCorrection", False))
    # type of flat field correction can be 'full' or 'darkfieldsub'
    flatFieldMode = str(_option(opts, "flatFieldMode", "full"))
    Gps: list[NDArray[np.float64]] = []
    D = np.zeros((0, 0), dtype=np.float64)
    if doFlatFieldCorrection:
        if ext != ".nd2":
            doFlatFieldCorrection = False
            warnings.warn(
                "flat field correction can only be used with Nikon files, option set "
                "to false",
                stacklevel=2,
            )
        else:
            Gps, D = _loadCorrectionMats(opts.get("correctionMatsFile"))

    # %%% preview video options %%%
    makePreviewVideos = bool(_option(opts, "makePreviewVideos", True))
    margin = float(_option(opts, "margin", 0))
    # subsampling factor -> image is reduced in size; MATLAB's [] <= 1024 is false
    ss = int(
        _option(opts, "ss", 2 if meta.xSize is not None and meta.xSize <= 1024 else 4)
    )
    margin = int(matlabRound(np.array(margin / ss)))
    previewFormat = str(_option(opts, "previewFormat", "mp4"))
    FrameRate = float(_option(opts, "FrameRate", 5))
    orderFromFilename = bool(_option(opts, "orderFromFilename", False))
    startPosition = int(_option(opts, "startPosition", 0))
    # %%% output options %%%
    # regular tiff is limited to 4GB, which might be insufficient for large grid
    # (e.g. chicken embryo); export the stitched image as bigtiff
    bigTIFF = bool(_option(opts, "bigTIFF", False))

    # %% automatic settings
    # if the number of grids/colonies is empty, determine it automatically
    seriesflag = False
    if ngridsOpt is None:
        if ext in (".nd2", ".lif"):
            listing = _listing(dataDir=dataDir, ext=ext)
            reader = BioImage(dataDir / listing[0])
            npos = len(reader.scenes)
            seriesflag = True
            if npos == 1:
                npos = len(listing)
                seriesflag = False
        else:
            if listing is None:
                # MATLAB fails on its undefined listing
                raise ValueError("set opts['ngrids'] when opts['ext'] is given")
            npos = len(listing)
        ngrids = npos / ppg
    else:
        ngrids = float(ngridsOpt)
    if seriesflag and orderFromFilename:
        # MATLAB parses an undefined or stale fname and fails
        raise ValueError("orderFromFilename needs one file per position")

    # determine order of images in a stitched grid, 0-based (row, column)
    order: list[tuple[int, int]] = []
    if not montageFusionGrid:
        if snakeorder == "leftright":
            for ii in range(gridsize[0]):
                # alternate direction for odd and even rows
                cols = range(gridsize[1])
                order += [(ii, jj) for jj in (cols[::-1] if ii % 2 == 1 else cols)]
        elif snakeorder == "bottomtop":
            for jj in range(gridsize[1]):
                rows = range(gridsize[0])
                order += [(ii, jj) for ii in (rows[::-1] if jj % 2 == 0 else rows)]
    else:
        order = [(ii, jj) for ii in range(gridsize[0]) for jj in range(gridsize[1])]
    if len(order) != ppg:
        # MATLAB leaves NaN in order and fails indexing with it
        raise ValueError(f"unknown snakeorder {snakeorder!r}")

    grid = np.full(gridsize, -1, dtype=np.int64)
    for idx, (ii, jj) in enumerate(order):
        grid[ii, jj] = idx
    print("grid layout")
    print(grid)
    print(f"number of stitched grids = {ngrids:g}")

    # update and save metadata
    if math.floor(ngrids) != ngrids:
        warnings.warn(
            f"{ngrids:g} grids: the number of positions is not a multiple of the grid "
            "size; stitching the complete grids",
            stacklevel=2,
        )
    meta.nPositions = math.floor(ngrids)
    meta.montageGridSize = (gridsize[0], gridsize[1])
    meta.montageOverlap = montageOverlap
    meta.filenameFormat = "stitched" + _BARE
    meta.fileNames = []

    listing = _listing(dataDir=dataDir, ext=ext)
    if not listing:
        # if stitching is run while acquisition is taking place & this function is
        # called before the first image file is transferred it will cause an error
        raise FileNotFoundError("no image files found")
    reader = BioImage(dataDir / listing[0])
    m, n = reader.dims.Y, reader.dims.X
    stitchedSize = _stitchedSize(gridsize, montageOverlap, m, n)
    meta.xSize = stitchedSize[1]
    meta.ySize = stitchedSize[0]
    meta.save(filename=dataDir / "meta.mat")

    # %% do stitching
    # iterate over grids; structured as a while loop instead of a for loop iterating
    # over grids for the case in which we are doing stitching as the images are
    # acquired and transferred
    upperleft: NDArray[np.int64] | None = None
    nt = 0
    with (dataDir / "filenames.txt").open("w") as fileID:
        pidx = startPosition
        while pidx + 1 <= ngrids:
            # find all the image files in the directory
            listing = _listing(dataDir=dataDir, ext=ext)
            nfiles = len(listing)
            if not seriesflag:
                print(f"{nfiles} of {ngrids * ppg:g} files found")
            # if there are at least enough images to stitch the pidx-th grid, stitch
            # that one and increment pidx
            if nfiles >= (pidx + 1) * ppg or seriesflag:
                if pidx == startPosition:
                    # assume the number of time points is the same across all files
                    reader = BioImage(dataDir / listing[0])
                    nt = int(min(reader.dims.T, tmax))
                print(f"Stitching grid #{pidx + 1} of {ngrids:g}")
                fileID.write("stitched" + sprintf(_BARE, pidx, 0, 0) + ":\n")
                upperleft = _stitchGrid(
                    reader=reader,
                    dataDir=dataDir,
                    listing=listing,
                    fileID=fileID,
                    pidx=pidx,
                    nt=nt,
                    seriesflag=seriesflag,
                    order=order,
                    gridsize=gridsize,
                    montageOverlap=montageOverlap,
                    nucChannel=nucChannel,
                    orderFromFilename=orderFromFilename,
                    registrationmode=registrationmode,
                    stitchmode=stitchmode,
                    doFlatFieldCorrection=doFlatFieldCorrection,
                    flatFieldMode=flatFieldMode,
                    Gps=Gps,
                    D=D,
                    mipdir=mipdir,
                    previewdir=previewdir,
                    mipext=mipext,
                    bigTIFF=bigTIFF,
                    makePreviewVideos=makePreviewVideos,
                    ss=ss,
                    margin=margin,
                    previewFormat=previewFormat,
                    FrameRate=FrameRate,
                    rng=stream,
                )
                fileID.write("\n")
                pidx += 1  # next grid
            # pause if there are not already enough files to stitch the next grid
            if (
                len(listing) < ngrids * ppg
                and len(listing) < (pidx + 1) * ppg
                and not seriesflag
            ):
                print("paused")
                print(datetime.now())
                fileID.flush()
                time.sleep(nseconds)
    return upperleft


def _stitchGrid(
    reader: BioImage,
    dataDir: Path,
    listing: list[str],
    fileID: Any,
    pidx: int,
    nt: int,
    seriesflag: bool,
    order: list[tuple[int, int]],
    gridsize: tuple[int, ...],
    montageOverlap: float,
    nucChannel: int,
    orderFromFilename: bool,
    registrationmode: str,
    stitchmode: str,
    doFlatFieldCorrection: bool,
    flatFieldMode: str,
    Gps: list[NDArray[np.float64]],
    D: NDArray[np.float64],
    mipdir: Path,
    previewdir: Path,
    mipext: str,
    bigTIFF: bool,
    makePreviewVideos: bool,
    ss: int,
    margin: int,
    previewFormat: str,
    FrameRate: float,
    rng: np.random.RandomState,
) -> NDArray[np.int64]:
    """Stitch every time point of grid pidx; the body of MATLAB's while loop."""
    from bioio import BioImage

    ppg = len(order)
    upperleft = np.zeros((0, 0, 2), dtype=np.int64)
    preview = np.zeros((0, 0, 0, 0), dtype=np.uint16)
    channelNames: list[str] = []
    m = n = nz = nc = 0
    pixelOverlapY = pixelOverlapX = 0
    stitchedSize = (0, 0)
    for ti in range(nt):
        print(f"t = {ti + 1} of {nt}")
        imgs: list[list[NDArray[np.uint16] | None]] = [
            [None] * gridsize[1] for _ in range(gridsize[0])
        ]
        nucmips: list[list[NDArray[np.uint16] | None]] = [
            [None] * gridsize[1] for _ in range(gridsize[0])
        ]
        for idx in range(ppg):
            # overall index of the idx-th image in the pidx-th grid
            fidx = pidx * ppg + idx
            print(".", end="", flush=True)
            fname = dataDir / listing[0]
            if seriesflag:
                # if all positions are saved as series in a single file
                reader.set_scene(fidx)
                if ti == 0 and idx == 0:
                    fileID.write(listing[0] + "\n")
            else:
                fname = dataDir / listing[fidx]
                reader = BioImage(fname)
                if ti == 0:
                    fileID.write(listing[fidx] + "\n")

            if idx == 0:
                m, n = reader.dims.Y, reader.dims.X
                nz, nc = reader.dims.Z, reader.dims.C
                if ti == 0:
                    # nominal overlap; refined below and kept for later time points
                    # (MATLAB resets it to nominal at every time point)
                    pixelOverlapY = int(matlabRound(np.array(m * montageOverlap / 100)))
                    pixelOverlapX = int(matlabRound(np.array(n * montageOverlap / 100)))
                stitchedSize = _stitchedSize(gridsize, montageOverlap, m, n)
                channelNames = _channelNames(reader=reader, seriesflag=seriesflag)

            ii, jj = order[idx]
            if orderFromFilename:
                # file names end in _<column>_<row>, 1-based
                s = Path(fname.name).stem.split("_")
                jj, ii = int(float(s[-2])) - 1, int(float(s[-1])) - 1
            # z, channel, y, x
            img = _asUint16(reader.get_image_data("ZCYX", T=ti))
            imgs[ii][jj] = img
            nucmips[ii][jj] = img[:, nucChannel].max(axis=0)
        print()

        if ti == 0:
            # double check the overlap values in pixels on the first time point
            if gridsize[0] > 1:
                ii, jj = _brightestStrip(nucmips, axis=0, overlap=pixelOverlapY)
                im1 = _tile(nucmips, ii, jj)
                im2 = _tile(nucmips, ii + 1, jj)[:pixelOverlapY, :]
                offset = int(xcorr2fft(im1[im1.shape[0] - pixelOverlapY :, :], im2)[0])
                if abs(offset / pixelOverlapY) > 0.25:
                    warnings.warn(
                        "detected pixel overlap very different from nominal value, "
                        "sticking with nominal value",
                        stacklevel=3,
                    )
                else:
                    pixelOverlapY += offset
            if gridsize[1] > 1:
                ii, jj = _brightestStrip(nucmips, axis=1, overlap=pixelOverlapX)
                im1 = _tile(nucmips, ii, jj)
                im2 = _tile(nucmips, ii, jj + 1)[:, :pixelOverlapX]
                offset = int(xcorr2fft(im1[:, im1.shape[1] - pixelOverlapX :], im2)[1])
                if abs(offset / pixelOverlapX) > 0.25:
                    warnings.warn(
                        "detected pixel overlap very different from nominal value, "
                        "sticking with nominal value",
                        stacklevel=3,
                    )
                else:
                    pixelOverlapX += offset

            # initialize a stack of subsampled images for making preview videos
            if nt > 1 and makePreviewVideos:
                smallsize = (-(-stitchedSize[0] // ss), -(-stitchedSize[1] // ss))
                preview = np.zeros((*smallsize, nc, nt), dtype=np.uint16)

        match registrationmode:
            case "automatic":
                upperleft = registerImageGrid_v3(
                    nucmips, (pixelOverlapY, pixelOverlapX)
                )
            case "nominal":
                warnings.warn(
                    "using nominal image offsets instead of automatic registration",
                    stacklevel=3,
                )
                upperleft = registerImageGrid_nominal(
                    nucmips, (pixelOverlapY, pixelOverlapX)
                )
            case _:
                # MATLAB fails on the undefined upperleft
                raise ValueError(f"unknown registrationmode {registrationmode!r}")

        zidxs = np.zeros((0, 0), dtype=np.int64)
        if stitchmode == "weightedsample":
            zidxs = randomIndicesDistWeighted(upperleft, nucmips, rng=rng)

        for ci in range(nc):
            suffix = sprintf(_BARE, pidx, ci, ti)
            fname = dataDir / ("stitched" + suffix)
            # save the MIP in the specified image file type (tif, png, jpg)
            mipname = mipdir / ("stitched_MIP" + suffix).replace(".tif", mipext)
            previewname = previewdir / ("stitched_preview" + suffix[:-4] + ".jpg")

            stitched = np.zeros((nz, *stitchedSize), dtype=np.uint16)
            for zi in range(nz):
                ims: list[list[NDArray[Any] | None]] = [
                    [None if x is None else x[zi, ci] for x in row] for row in imgs
                ]
                if doFlatFieldCorrection:
                    if flatFieldMode == "full":
                        if ci == 0 and zi == 0 and ti == 0:
                            print("using flat field correction")
                        if channelNames[ci] in _FFCHANNELS:
                            G = Gps[_FFCHANNELS.index(channelNames[ci])]
                            ims = [
                                [im for im in row]
                                for row in flatFieldCorrection(ims, G, D)
                            ]
                        else:
                            warnings.warn(
                                "cannot do flat field correction for the current "
                                "channel",
                                stacklevel=3,
                            )
                            print(f"channel name = {channelNames[ci]}")
                    elif flatFieldMode == "darkfieldsub":
                        if ci == 0 and zi == 0 and ti == 0:
                            print("subtracting dark field")
                        # MATLAB calls flatFieldBGSub, which is not in the repository
                        raise NotImplementedError(
                            "flatFieldBGSub is not in the MATLAB repository"
                        )

                match stitchmode:
                    case "distweight":
                        stitch, _ = stitchImageGridDistWeighted(upperleft, ims)
                    case "intensityweight":
                        stitch, _ = stitchImageGridIntensityWeighted(upperleft, ims)
                    case "randomsample":
                        stitch, _ = stitchImageGridRandSample(upperleft, ims, rng=rng)
                    case "weightedsample":
                        stitch = applyRandomIndices(upperleft, ims, zidxs)
                    case _:
                        # MATLAB fails on the undefined stitch
                        raise ValueError(f"unknown stitchmode {stitchmode!r}")

                # trim to projected size
                yrange = min(stitchedSize[0], stitch.shape[0])
                xrange = min(stitchedSize[1], stitch.shape[1])
                stitched[zi, :yrange, :xrange] = _asUint16(stitch[:yrange, :xrange])

            _writeStack(stitched=stitched, fname=fname, bigTIFF=bigTIFF)
            # write mip
            MIP = stitched.max(axis=0)
            if mipext == ".jpg":
                imwrite(im2uint8(MIP), mipname, quality=99)
            else:
                imwrite(MIP, mipname)

            # write preview image
            if ti in (0, nt - 1):
                imwrite(im2uint8(imadjust(MIP, stitchedlim(MIP))), previewname)
            # subsample for preview video
            if nt > 1 and makePreviewVideos:
                # average pixel values in an ss x ss box, then subsample
                small = imfilter(MIP, np.ones((ss, ss)) / ss**2)
                preview[:, :, ci, ti] = small[::ss, ::ss]

    # %%% write preview video in each channel %%%
    if nt > 1 and makePreviewVideos:
        print(f"writing preview videos for grid {pidx + 1}")
        for ci in range(nc):
            # set lookup table -> find the average intensity of the image in this
            # channel at each time, then use the image in the top 98th percentile to
            # adjust the contrast
            timepointavgs = preview[:, :, ci, :].mean(axis=(0, 1))
            I = np.argsort(-timepointavgs, kind="stable")
            Ilim = stitchedlim(preview[:, :, ci, I[math.ceil(nt / 50) - 1]])

            # crop this channel (MATLAB crops the whole stack again for every channel)
            cropped = preview[
                margin : preview.shape[0] - margin,
                margin : preview.shape[1] - margin,
                ci,
            ]
            videoname = previewdir / (
                "stitchedPreview"
                + sprintf("_p%.4d_w%.4d", pidx, ci)
                + "."
                + previewFormat
            )
            frames = [im2uint8(imadjust(cropped[:, :, t], Ilim)) for t in range(nt)]
            _writeVideo(
                videoname=videoname,
                frames=frames,
                previewFormat=previewFormat,
                FrameRate=FrameRate,
            )
    return upperleft


def _option(opts: Mapping[str, Any], name: str, default: Any) -> Any:
    """Opts[name], or default when it is missing, None or empty (MATLAB [])."""
    value = opts.get(name)
    if value is None or (
        isinstance(value, (list, tuple, np.ndarray)) and not len(value)
    ):
        return default
    return value


def _listing(dataDir: Path, ext: str) -> list[str]:
    """Names of the files in dataDir ending in ext, sorted as MATLAB's dir."""
    return sorted(p.name for p in dataDir.iterdir() if p.name.endswith(ext))


def _stitchedSize(
    gridsize: tuple[int, ...], montageOverlap: float, m: int, n: int
) -> tuple[int, int]:
    """Nominal size of a stitched grid of m x n images."""
    rows = (gridsize[0] - montageOverlap * (gridsize[0] - 1) / 100) * m
    cols = (gridsize[1] - montageOverlap * (gridsize[1] - 1) / 100) * n
    size = matlabRound(np.array([rows, cols]))
    return int(size[0]), int(size[1])


def _channelNames(reader: BioImage, seriesflag: bool) -> list[str]:
    """
    Channel names of the first series, as MATLAB's ``omeMeta.getChannelName(0, ci)``.

    'DAPI (Em)' is renamed '488-DGRI' to match the flat field channels.
    """
    scene = reader.current_scene_index
    if seriesflag:
        reader.set_scene(0)
    names = list(reader.channel_names)
    if seriesflag:
        reader.set_scene(scene)
    return ["488-DGRI" if name == "DAPI (Em)" else name for name in names]


def _asUint16(img: NDArray[Any]) -> NDArray[np.uint16]:
    """Convert to uint16 as MATLAB's assignment into a uint16 array does."""
    img = np.asarray(img)
    if img.dtype == np.uint16:
        return img
    return matlabCast(x=img.astype(np.float64), dtype=np.dtype(np.uint16))


def _tile(
    grid: list[list[NDArray[np.uint16] | None]], ii: int, jj: int
) -> NDArray[np.uint16]:
    """Image at a grid position; MATLAB fails on an empty one."""
    img = grid[ii][jj]
    if img is None:
        raise ValueError(f"no image at grid position ({ii}, {jj})")
    return img


def _brightestStrip(
    nucmips: list[list[NDArray[np.uint16] | None]], axis: int, overlap: int
) -> tuple[int, int]:
    """
    Grid position whose bottom (axis 0) or right (axis 1) strip is brightest.

    MATLAB takes the mean of each strip and the first maximum in column-major order.
    """
    m, n = len(nucmips), len(nucmips[0])
    rows, cols = (m - 1, n) if axis == 0 else (m, n - 1)
    means = np.empty((rows, cols), dtype=np.float64)
    for ii in range(rows):
        for jj in range(cols):
            x = _tile(nucmips, ii, jj)
            strip = (
                x[x.shape[0] - overlap :, :]
                if axis == 0
                else x[:, x.shape[1] - overlap :]
            )
            means[ii, jj] = strip.mean()
    # MATLAB's max skips NaN
    flat = np.where(np.isnan(means), -np.inf, means).ravel(order="F")
    I = int(np.argmax(flat))
    ii, jj = np.unravel_index(I, (rows, cols), order="F")
    return int(ii), int(jj)


def _writeStack(stitched: NDArray[np.uint16], fname: Path, bigTIFF: bool) -> None:
    """Write a z-stack as one uint16 page per slice, BigTIFF if asked."""
    import tifffile

    # MATLAB writes page by page (imwrite append, or Tiff 'w8'); one call gives
    # the same pages
    tifffile.imwrite(
        fname, stitched, photometric="minisblack", bigtiff=bigTIFF, metadata=None
    )


def _writeVideo(
    videoname: Path,
    frames: list[NDArray[np.uint8]],
    previewFormat: str,
    FrameRate: float,
) -> None:
    """
    Write grayscale frames as a video with ffmpeg.

    'avi' is uncompressed 24-bit RGB, as MATLAB's 'Uncompressed AVI'. 'mp4' is H.264;
    MATLAB's 'MPEG-4' encoder is the operating system's, so frames differ from MATLAB's
    in compression only. H.264 needs even sizes; odd sizes are padded with black.
    """
    import imageio_ffmpeg

    match previewFormat:
        case "avi":
            codec, pixfmt = "rawvideo", "bgr24"
            params: list[str] = []
        case "mp4":
            codec, pixfmt = "libx264", "yuv420p"
            params = ["-crf", _MP4_CRF, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        case _:
            raise ValueError("unknown video format")
    height, width = frames[0].shape
    writer = imageio_ffmpeg.write_frames(
        str(videoname),
        (width, height),
        pix_fmt_in="gray",
        pix_fmt_out=pixfmt,
        # imageio-ffmpeg annotates int, but passes fps on as "-r %.02f"
        fps=cast("Any", FrameRate),
        codec=codec,
        quality=cast("Any", None),  # no -qscale; crf sets the quality
        macro_block_size=1,
        output_params=params,
    )
    writer.send(None)  # start the generator
    for frame in frames:
        writer.send(np.ascontiguousarray(frame))
    writer.close()


def _loadCorrectionMats(
    correctionMatsFile: str | Path | None,
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Gain matrices Gps (one per flat field channel) and dark field D."""
    from scipy.io import loadmat

    if correctionMatsFile is None:
        raise FileNotFoundError(
            "flat field correction needs opts['correctionMatsFile'], the path of "
            "correctionMats.mat (preprocessing/ in the MATLAB repository)"
        )
    mats = loadmat(correctionMatsFile)
    Gps = [np.asarray(G, dtype=np.float64) for G in mats["Gps"].ravel()]
    return Gps, np.asarray(mats["D"], dtype=np.float64)
