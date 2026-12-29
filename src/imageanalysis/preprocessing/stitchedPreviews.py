from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.readFrame import readFrame
from imageanalysis.general.shared import (
    im2uint8,
    imfilter,
    imwarp,
    imwrite,
    mat2gray,
    matlabCast,
    matlabRound,
)
from imageanalysis.preprocessing.cross_corr import cross_corr
from imageanalysis.preprocessing.registerImageGrid_v3 import registerImageGrid_v3
from imageanalysis.preprocessing.stitchedlim import stitchedlim
from imageanalysis.preprocessing.stitchImageGrid import stitchImageGrid
from imageanalysis.preprocessing.stitchImageGridDistWeighted import (
    stitchImageGridDistWeighted,
)
from imageanalysis.preprocessing.stitchImageGridWeightedAvg import (
    stitchImageGridWeightedAvg,
)
from imageanalysis.preprocessing.stitchImageMontages import (
    _writeVideo,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from imageanalysis.general.Metadata import Metadata

# gap in pixels between the tiles of a grid without a nominal overlap
_TILE_GAP = 50
# Fusion montage positions on the grid (1-based, column-major), by tiles per grid
_FUSION_POSITIONS = {
    9: np.array([[7, 2, 9], [4, 5, 6], [1, 8, 3]]),
    4: np.array([[3, 4], [1, 2]]),
}


def stitchedPreviews(
    dataDir: str | Path,
    meta: Metadata,
    options: Mapping[str, Any],
    MIPoptions: Mapping[str, Any],
) -> dict[int, list[NDArray[np.int64]]]:
    """
    Stitch the MIPs (and optionally raw stacks) of each montage, with previews.

    For each montage and channel (nuclear channel first) and time point, reads the
    MIPs of the montage positions from ``MIP/``, registers the grid on the nuclear
    channel (overlap from ``cross_corr``, corners from ``registerImageGrid_v3``),
    stitches and writes:

    - ``MIP/stitched_MIP_p%.4d_w%.4d_t%.4d.tif`` (saveStitchFullSize)
    - ``stitched_p%.4d_w%.4d_t%.4d.tif``, the stitched raw stack read from
      ``<barefname>_F<position>.ims``, and ``MIP/stitched_MIPidx_p%.4d_w%.4d_t%.4d.tif``
      (stitchStacks)
    - ``stichedPreview_p%.4d_w%.4d_initial.jpg``, ``_final.jpg`` and a video
      (more than one time point), subsampled and contrast adjusted
    - ``filenames.txt`` and ``upperleft.mat`` (MATLAB's 1-based corners)

    Deviations from MATLAB (docs/issues.md): the nominal stitched size and the
    black image for a missing MIP use the image size in meta (MATLAB: 1024);
    options['videoOptions'] is used (MATLAB ignores it); the AVI is uncompressed
    without a quality setting; Fusion montages of other than 4 or 9 tiles raise
    ValueError; the dichroic transform is read from
    options['dichroicTransformFile']; file names are written to filenames.txt as
    they are. 'weightedAvg' stitches the MIPs with stitchImageGridDistWeighted, the
    successor of stitchImageGridDistWeighted_v2 that MATLAB calls and that is no
    longer in the MATLAB repository.

    Parameters
    ----------
    dataDir : str or pathlib.Path
        folder with the raw files and the MIP folder
    meta : Metadata
        xSize, ySize, nZslices, nTime, nWells, posPerCondition, montageGridSize,
        montageOverlap
    options : mapping
        - margin: pixels cropped at each side of the full-size MIP (0)
        - montages: 0-based montages (MATLAB: 1-based), default one per well
        - ss: subsampling factor of the previews (2 up to 1024 columns, else 4)
        - saveStitchFullSize: write the stitched MIPs (False)
        - FusionMontage: montages from Fusion, one file name per colony (False)
        - dichroicCorrectionChannels: 0-based channels to correct for the CYR
          dichroic relative to BGRI ([]), with dichroicTransformFile, the path of
          preprocessing/dichroic_transform.mat
        - type: MIP file type ('MIP')
        - stitchStacks: also stitch the raw z-stacks (False)
        - videoOptions: {'format': 'mp4' or 'avi', 'FrameRate': 5}
        - nucChannel: index into MIPoptions['channels'] of the channel the grid is
          registered on (0)
        - stitchMethod: 'maximum' or 'weightedAvg'
    MIPoptions : mapping
        'channels' (0-based), 'saveidx' per channel, 'tmax' (default meta.nTime)

    Returns
    -------
    dict
        montage -> upper left corners per time point, m x n x 2 (row, column), 0-based
    """
    dataDir = Path(dataDir)
    saveStitchFullSize = bool(options.get("saveStitchFullSize", False))
    FusionMontage = bool(options.get("FusionMontage", False))
    dichroicChannels = list(
        np.atleast_1d(options.get("dichroicCorrectionChannels", []))
    )
    mtype = str(options.get("type", "MIP"))
    margin = int(options.get("margin", 0))
    montages = list(options.get("montages", range(meta.nWells)))
    stitchStacks = bool(options.get("stitchStacks", False))
    # fix: MATLAB sets the default but never reads options.videoOptions
    videoOptions = dict(options.get("videoOptions", {"format": "mp4", "FrameRate": 5}))
    nucChannel = int(options.get("nucChannel", 0))
    stitchMethod = str(options.get("stitchMethod", "maximum"))
    if stitchMethod not in ("maximum", "weightedAvg"):
        raise ValueError(f"unknown stitchMethod {stitchMethod!r}")
    # MIPs: maximum or distance-weighted average; stacks and MIPidx: maximum or
    # edge-weighted average in the image class
    stitchMIP = stitchImageGrid
    stitchStack = stitchImageGrid
    if stitchMethod == "weightedAvg":
        # fix: MATLAB calls stitchImageGridDistWeighted_v2, which the repository
        # replaced by stitchImageGridDistWeighted (same code, plus grids of one row
        # or column)
        stitchMIP = stitchImageGridDistWeighted
        stitchStack = stitchImageGridWeightedAvg

    # load dichroic correction only when it is used (MATLAB loads it always)
    tform = _dichroicTransform(options) if dichroicChannels else None

    ySize, xSize = meta.ySize or 0, meta.xSize or 0
    # subsampling factor
    ss = int(options.get("ss", 2 if xSize <= 1024 else 4))
    fullmargin = margin
    margin = int(matlabRound(np.array(margin / ss)))

    MIPfiles = sorted((dataDir / "MIP").glob(f"*{mtype}_*tif"))
    barefname = MIPfiles[0].name.split(f"_{mtype}")[0]

    montageOverlap = meta.montageOverlap
    pixelOverlap: float | None = (
        None
        if montageOverlap is None
        else float(matlabRound(np.array(xSize * montageOverlap / 100)))
    )
    # MATLAB's colon uses the first element of a vector
    if meta.posPerCondition is None:
        raise ValueError("meta.posPerCondition is not set")
    posPerCondition = int(np.atleast_1d(meta.posPerCondition)[0])

    if meta.montageGridSize is not None and np.size(meta.montageGridSize) > 0:
        gridSize = tuple(int(g) for g in np.atleast_1d(meta.montageGridSize))
    else:  # when not actually stitching
        gridSize = (int(matlabRound(np.array(posPerCondition / 2))), 2)
        montageOverlap = 0
    overlap = float(montageOverlap or 0)

    # estimated size of stitched image; fix: MATLAB assumes 1024 x 1024 images
    size = matlabRound(
        np.array(
            [
                (gridSize[0] - overlap * (gridSize[0] - 1) / 100) * ySize,
                (gridSize[1] - overlap * (gridSize[1] - 1) / 100) * xSize,
            ]
        )
    )
    stitchedSize = (int(size[0]), int(size[1]))

    # -------- colony names for Fusion ---------------------
    colbarefnames: list[str] = []
    conditionPositionFusion = np.zeros(0, dtype=np.int64)
    if FusionMontage:
        listing = sorted((dataDir / "MIP").glob("*_MIP_p0000_w0000.tif"))
        colbarefnames = [
            p.name.split("_MIP_")[0] for p in listing if "stitched" not in p.name
        ]
        montages = list(range(len(colbarefnames)))
        posPerCondition = int(np.prod(gridSize))
        if posPerCondition not in _FUSION_POSITIONS:
            # MATLAB uses conditionPositionFusion before defining it
            raise ValueError("Fusion montages are 2 x 2 or 3 x 3 grids")
        conditionPositionFusion = _FUSION_POSITIONS[posPerCondition]

    upperleft: dict[int, list[NDArray[np.int64]]] = {}
    nchannels = len(np.atleast_1d(MIPoptions["channels"]))
    channels = [int(c) for c in np.atleast_1d(MIPoptions["channels"])]
    saveidx = [bool(s) for s in np.atleast_1d(MIPoptions["saveidx"])]
    tmaxOption = MIPoptions.get("tmax")
    tmax = int(
        tmaxOption
        if tmaxOption is not None and np.size(tmaxOption)
        else meta.nTime or 1
    )

    lines: list[str] = []
    for montagenr in montages:
        if FusionMontage:
            colbarefname = colbarefnames[montagenr]
            conditionPositions = list(range(posPerCondition))
        else:
            colbarefname = barefname
            conditionPositions = list(
                range(posPerCondition * montagenr, posPerCondition * (montagenr + 1))
            )
        print(f"file : {colbarefname}")
        lines.append(f"{colbarefname} -> stitched_MIP_p{montagenr:04d}\n")
        upperleft[montagenr] = [np.zeros((0, 0, 2), dtype=np.int64)] * tmax

        channelorder = [
            nucChannel,
            *range(nucChannel),
            *range(nucChannel + 1, nchannels),
        ]
        for cii in channelorder:
            ci = channels[cii]
            print(f"-------------processing channel {ci}--------")
            preview = np.zeros(0, dtype=np.uint16)
            fullsize = (0, 0)
            for ti in range(tmax):
                print(f"processing time {ti}")
                # grid rows are MATLAB's j (second index of ind2sub), columns its i
                imgs: list[list[Any]] = [
                    [None] * gridSize[0] for _ in range(gridSize[1])
                ]
                idximgs: list[list[Any]] = [
                    [None] * gridSize[0] for _ in range(gridSize[1])
                ]
                rawimgs: list[list[list[Any]]] = [
                    [[] for _ in range(gridSize[0])] for _ in range(gridSize[1])
                ]
                for pi in conditionPositions:
                    i, j = _gridIndex(
                        pi, conditionPositions[0], gridSize, conditionPositionFusion
                    )
                    print(f"reading MIP {pi}")
                    fname = (
                        dataDir
                        / "MIP"
                        / f"{colbarefname}_{mtype}_p{pi:04d}_w{ci:04d}.tif"
                    )
                    if fname.exists():
                        img = _readPage(fname, ti)
                        if ci in dichroicChannels and tform is not None:
                            print("applying dichroic correction")
                            img = imwarp(img, tform)
                        imgs[j][i] = img
                    else:
                        warnings.warn(
                            f"channel {ci} has MIP missing for position {pi} (did you "
                            "make MIP for all channels?)",
                            UserWarning,
                            stacklevel=2,
                        )
                        # fix: MATLAB adds a 1024 x 1024 black image
                        imgs[j][i] = np.zeros((ySize, xSize), dtype=np.uint16)

                    if saveidx[cii] and stitchStacks:
                        print(f"reading MIPidx {pi}")
                        idxname = (
                            dataDir
                            / "MIP"
                            / f"{colbarefname}_MIPidx_p{pi:04d}_w{ci:04d}.tif"
                        )
                        idximgs[j][i] = _readPage(idxname, ti)

                    if stitchStacks:
                        print(f"reading raw data for stitched stack panel {pi}")
                        rawimgs[j][i] = _rawSlices(
                            dataDir,
                            colbarefname,
                            pi,
                            ci,
                            ti,
                            meta.nZslices or 1,
                            tform if ci in dichroicChannels else None,
                        )

                # -------- stitch together --------
                # register only on the first channel
                if cii == nucChannel:
                    # detect size of overlap in pixels
                    maxPixelOverlap = int(
                        matlabRound(np.array(imgs[0][0].shape[1] / 4))
                    )
                    offset, _ = cross_corr(imgs[0][0], imgs[0][1], 1, maxPixelOverlap)
                    print(f"stitching based on channel {ci}")
                    if pixelOverlap is not None:
                        if (
                            abs(offset / pixelOverlap - 1) > 0.25
                            if pixelOverlap
                            else True
                        ):
                            warnings.warn(
                                "detected pixel overlap very different from nominal "
                                "value, sticking with nominal value",
                                UserWarning,
                                stacklevel=2,
                            )
                        else:
                            pixelOverlap = float(offset)
                        # get register positions of upper left corner
                        upperleft[montagenr][ti] = registerImageGrid_v3(
                            imgs, pixelOverlap
                        )
                    else:
                        ul = np.zeros((gridSize[1], gridSize[0], 2), dtype=np.int64)
                        for pi in conditionPositions:
                            # fix: MATLAB calls ind2sgrub for Fusion montages here
                            i, j = _gridIndex(
                                pi,
                                conditionPositions[0],
                                gridSize,
                                conditionPositionFusion,
                            )
                            ul[j, i] = (
                                j * (ySize + _TILE_GAP),
                                i * (xSize + _TILE_GAP),
                            )
                        upperleft[montagenr][ti] = ul

                # CAUTION : upperleft = [y x]
                stitched, upperleft[montagenr][ti] = stitchMIP(
                    upperleft[montagenr][ti], imgs
                )

                if pixelOverlap is not None:
                    # trim to projected size
                    stitched = _trim(stitched, stitchedSize)

                # make clean preview (not for quantitative analysis)
                small = imfilter(stitched, np.ones((ss, ss)) / ss**2)[::ss, ::ss]
                if ti == 0:
                    preview = np.zeros((*small.shape, tmax), dtype=np.uint16)
                preview[: small.shape[0], : small.shape[1], ti] = small

                # -------- save fullsize stitched MIP --------
                if saveStitchFullSize:
                    if ti == 0:
                        fullsize = stitched.shape
                    tmp = _trim(stitched, fullsize)
                    tmp = tmp[
                        fullmargin : tmp.shape[0] - fullmargin,
                        fullmargin : tmp.shape[1] - fullmargin,
                    ]
                    name = f"stitched_MIP_p{montagenr:04d}_w{ci:04d}_t{ti:04d}.tif"
                    imwrite(tmp, dataDir / "MIP" / name)

                # -------- save fullsize stitched stack --------
                if stitchStacks:
                    stackfname = (
                        dataDir / f"stitched_p{montagenr:04d}_w{ci:04d}_t{ti:04d}.tif"
                    )
                    print(f"writing stitched stack {stackfname}")
                    slices = []
                    for zi in range(meta.nZslices or 1):
                        grid = [
                            [rawimgs[r][c][zi] for c in range(gridSize[0])]
                            for r in range(gridSize[1])
                        ]
                        stitchedSlice, upperleft[montagenr][ti] = stitchStack(
                            upperleft[montagenr][ti], grid
                        )
                        # trim to projected size
                        slices.append(_trim(stitchedSlice, stitchedSize))
                    _writePages(stackfname, slices)

                    # MIPidx stitching and saving
                    if saveidx[cii]:
                        stitchedidx, upperleft[montagenr][ti] = stitchStack(
                            upperleft[montagenr][ti], idximgs
                        )
                        if stitchMethod == "weightedAvg":
                            # averaged indices: clamp to the 1-based slices
                            nZ = meta.nZslices or 1
                            stitchedidx = stitchedidx.copy()
                            stitchedidx[stitchedidx > nZ] = nZ
                            stitchedidx[stitchedidx == 0] = 1
                        # MATLAB writes the index into the last uint16 slice buffer
                        tmp = slices[-1].copy()
                        rows = min(stitchedSize[0], stitchedidx.shape[0])
                        cols = min(stitchedSize[1], stitchedidx.shape[1])
                        tmp[:rows, :cols] = stitchedidx[:rows, :cols]
                        name = (
                            f"stitched_MIPidx_p{montagenr:04d}_w{ci:04d}_t{ti:04d}.tif"
                        )
                        imwrite(tmp, dataDir / "MIP" / name)

            # -------- save preview video + initial and final frame --------
            _savePreview(dataDir, preview, montagenr, ci, tmax, margin, videoOptions)

    # fix: MATLAB uses each line as an fprintf format
    (dataDir / "filenames.txt").write_text("".join(lines))
    _saveUpperleft(dataDir / "upperleft.mat", upperleft)
    return upperleft


def _gridIndex(
    pi: int,
    first: int,
    gridSize: tuple[int, ...],
    conditionPositionFusion: NDArray[np.int64],
) -> tuple[int, int]:
    """0-based (i, j) of MATLAB's [i,j] = ind2sub(gridSize, k) for position pi."""
    if conditionPositionFusion.size:
        k = int(conditionPositionFusion.ravel(order="F")[pi]) - 1
    else:
        k = pi - first
    return k % gridSize[0], k // gridSize[0]


def _readPage(fname: Path, page: int) -> NDArray[Any]:
    """Page of a multipage TIFF, as MATLAB's imread(fname, page + 1)."""
    import tifffile

    return np.asarray(tifffile.imread(fname, key=page))


def _rawSlices(
    dataDir: Path,
    colbarefname: str,
    pi: int,
    ci: int,
    ti: int,
    nz: int,
    tform: NDArray[np.float64] | None,
) -> list[NDArray[np.uint16]]:
    """Z slices of channel ci at time ti of the raw .ims file of position pi."""
    # Andor zero-pads the position number depending on the total
    for width in (2, 1, 3):
        rawfname = dataDir / f"{colbarefname}_F{pi:0{width}d}.ims"
        if rawfname.exists():
            break
    else:
        raise FileNotFoundError(f"channel {ci} has raw data missing for position {pi}")
    stack = readFrame(rawfname, [ci], ti)[:, :, 0, :]
    slices: list[NDArray[np.uint16]] = []
    for zi in range(nz):
        img = stack[:, :, zi]
        if tform is not None:
            print("applying dichroic correction")
            img = imwarp(img, tform)
        slices.append(img)
    return slices


def _trim(img: NDArray[Any], size: tuple[int, ...]) -> NDArray[np.uint16]:
    """Zero-padded or cropped to size, as uint16."""
    tmp = np.zeros(size[:2], dtype=np.uint16)
    rows, cols = min(size[0], img.shape[0]), min(size[1], img.shape[1])
    tmp[:rows, :cols] = img[:rows, :cols]
    return tmp


def _writePages(fname: Path, pages: list[NDArray[Any]]) -> None:
    """Multipage TIFF, as MATLAB's imwrite with WriteMode append."""
    import tifffile

    tifffile.imwrite(fname, np.stack(pages), photometric="minisblack", metadata=None)


def _savePreview(
    dataDir: Path,
    preview: NDArray[np.uint16],
    montagenr: int,
    ci: int,
    tmax: int,
    margin: int,
    videoOptions: Mapping[str, Any],
) -> None:
    """Contrast-adjusted first and last frame and a video of the previews."""
    # set lookup table
    MIPinTime = preview.max(axis=2)
    Ilim = stitchedlim(MIPinTime)
    # scale lim back to 16 bit range
    Imin = float(MIPinTime[MIPinTime > 0].min())
    Imax = float(matlabRound(np.array(Ilim[1] * (2**16 - 1))))
    scaled = mat2gray(preview, (Imin, Imax))
    preview = matlabCast(x=(2**16 - 1) * scaled, dtype=np.dtype(np.uint16))
    # crop
    preview = preview[
        margin : preview.shape[0] - margin, margin : preview.shape[1] - margin, :
    ]

    bareprevfname = f"stichedPreview_p{montagenr:04d}_w{ci:04d}"
    imwrite(
        im2uint8(mat2gray(preview[:, :, 0])), dataDir / f"{bareprevfname}_initial.jpg"
    )
    if tmax > 1:
        imwrite(
            im2uint8(mat2gray(preview[:, :, tmax - 1])),
            dataDir / f"{bareprevfname}_final.jpg",
        )
        # save as video; fix: MATLAB sets Quality, which uncompressed AVI lacks
        fmt = str(videoOptions.get("format", "mp4"))
        frames = [im2uint8(mat2gray(preview[:, :, ti])) for ti in range(tmax)]
        _writeVideo(
            videoname=dataDir / f"{bareprevfname}.{fmt}",
            frames=frames,
            previewFormat=fmt,
            FrameRate=float(videoOptions.get("FrameRate", 5)),
        )


def _dichroicTransform(options: Mapping[str, Any]) -> NDArray[np.float64]:
    """3 x 3 matrix of the affine2d tform in dichroic_transform.mat."""
    from matio import load_from_mat

    path = options.get("dichroicTransformFile")
    if path is None:
        raise FileNotFoundError(
            "dichroic correction needs options['dichroicTransformFile'], the path of "
            "dichroic_transform.mat (preprocessing/ in the MATLAB repository)"
        )
    tform: Any = load_from_mat(str(path))["tform"]
    T = tform.properties["any"][0, 0]["TransformationMatrix"]
    return np.asarray(T, dtype=np.float64)


def _saveUpperleft(
    fname: Path, upperleft: Mapping[int, list[NDArray[np.int64]]]
) -> None:
    """upperleft.mat as MATLAB saves it: {montage}{time}{j,i} = 1-based [y x]."""
    from scipy.io import savemat

    nmontages = max(upperleft) + 1 if upperleft else 0
    outer = np.empty((1, nmontages), dtype=object)
    for m in range(nmontages):
        times = upperleft.get(m, [])
        inner = np.empty((1, len(times)), dtype=object)
        for ti, ul in enumerate(times):
            grid = np.empty(ul.shape[:2], dtype=object)
            for r in range(ul.shape[0]):
                for c in range(ul.shape[1]):
                    grid[r, c] = (ul[r, c] + 1).astype(np.float64).reshape(1, 2)
            inner[0, ti] = grid
        outer[0, m] = inner if times else np.zeros((0, 0))
    savemat(fname, {"upperleft": outer})
