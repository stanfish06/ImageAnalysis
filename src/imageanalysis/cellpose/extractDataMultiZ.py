from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.cellpose.combineZsegmentation import combineZsegmentation
from imageanalysis.general.distinguishable_colors import distinguishable_colors
from imageanalysis.general.extractData import cytoplasmicMasks
from imageanalysis.general.shared import (
    boundarymask,
    bwconncomp,
    imadjust,
    imwrite,
    regionprops,
)
from imageanalysis.preprocessing.stitchedlim import stitchedlim

if TYPE_CHECKING:
    from collections.abc import Mapping

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.Position import CellData

# side of the corner blocks the background is taken from
_BG_BLOCK = 200
# distinguishable_colors is called on at most this many colors at a time
_COLOR_BLOCK = 9000
_DEFAULTS: dict[str, Any] = {
    # options for consolidation of cell info between z slices
    "IoU": 0.75,
    "maxZsize": 15,  # um
    "minZsize": 1,  # um
    "maxCentroidDistance": 5,  # um
    # 'useNuclearMarker': read all channels in the slice where the nuclear marker
    # is brightest; 'old'/'new': per channel, the slice where that channel is
    # brightest
    "Zmethod": "useNuclearMarker",
    "LM_as_cell": False,
}


def _prefix(fname: str) -> str:
    """Name of the file without stitcher tags and extension, as the MATLAB branches."""

    def strip(*delimiters: str) -> str:
        # strsplit on the delimiters, then join the pieces
        return re.sub("|".join(re.escape(d) for d in delimiters), "", fname)

    if "stitched_p" in fname:
        return fname[:14]
    if "FusionStitcher" in fname:
        return strip("_FusionStitcher", ".ims")
    if "_Stitched" in fname and ".tif" in fname:
        return strip("_Stitched", ".tif")
    if ".tif" in fname:
        return strip(".tif")
    if ".nd2" in fname:
        return strip(".nd2")
    return strip(".ims")


def _mean(values: NDArray[Any]) -> float:
    """MATLAB's ``mean`` of integer values: exact double sum; NaN when empty."""
    if values.size == 0:
        return float("nan")
    return float(values.sum(dtype=np.float64)) / values.size


def _background(img: NDArray[Any]) -> float:
    """Smallest mean of the nonzero pixels of the four corner blocks."""
    L = _BG_BLOCK
    # MATLAB img(1:L, end-L:end) has L rows and L+1 columns
    blocks = [
        img[:L, :L],
        img[:L, -L - 1 :],
        img[-L - 1 :, :L],
        img[-L - 1 :, -L - 1 :],
    ]
    means = [_mean(b[b > 0]) for b in blocks]
    finite = [m for m in means if not np.isnan(m)]
    # min ignores NaN
    return min(finite) if finite else float("nan")


def extractDataMultiZ(
    dataDir: str | Path, fname: str, meta: Metadata, opts: Mapping[str, Any]
) -> CellData:
    """
    Read out the cells of a z stack from per-slice nuclear segmentations.

    source: extractDataMultiZ.m

    Per z slice, reads ``<prefix>_zslices/<prefix>_w%.4d_z%.4d_FinalSegmentation.png``
    (nuclear channel, 0-based slice), separates touching labels with
    ``boundarymask``, makes cytoplasmic rings by a watershed inside the dilated nuclei,
    and measures nuclear geometry and the nuclear and cytoplasmic mean of every
    channel and the background (the smallest mean of the nonzero pixels in the four
    200-pixel corner blocks). ``combineZsegmentation`` links the slices into cells.
    Saves ``meta.mat`` in the z-slice folder, the 3-D label matrix (variable ``LM``,
    cell numbers 1..N in MATLAB's chain order) to ``<fname minus extension>_LabelMatrix3D.mat``
    and the cells on the nuclear MIP to ``<fname minus extension>_SegOverlay.jpeg``.
    MATLAB also shows the overlay with ``imshow``; the port does not draw it.

    Parameters
    ----------
    dataDir : str or pathlib.Path
        folder with the image file and its ``_zslices`` folder
    fname : str
        image file Bio-Formats can read, series 0, time point 0
    meta : Metadata
        nZslices, nChannels, nucChannel, xres and zres
    opts : mapping
        cytoSize and cytoMargin (pixels); optional IoU (0.75), maxZsize (15),
        minZsize (1), maxCentroidDistance (5, micron), Zmethod
        ('useNuclearMarker'), LM_as_cell (False: save ``LM`` as a 3-D array; True:
        as a cell of sparse slices)

    Returns
    -------
    CellData
        one row per cell; XY and nucZ 0-based
    """
    from bioio import BioImage
    from PIL import Image
    from scipy.io import savemat
    from scipy.sparse import csc_matrix

    opts = {**_DEFAULTS, **opts}
    dataDir = Path(dataDir)
    prefix = _prefix(fname)
    subDir = dataDir / f"{prefix}_zslices"
    meta.save(subDir / "meta.mat")

    nz, nChannels = meta.nZslices or 0, meta.nChannels or 0
    nucChannel = meta.nucChannel or 0
    cellData: list[dict[str, Any]] = []

    reader = BioImage(dataDir / fname)
    reader.set_scene(0)
    # MIPs computed during processing
    MIPs: list[NDArray[Any] | None] = [None] * nChannels
    imsize: tuple[int, int] = (0, 0)
    img: NDArray[Any] = np.zeros(0)
    for zi in range(nz):
        print(".", end="")
        maskname = (
            subDir / f"{prefix}_w{nucChannel:04d}_z{zi:04d}_FinalSegmentation.png"
        )
        # read in the label matrix
        mask = np.asarray(Image.open(maskname))
        imsize = (mask.shape[0], mask.shape[1])
        # binarize and remove the boundaries of objects so they can be identified
        # as connected components
        nucmask = (mask > 0) & ~boundarymask(mask) if mask.dtype != np.bool_ else mask

        # cytoplasmic masks
        _, cytLists = cytoplasmicMasks(
            nucmask=nucmask,
            nucmaskraw=nucmask,
            fgmask=None,
            junkmask=None,
            opts=opts,
            ti=0,
        )
        cytArea = np.array([p.size for p in cytLists], dtype=np.float64)

        L, _ = bwconncomp(BW=nucmask)
        nucstats = regionprops(
            L,
            [
                "Area",
                "Centroid",
                "PixelIdxList",
                "Orientation",
                "MajorAxisLength",
                "MinorAxisLength",
                "Circularity",
            ],
        )
        nCells = len(nucstats["Area"])
        data: dict[str, Any] = {
            "cytMaskArea": cytArea[:, None],
            "cytLevel": np.zeros((len(cytLists), nChannels)),
            "NCratio": np.zeros((len(cytLists), nChannels)),
            "XY": np.array(nucstats["Centroid"], dtype=np.float64).reshape(-1, 2),
            # nuclear geometry
            "nucArea": np.array(nucstats["Area"], dtype=np.float64)[:, None],
            "nucOrientation": np.array(nucstats["Orientation"])[:, None],
            "nucMajorAxis": np.array(nucstats["MajorAxisLength"])[:, None],
            "nucMinorAxis": np.array(nucstats["MinorAxisLength"])[:, None],
            "nucCircularity": np.array(nucstats["Circularity"])[:, None],
            "PixelIdxList": nucstats["PixelIdxList"],
            "nucLevel": np.zeros((nCells, nChannels)),
            "nucZ": np.zeros((nCells, 1)),
            "background": np.zeros(nChannels),
        }

        for cii in range(nChannels):
            # read image
            img = np.asarray(reader.get_image_dask_data("YX", Z=zi, C=cii, T=0))
            MIP = MIPs[cii]
            MIPs[cii] = img.copy() if MIP is None else np.maximum(MIP, img)

            bg = _background(img)
            data["background"][cii] = bg
            imgF = img.ravel(order="F")
            # image intensity of each cell in this channel and slice
            for cellidx in range(nCells):
                N = _mean(imgF[nucstats["PixelIdxList"][cellidx]])
                data["nucLevel"][cellidx, cii] = N
                data["nucZ"][cellidx] = zi
                # cytoplasmic level and NC ratio
                C = _mean(imgF[cytLists[cellidx]])
                data["cytLevel"][cellidx, cii] = C
                with np.errstate(divide="ignore", invalid="ignore"):
                    data["NCratio"][cellidx, cii] = np.float64(N - bg) / np.float64(
                        C - bg
                    )
        cellData.append(data)
    print()

    newCellData, chain = combineZsegmentation(cellData, meta, opts)

    # 3-D label matrix, cell number ii+1 in its slices
    # column-major pixel index per slice
    LMflat = np.zeros((imsize[0] * imsize[1], nz))
    for ii, cellinfo in enumerate(chain):
        for z, c in cellinfo[:, :2].astype(np.int64):
            LMflat[cellData[z]["PixelIdxList"][c], z] = ii + 1
    LM = LMflat.reshape((imsize[0], imsize[1], nz), order="F")
    # large label matrices can be saved as a cell of sparse 2-D slices
    if opts["LM_as_cell"]:
        LMcell = np.empty((1, 1, nz), dtype=object)
        for zi in range(nz):
            LMcell[0, 0, zi] = csc_matrix(LM[:, :, zi])
        savemat(dataDir / f"{fname[:-4]}_LabelMatrix3D.mat", {"LM": LMcell})
    else:
        savemat(dataDir / f"{fname[:-4]}_LabelMatrix3D.mat", {"LM": LM})

    # all cells together on the nuclear MIP
    MIP = MIPs[nucChannel]
    assert MIP is not None
    MIPd = imadjust(MIP, stitchedlim(MIP)).astype(np.float64) / np.iinfo(MIP.dtype).max

    # each cell drawn from its brightest slice
    newsegZ = np.zeros(len(chain), dtype=np.int64)
    newsegPixels: list[NDArray[np.int64]] = []
    for jj, cellinfo in enumerate(chain):
        I = int(np.argmax(np.where(np.isnan(cellinfo[:, 2]), -np.inf, cellinfo[:, 2])))
        zi, ci = int(cellinfo[I, 0]), int(cellinfo[I, 1])
        newsegZ[jj] = zi
        newsegPixels.append(cellData[zi]["PixelIdxList"][ci])
    ncomps = len(chain)
    colors = np.zeros((ncomps, 3))
    for start in range(0, ncomps, _COLOR_BLOCK):
        idxs = np.arange(start, min(ncomps, start + _COLOR_BLOCK))
        colors[idxs, :] = distinguishable_colors(idxs.size, "k")
    planes = np.zeros((3, img.size))
    # lower slices drawn last, on top
    for zi in range(nz - 1, -1, -1):
        for idx in np.flatnonzero(newsegZ == zi):
            planes[:, newsegPixels[idx]] = colors[idx, :, None]
    rgb = np.stack([p.reshape(img.shape, order="F") for p in planes], axis=2)
    overlay = 0.5 * rgb + 0.5 * MIPd[:, :, None]
    imwrite(overlay, dataDir / f"{fname[:-4]}_SegOverlay.jpeg")
    return newCellData
