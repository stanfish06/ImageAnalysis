from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from .shared import (
    bwconncomp,
    bwdist,
    bwmorph,
    imclose,
    imdilate,
    imerode,
    imimposemin,
    imopen,
    regionprops,
    strel,
    watershed,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .Position import Position

NUCLEAR_PROPERTIES = (
    "Area",
    "Centroid",
    "PixelIdxList",
    "Orientation",
    "MajorAxisLength",
    "MinorAxisLength",
    "Circularity",
)


def isempty(value: Any) -> bool:
    """MATLAB ``isempty``; None stands for MATLAB's []."""
    return value is None or np.size(value) == 0


def _plane(stack: NDArray[Any], ti: int) -> NDArray[Any]:
    """``stack(:,:,ti)``: a 2-D array is its own first plane."""
    return stack if stack.ndim == 2 and ti == 0 else stack[:, :, ti]


def _erode(BW: NDArray[Any], r: float) -> NDArray[np.bool_]:
    """Binary ``imerode(BW, strel('disk', r))`` (D1, D7)."""
    return imerode(BW, strel("disk", r))


def _dilate(BW: NDArray[Any], r: float) -> NDArray[np.bool_]:
    """Binary ``imdilate(BW, strel('disk', r))`` (D1, D7)."""
    return imdilate(BW, strel("disk", r))


def matlabMedian(values: NDArray[Any]) -> Any:
    """
    MATLAB ``median`` of a vector, keeping integer classes.

    For an even count of integers MATLAB averages the two middle values in the integer
    class, so the result rounds half away from zero.
    """
    values = np.sort(np.asarray(values).ravel())
    n = values.size
    if n == 0:
        # median([]) is NaN, which an integer class stores as 0
        return (
            values.dtype.type(0) if np.issubdtype(values.dtype, np.integer) else np.nan
        )
    if n % 2:
        return values[n // 2]
    a, b = float(values[n // 2 - 1]), float(values[n // 2])
    if np.issubdtype(values.dtype, np.integer):
        return values.dtype.type(np.floor((a + b) / 2 + 0.5))
    return (a + b) / 2


def extractDataOptions(
    position: Position, dataDir: str | Path, opts: Mapping[str, Any] | None
) -> dict[str, Any]:
    """
    Fill in the defaults of the ``extractData`` options.

    ``dataChannels`` defaults to every channel, ``0..nChannels-1`` (MATLAB's
    ``1:nChannels`` skips channel 0 and names a channel that does not exist).
    """
    # copy: MATLAB structs are passed by value
    opts = dict(opts or {})
    nChannels = position.nChannels or 0
    if "dataChannels" not in opts:
        opts["dataChannels"] = list(range(nChannels))
    opts["dataChannels"] = [int(c) for c in np.atleast_1d(opts["dataChannels"])]
    if "tMax" not in opts or opts["tMax"] > position.nTime:
        opts["tMax"] = position.nTime
    opts["tMax"] = int(opts["tMax"])
    if isempty(opts.get("NCRcutoff")):
        opts["NCRcutoff"] = np.full(len(opts["dataChannels"]), np.inf)
    opts.setdefault(
        "cleanupOptions",
        {"separateFused": True, "clearBorder": True, "minAreaStd": 1, "minSolidity": 0},
    )
    opts.setdefault("nucShrinkage", 0)
    opts.setdefault("cytoplasmicLevels", False)
    opts.setdefault("cytoSize", 10)
    opts.setdefault("cytoMargin", 0)
    opts.setdefault("bgMargin", 2)
    opts.setdefault("imopenBGsub", None)
    opts.setdefault("segmentationDir", dataDir)
    opts.setdefault("MIPidxDir", None)
    if "_MIP" in (position.filenameFormat or "") and not isempty(opts["MIPidxDir"]):
        raise ValueError(
            "cannot use MIP instead of z-stack data and use MIPidx at the same time, "
            "remove MIPidxDir from options"
        )
    opts.setdefault("keepPixelIdxs", False)
    return opts


def loadSegmentations(
    position: Position, opts: Mapping[str, Any], allChannels: list[int]
) -> tuple[list[NDArray[Any] | None], NDArray[np.bool_] | None, int]:
    """
    Load the segmentation of every channel in ``allChannels``.

    Returns
    -------
    tuple
        segmentations in the order of ``allChannels`` (None where missing), the
        junk mask (class 3 of the nuclear segmentation) or None, and the position of
        the nuclear channel in ``allChannels``
    """
    seg: list[NDArray[Any] | None] = [None] * len(allChannels)
    for ci, channel in enumerate(allChannels):
        if channel != position.nucChannel:
            channelSeg = position.loadSegmentation(opts["segmentationDir"], channel)
            # binarize if only two classes
            if channelSeg is not None and "segFG" in opts:
                channelSeg = channelSeg == opts["segFG"]
            seg[ci] = channelSeg
    nucChannelIdx = allChannels.index(position.nucChannel)
    junkmask: NDArray[np.bool_] | None = None
    if "nuclearSegmentation" in opts:
        nucSeg = np.asarray(opts["nuclearSegmentation"])
        nSlices = nucSeg.shape[2] if nucSeg.ndim > 2 else 1
        if nSlices != position.nTime:
            raise ValueError(
                "slice number of nuclear segmentation doesnt match number of time points"
            )
        seg[nucChannelIdx] = nucSeg
    else:
        nucSeg = position.loadSegmentation(opts["segmentationDir"], position.nucChannel)
        if nucSeg is not None:
            # junk class anywhere in the stack (MATLAB tests the row of column
            # maxima of the last frame, true only when every column reaches class 3)
            if nucSeg.max() == 3:
                junkmask = nucSeg == 3
            # no default for segFG, as in MATLAB: a missing segFG raises KeyError
            nucSeg = nucSeg == opts["segFG"]
        seg[nucChannelIdx] = nucSeg
    if isempty(seg[nucChannelIdx]):
        raise ValueError("nuclear segmentation missing")
    return seg, junkmask, nucChannelIdx


def backgroundMasks(
    seg: list[NDArray[Any] | None],
    allChannels: list[int],
    opts: Mapping[str, Any],
    ti: int,
) -> tuple[NDArray[np.bool_] | None, NDArray[np.bool_] | None]:
    """
    Foreground and background masks from the ``fgChannel`` segmentation.

    The segmentation is that of channel ``fgChannel`` in ``allChannels`` (MATLAB
    reads ``seg{fgChannel + 1}``, the right channel only when the channel list starts
    at 0 without gaps).
    A segmentation that was not binarized with ``segFG`` is treated as nonzero =
    foreground, where MATLAB would close it as a grayscale image.

    Returns
    -------
    tuple
        (fgmask, bgmask), or (None, None) without ``fgChannel``
    """
    fgChannel = opts.get("fgChannel")
    fgSeg = (
        None
        if fgChannel is None or isempty(fgChannel)
        else seg[allChannels.index(int(fgChannel))]
    )
    if fgSeg is not None and not isempty(fgSeg):
        fgmask = imclose(_plane(fgSeg, ti), strel("disk", 5))
        bgmask = _erode(~fgmask, opts["bgMargin"])
        fgmask = _erode(fgmask, opts["bgMargin"])
        return fgmask, bgmask
    if ti == 0:
        warnings.warn("not using background mask", stacklevel=2)
    return None, None


def nuclearMask(
    position: Position,
    dataDir: str | Path,
    seg: list[NDArray[Any] | None],
    nucChannelIdx: int,
    opts: Mapping[str, Any],
    ti: int,
) -> tuple[NDArray[Any], NDArray[np.bool_]]:
    """
    Clean nuclear mask of one time point.

    ``nuclearCleanup`` by default, ``dirtyNuclearSegmentation`` with
    ``dirtyOptions``, or the hand-made ``nuclearSegmentation`` as it is.
    The dirty branch loads the nuclear image with ``loadImage``; ``.oib`` files, which
    MATLAB reads at once with the missing ``readStack2``, raise before this.

    Returns
    -------
    tuple
        (nucmaskraw, nucmask)
    """
    from ..preprocessing import dirtyNuclearSegmentation, nuclearCleanup

    nucmaskraw = _plane(cast("NDArray[Any]", seg[nucChannelIdx]), ti)
    if "nuclearSegmentation" not in opts and "dirtyOptions" not in opts:
        if ti == 0:
            print("using nuclearCleanup")
        nucmask = nuclearCleanup(nucmaskraw, opts["cleanupOptions"])
    elif "nuclearSegmentation" in opts:
        nucmask = nucmaskraw != 0
    else:
        print("using dirty nuclear segmentation")
        dirtyOptions = {**opts["dirtyOptions"], "mask": nucmaskraw}
        imc = position.loadImage(dataDir, position.nucChannel, ti)
        # dirtyNuclearSegmentation expects a 2D image (for creating watershed seeds)
        imc = imc.max(axis=2) if imc.ndim == 3 else imc
        nucmask = dirtyNuclearSegmentation(imc, dirtyOptions)

    if opts.get("saveCleanNucMask"):
        import tifffile

        # MATLAB appends to the full filename, extension included
        for name, mask in (("0000_seg.tif", nucmask), ("0000_segRaw.tif", nucmaskraw)):
            tifffile.imwrite(
                Path(dataDir) / (position.filename + name),
                np.asarray(mask != 0, dtype=np.uint8),
                append=ti > 0,
                compression=None,
            )
    return nucmaskraw, nucmask


def cytoplasmicMasks(
    nucmask: NDArray[np.bool_],
    nucmaskraw: NDArray[Any],
    fgmask: NDArray[np.bool_] | None,
    junkmask: NDArray[np.bool_] | None,
    opts: Mapping[str, Any],
    ti: int,
) -> tuple[NDArray[np.int64], list[NDArray[np.int64]]]:
    """
    Cytoplasmic pixels per nucleus: a watershed inside the dilated nuclei.

    Pixels outside the dilation, in the nuclei (or their margin), outside the
    foreground and in the junk mask of time point ``ti`` are excluded (MATLAB
    indexes the junk mask stack with 2-D pixel indices, so it uses the first time
    point's junk mask at every time point).

    Returns
    -------
    tuple
        the watershed label matrix L and the pixel index list of each label 1..max(L)
    """
    if opts["cytoMargin"] > 0:
        nucmaskmarg = _dilate(nucmask, opts["cytoMargin"])
    else:
        nucmaskmarg = _erode(nucmask, -opts["cytoMargin"])
    # watershedding inside the dilation
    dilated = _dilate(nucmask, opts["cytoSize"] + opts["cytoMargin"])
    basin = imimposemin(I=bwdist(BW=dilated), BW=nucmask)
    L = watershed(A=basin)

    # column-major, as the pixel index lists
    exclusions: list[tuple[NDArray[np.bool_], bool]] = [
        (dilated.ravel(order="F"), True)
    ]
    if opts["cytoMargin"] != 0:
        exclusions.append((nucmaskmarg.ravel(order="F"), False))
    else:
        exclusions.append(((nucmaskraw != 0).ravel(order="F"), False))
        exclusions.append((nucmask.ravel(order="F"), False))
    if fgmask is not None:
        exclusions.append((fgmask.ravel(order="F"), True))
    if junkmask is not None:
        exclusions.append((_plane(junkmask, ti).ravel(order="F"), False))
    lists: list[NDArray[np.int64]] = []
    for pixels in regionprops(L, ["PixelIdxList"])["PixelIdxList"]:
        for mask, keep in exclusions:
            pixels = pixels[mask[pixels] == keep]
        lists.append(pixels)
    return L, lists


def nuclearStats(
    nucmask: NDArray[np.bool_], opts: Mapping[str, Any]
) -> tuple[NDArray[np.bool_], dict[str, list[Any]]]:
    """
    Shrink the nuclear mask if asked, then measure each nucleus.

    Shrinking instead of eroding keeps the number of connected components, so
    nuclei stay matched to their cytoplasmic masks.

    Returns
    -------
    tuple
        the (shrunk) nuclear mask and ``regionprops`` of its objects in MATLAB order
    """
    if opts["nucShrinkage"] > 0:
        nucmask = bwmorph(nucmask, "shrink", opts["nucShrinkage"])
    L, _ = bwconncomp(nucmask)
    return nucmask, regionprops(L, NUCLEAR_PROPERTIES)


def alignCytoplasm(
    L: NDArray[np.int64],
    nucPixelLists: list[NDArray[np.int64]],
    cytPixelLists: list[NDArray[np.int64]],
) -> tuple[list[NDArray[np.int64]], NDArray[np.float64]]:
    """
    Order the cytoplasmic masks like the nuclei: nucleus k gets the mask of its label.

    Returns
    -------
    tuple
        cytoplasmic pixel lists and their areas, one per nucleus
    """
    Lflat = L.ravel(order="F")
    nCells = len(nucPixelLists)
    aligned: list[NDArray[np.int64]] = []
    for cellidx, nucPixels in enumerate(nucPixelLists):
        labels = np.unique(Lflat[nucPixels])
        # MATLAB's assignment errors unless the nucleus lies in one label
        if labels.size != 1:
            raise ValueError(f"nucleus {cellidx} spans watershed labels {labels}")
        ind = np.unique(Lflat[cytPixelLists[cellidx]])
        if ind.size and np.all(ind != cellidx + 1):
            raise ValueError("cytCC indexing is wrong")
        nucidx = int(labels[0])
        if not 1 <= nucidx <= nCells:
            raise ValueError(f"nucleus {cellidx} has no cytoplasmic mask")
        aligned.append(cytPixelLists[nucidx - 1])
    return aligned, np.array([p.size for p in aligned], dtype=np.float64)


def readLevels(
    position: Position,
    dataDir: str | Path,
    opts: Mapping[str, Any],
    ti: int,
    nucmask: NDArray[np.bool_],
    nucPixelLists: list[NDArray[np.int64]],
    cytPixelLists: list[NDArray[np.int64]] | None,
    bgmask: NDArray[np.bool_] | None,
    MIPidx: NDArray[Any] | None,
    previousBackground: NDArray[np.float64] | None,
) -> dict[str, Any]:
    """
    Background, nuclear and cytoplasmic levels of each data channel.

    Background is the mean of the background mask on the median z plane of the
    nuclei (weighted over their z planes with a MIPidx), the previous time
    point's value when the background mask covers 1% of the image or less, or
    the smallest positive pixel without a background mask.

    Returns
    -------
    dict
        background, nucLevel, nucZ (0-based), cytLevel, NCratio, and the
        background mask restricted to nonzero pixels
    """
    nCells = len(nucPixelLists)
    nChannels = len(opts["dataChannels"])
    out: dict[str, Any] = {
        "background": np.zeros(nChannels),
        "nucLevel": np.zeros((nCells, nChannels)),
        "nucZ": np.zeros(nCells, dtype=np.int64),
        "bgmask": bgmask,
    }
    if cytPixelLists is not None:
        out["cytLevel"] = np.zeros((len(cytPixelLists), nChannels))
        out["NCratio"] = np.zeros((len(cytPixelLists), nChannels))
    if nCells == 0:
        warnings.warn(f"------------ NO CELLS AT T = {ti}------------", stacklevel=2)
        return out

    # MIPidx holds MATLAB's 1-based z planes; without it the MIP is plane 1
    zmed = int(matlabMedian(MIPidx[nucmask])) if MIPidx is not None else 1
    for cii, channel in enumerate(opts["dataChannels"]):
        imc = position.loadImage(dataDir, channel, ti)
        if imc.ndim == 2:
            imc = imc[:, :, np.newaxis]
        # error when either size differs (MATLAB's if on the size comparison
        # errors only when both differ)
        if nucmask.shape != imc.shape[:2]:
            raise ValueError(
                f"nucmask size {nucmask.shape} does not match image size {imc.shape}"
            )
        # if no MIPidx, just use MIP
        if MIPidx is None:
            imc = imc.max(axis=2, keepdims=True)
        if not isempty(opts["imopenBGsub"]):
            print("imopen bg sub")
            opened = imopen(imc, strel("disk", opts["imopenBGsub"]))
            # opening never exceeds the image, so the subtraction stays in range
            imc = (imc - opened).astype(imc.dtype)

        background = out["background"]
        if bgmask is not None:
            imcZmed = imc[:, :, zmed - 1]
            # don't use black buffer regions around the image
            bgmask = cast("NDArray[np.bool_]", bgmask & (imcZmed > 0))
            if bgmask.sum() > bgmask.size / 100:
                if MIPidx is not None:
                    # weighted average over the z planes of the nuclei
                    vals = MIPidx[nucmask]
                    bg_est = 0.0
                    for ind in np.unique(vals):
                        weight = np.sum(vals == ind) / vals.size
                        bg_est = bg_est + weight * np.mean(
                            imc[:, :, int(ind) - 1][bgmask]
                        )
                    background[cii] = bg_est
                else:
                    background[cii] = np.mean(imcZmed[bgmask])
            elif ti > 0 and previousBackground is not None:
                background[cii] = previousBackground[cii]
            else:
                background[cii] = imcZmed.min()
        else:
            imcZmed = imc[:, :, zmed - 1]
            background[cii] = imcZmed[imcZmed > 0].min()

        for cellidx, nucPixels in enumerate(nucPixelLists):
            zi = (
                int(matlabMedian(MIPidx.ravel(order="F")[nucPixels]))
                if MIPidx is not None
                else 1
            )
            plane = imc[:, :, zi - 1].ravel(order="F")
            out["nucLevel"][cellidx, cii] = np.mean(plane[nucPixels])
            out["nucZ"][cellidx] = zi - 1
            if cytPixelLists is not None:
                # an empty cytoplasmic mask gives NaN, as MATLAB's mean([])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    C = np.mean(plane[cytPixelLists[cellidx]])
                out["cytLevel"][cellidx, cii] = C
                N = out["nucLevel"][cellidx, cii]
                bg = background[cii]
                with np.errstate(divide="ignore", invalid="ignore"):
                    out["NCratio"][cellidx, cii] = (N - bg) / (C - bg)
    out["bgmask"] = bgmask
    return out
