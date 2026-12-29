from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.approximateconvexdecomposition.separate_fused import separate_fused
from imageanalysis.approximateconvexdecomposition.visualize_nuclei_v2 import (
    visualize_nuclei_v2,
)
from imageanalysis.general.matfile import column, structArray
from imageanalysis.general.shared import (
    boundarymask,
    bwconncomp,
    bwmorph,
    im2uint8,
    imadjust,
    imclearborder,
    imopen,
    imwrite,
    regionprops,
    strel,
)
from imageanalysis.live.ilastikRead import ilastikRead
from imageanalysis.preprocessing.stitchedlim import stitchedlim
from imageanalysis.sixi.linkMasksInZ import linkMasksInZ
from imageanalysis.sixi.makeNucCytMasks import makeNucCytMasks

if TYPE_CHECKING:
    from imageanalysis.general.Metadata import Metadata

# radius of the disk that opens the ilastik-only mask
_OPEN_RADIUS = 4
# saturation for the contrast of the overlay images
_OVERLAY_TOL = 0.01
SEGMODES = ("ilastik", "cellpose", "combined")


def consolidate_cp_masks(dataDir: str | Path, barenames: list[str]) -> None:
    """
    Merge the per-slice cellpose mask PNGs of each position into one TIFF stack.

    Reads ``<prefix>_z%04d_cp_masks.png``, writes ``<prefix>_cp_masks.tif`` and moves
    the PNGs to ``cp_masks/``. Skipped when the first position's first PNG is already in
    ``cp_masks/`` and no longer in ``dataDir``.
    """
    import tifffile
    from PIL import Image

    dataDir = Path(dataDir)
    print("consolidating cellpose masks")
    outputdir = dataDir / "cp_masks"
    outputdir.mkdir(exist_ok=True)
    # if already done, do not reprocess
    first = f"{barenames[0]}_z{0:04d}_cp_masks.png"
    if not (dataDir / first).exists() and (outputdir / first).exists():
        return
    for prefix in barenames:
        listing = sorted(dataDir.glob(f"{prefix}*cp_masks.png"))
        nz = len(listing)
        print(prefix)
        print(f"nz = {nz}")
        pages = []
        for zi in range(nz):
            name = f"{prefix}_z{zi:04d}_cp_masks.png"
            pages.append(np.asarray(Image.open(dataDir / name)))
            shutil.move(dataDir / name, outputdir / name)
        if pages:
            tifffile.imwrite(
                dataDir / f"{prefix}_cp_masks.tif",
                np.stack(pages),
                photometric="minisblack",
                metadata=None,
            )


def combineSlice(
    ilastikmask: NDArray[Any],
    cpmask: NDArray[Any],
    tau1: float,
    tau2: float,
    decompopts: dict[str, Any],
    minarea: float,
    maxarea: float,
) -> NDArray[np.uint8]:
    """
    Combine the ilastik and cellpose segmentations of one z slice.

    The ilastik mask minus the cellpose objects is opened and split by
    ``separate_fused``; its objects are added to the cellpose labels, the label
    borders are cut and the objects thickened by a pixel. Objects outside
    [minarea, maxarea] pixels and objects touching the border are removed.

    MATLAB passes the cytoplasmic-mask options to ``separate_fused`` and never
    uses ``decompopts``, so its ``tau3`` stays at the default 20; the port passes
    ``decompopts`` (docs/issues.md).

    Parameters
    ----------
    ilastikmask : numpy.ndarray
        binary ilastik segmentation
    cpmask : numpy.ndarray
        cellpose label image
    tau1, tau2 : float
        relative and absolute concavity thresholds of ``separate_fused``
    decompopts : dict
        options of ``separate_fused``, e.g. 'tau3'
    minarea, maxarea : float
        object area limits in pixels

    Returns
    -------
    numpy.ndarray
        uint8 segmentation, 1 for nuclei
    """
    cpmask = np.asarray(cpmask).astype(np.uint16)
    # difference of the masks
    mask = (np.asarray(ilastikmask) != 0) & ~(cpmask > 0)
    # binary opening; imopen pads as MATLAB's binary imopen does
    seg = imopen(mask.astype(np.uint8), strel("disk", _OPEN_RADIUS)) != 0
    newseg = separate_fused(seg, tau1, tau2, decompopts)
    # combine the two masks
    L, _ = bwconncomp(newseg)
    L = np.minimum(L, np.iinfo(np.uint16).max).astype(np.uint16)
    # uint16 addition saturates
    shifted = np.minimum(
        L.astype(np.int64) + int(cpmask.max(initial=0)), np.iinfo(np.uint16).max
    )
    L = np.where(L > 0, shifted, 0).astype(np.uint16)
    finalseg = np.bitwise_or(cpmask, L)
    finalseg = (finalseg > 0) & ~boundarymask(finalseg)
    finalseg = bwmorph(finalseg, "thicken", 1)
    labels, _ = bwconncomp(finalseg)
    props = regionprops(labels, ["PixelIdxList", "Area"])
    flat = finalseg.ravel(order="F")
    for area, idx in zip(props["Area"], props["PixelIdxList"], strict=True):
        if area < minarea or area > maxarea:
            flat[idx] = False
    finalseg = flat.reshape(finalseg.shape, order="F")
    # clear objects touching the image border
    finalseg = imclearborder(finalseg)
    return finalseg.astype(np.uint8)


def combinePosition(
    dataDir: str | Path,
    barename: str,
    segmode: str,
    tau1: float,
    tau2: float,
    decompopts: dict[str, Any],
    minarea: float,
    maxarea: float,
    overlaydir: str | Path,
) -> Path:
    """
    Combine the segmentations of every z slice of one position.

    Reads ``<barename>.tif``, ``<barename>_cp_masks.tif`` and
    ``<barename>_Simple Segmentation.h5`` (as ``segmode`` needs), writes
    ``<barename>_FinalSegmentation.tif`` (one uint8 page per slice) and one overlay
    JPEG per slice to ``overlaydir``.

    Returns
    -------
    pathlib.Path
        the written segmentation stack
    """
    import tifffile

    if segmode not in SEGMODES:
        raise ValueError(f"segmode must be one of {SEGMODES}")
    fname = Path(dataDir) / barename
    imgs = np.asarray(tifffile.imread(f"{fname}.tif"))
    imgs = imgs[None] if imgs.ndim == 2 else imgs
    nz, m, n = imgs.shape
    if segmode in ("ilastik", "combined"):
        ilastikseg = ilastikRead(f"{fname}_Simple Segmentation.h5")
        ilastikseg = ilastikseg[:, :, None] if ilastikseg.ndim == 2 else ilastikseg
    else:
        ilastikseg = np.zeros((m, n, nz), dtype=np.bool_)
    if segmode in ("cellpose", "combined"):
        cpmasks = np.asarray(tifffile.imread(f"{fname}_cp_masks.tif"))
        cpmasks = cpmasks[None] if cpmasks.ndim == 2 else cpmasks
    else:
        cpmasks = np.zeros((nz, m, n), dtype=np.uint16)
    sname = Path(f"{fname}_FinalSegmentation.tif")
    pages = []
    for zi in range(nz):
        print(".", end="")
        img = imgs[zi]
        finalseg = combineSlice(
            ilastikmask=ilastikseg[:, :, zi],
            cpmask=cpmasks[zi],
            tau1=tau1,
            tau2=tau2,
            decompopts=decompopts,
            minarea=minarea,
            maxarea=maxarea,
        )
        pages.append(finalseg)
        I = imadjust(img, stitchedlim(img, _OVERLAY_TOL))
        overlay, _ = visualize_nuclei_v2(finalseg > 0, I)
        imwrite(
            im2uint8(overlay),
            Path(overlaydir) / f"{barename}_z{zi:04d}_SegOverlay.jpg",
        )
    print()
    tifffile.imwrite(sname, np.stack(pages), photometric="minisblack", metadata=None)
    return sname


def makePositionMasks(
    segname: str | Path,
    meta: Metadata,
    opts: dict[str, Any],
    zopts: dict[str, Any],
) -> tuple[
    list[dict[str, NDArray[np.int64]]],
    dict[str, NDArray[np.float64]],
    list[NDArray[np.int64]],
    NDArray[np.bool_],
]:
    """
    Make nuclear and cytoplasmic masks per z slice and link them into 3-D cells.

    Parameters
    ----------
    segname : str or pathlib.Path
        ``<prefix>_FinalSegmentation.tif`` stack
    meta : Metadata
        'xres' and 'zres'; the size comes from the stack
    opts : dict
        options of ``makeNucCytMasks``
    zopts : dict
        options of ``linkMasksInZ``

    Returns
    -------
    masks, cellData, chain
        as ``linkMasksInZ``
    bgmask : numpy.ndarray
        background mask per slice, rows x columns x z
    """
    import tifffile

    seg = np.asarray(tifffile.imread(segname)) > 0
    seg = seg[None] if seg.ndim == 2 else seg
    nz, m, n = seg.shape
    newmeta = copy.copy(meta)
    newmeta.xSize, newmeta.ySize, newmeta.nZslices = n, m, nz
    allzmasks = [
        makeNucCytMasks(seg[zi], None, {**opts, "suppressOutput": zi > 0})
        for zi in range(nz)
    ]
    masks, cellData, chain = linkMasksInZ(allzmasks, newmeta, zopts)
    bgmask = np.stack([zmasks.bgmask for zmasks in allzmasks], axis=2)
    return masks, cellData, chain, bgmask


def saveMasks(
    filename: str | Path,
    masks: list[dict[str, NDArray[np.int64]]],
    bgmask: NDArray[np.bool_],
    cellData: dict[str, NDArray[np.float64]],
) -> None:
    """
    Save ``<prefix>_masks.mat`` as MATLAB's combineSegmentations does.

    Pixel indices, ``XY``, ``nucZ`` and ``Z`` are written 1-based.
    """
    from scipy.io import savemat

    oneBased = {"XY", "nucZ", "Z"}
    savemat(
        filename,
        {
            "masks": structArray(
                [
                    {name: column(value + 1) for name, value in mask.items()}
                    for mask in masks
                ]
            ),
            "bgmask": np.asarray(bgmask, dtype=np.bool_),
            "cellData": {
                name: (value + 1 if name in oneBased else value).reshape(len(value), -1)
                for name, value in cellData.items()
            },
        },
        do_compression=True,
    )
