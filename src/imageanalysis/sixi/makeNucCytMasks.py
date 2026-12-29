from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import (
    bwconncomp,
    bwdist,
    bwmorph,
    imclose,
    imdilate,
    imerode,
    imimposemin,
    regionprops,
    strel,
    watershed,
)

# radius of the disks that close the foreground and dilate nuclei into background
_CLOSE_RADIUS = 5
# regionprops fields -> cellData names
_NUCSTAT_FIELDS = {
    "Orientation": "nucOrientation",
    "MajorAxisLength": "nucMajorAxis",
    "MinorAxisLength": "nucMinorAxis",
    "Circularity": "nucCircularity",
}


@dataclass
class NucCytMasks:
    """
    Nuclear and cytoplasmic masks of the cells in one image (MATLAB's ``masks`` struct).

    Attributes
    ----------
    nucmask : list of numpy.ndarray
        column-major 0-based pixel indices per nucleus
    XY : numpy.ndarray
        ncells x 2 nuclear centroids (x, y), 0-based
    cytmask : list of list of numpy.ndarray
        cytmask[z][cell]: cytoplasmic pixel indices per foreground slice and cell;
        empty without cytoplasmic levels
    bgmask : numpy.ndarray
        background mask
    fgmask : numpy.ndarray or None
        foreground mask per slice, None without a foreground segmentation
    nucmaskraw : numpy.ndarray
        nuclear segmentation before shrinking
    nucstats : list of dict
        per nucleus 'nucOrientation', 'nucMajorAxis', 'nucMinorAxis',
        'nucCircularity'
    """

    nucmask: list[NDArray[np.int64]]
    XY: NDArray[np.float64]
    cytmask: list[list[NDArray[np.int64]]]
    bgmask: NDArray[np.bool_]
    fgmask: NDArray[Any] | None
    nucmaskraw: NDArray[Any]
    nucstats: list[dict[str, float]] = field(default_factory=list)


def makeNucCytMasks(
    nucseg: NDArray[Any],
    fgseg: NDArray[Any] | None = None,
    opts: dict[str, Any] | None = None,
) -> NucCytMasks:
    """
    Make nuclear, cytoplasmic and background masks from a nuclear segmentation.

    The cytoplasm of each cell is its watershed region of the distance to the
    dilated nuclei, inside that dilation, outside the nuclei (or their margin), the
    junk and, per foreground slice, the background.

    Parameters
    ----------
    nucseg : numpy.ndarray
        2-D binary nuclear segmentation
    fgseg : numpy.ndarray or None
        foreground segmentation, 2-D or one slice per z; None uses the inverse of
        the dilated nuclear mask as background
    opts : dict, optional
        'nucShrinkage' (0): pixels to shrink the nuclei by;
        'cytoSize' (10): width of the cytoplasmic annulus in pixels;
        'cytoMargin' (0): margin between nucleus and annulus, negative to erode;
        'bgMargin' (2): erosion of the foreground and background masks;
        'junkmask': 2-D or per-slice mask excluded from cytoplasm and background;
        'cytoplasmicLevels' (False): make cytoplasmic masks;
        'suppressOutput' (False)

    Returns
    -------
    NucCytMasks
    """
    opts = dict(opts or {})
    opts.setdefault("nucShrinkage", 0)
    opts.setdefault("cytoSize", 10)
    opts.setdefault("cytoMargin", 0)
    opts.setdefault("bgMargin", 2)
    opts.setdefault("cytoplasmicLevels", False)
    junkmask = opts.get("junkmask")
    suppressOutput = opts.get("suppressOutput", False)

    nucseg = np.asarray(nucseg)
    fgmask: NDArray[Any] | None
    if fgseg is None:
        if not suppressOutput:
            warnings.warn(
                "using inverse dilated nuclear mask as background",
                UserWarning,
                stacklevel=2,
            )
        nz = 1
        bgmask = ~imdilate(nucseg, strel("disk", _CLOSE_RADIUS))
        fgmask = None
    else:
        fgseg = np.asarray(fgseg)
        if fgseg.ndim == 2:
            fgseg = fgseg[:, :, None]
        nz = fgseg.shape[2]
        # common background mask: no pixel that is foreground in any z slice
        fgsegmip = fgseg.sum(axis=2) > 0
        bgmask = imerode(
            ~imclose(BW=fgsegmip, se=strel("disk", _CLOSE_RADIUS)),
            strel("disk", opts["bgMargin"]),
        )
        fgmask = np.zeros(fgseg.shape, dtype=fgseg.dtype)
        for zi in range(nz):
            mask = imclose(BW=fgseg[:, :, zi], se=strel("disk", _CLOSE_RADIUS))
            fgmask[:, :, zi] = imerode(mask, strel("disk", opts["bgMargin"]))

    # exclude junk from the background mask
    if junkmask is not None:
        junkmask = np.asarray(junkmask) != 0
        bgmask = bgmask & ~(junkmask.reshape(*junkmask.shape[:2], -1).sum(axis=2) > 0)

    nucmaskraw = nucseg
    nucmask = nucseg != 0

    # make cytoplasmic mask
    cytmask: list[list[NDArray[np.int64]]] = []
    L = np.zeros(nucmask.shape, dtype=np.int64)
    if opts["cytoplasmicLevels"]:
        if opts["cytoMargin"] > 0:
            nucmaskmarg = imdilate(nucmask, strel("disk", opts["cytoMargin"]))
        else:
            nucmaskmarg = imerode(nucmask, strel("disk", -opts["cytoMargin"]))
        # watershedding inside the dilation
        dilated = imdilate(
            nucmask, strel("disk", opts["cytoSize"] + opts["cytoMargin"])
        )
        basin = imimposemin(I=bwdist(BW=dilated), BW=nucmask)
        L = watershed(A=basin)
        npidxlist = regionprops(L, ["PixelIdxList"])["PixelIdxList"]
        # column-major, as the pixel index lists
        dilatedF = dilated.ravel(order="F")
        margF = nucmaskmarg.ravel(order="F")
        rawF = (nucmaskraw != 0).ravel(order="F")
        nucF = nucmask.ravel(order="F")
        cytmask = [[] for _ in range(nz)]
        for CCPIL in npidxlist:
            # remove things that are the same across z slices first
            CCPIL = CCPIL[dilatedF[CCPIL]]  # exclude outside dilated nuclei
            if opts["cytoMargin"] != 0:
                CCPIL = CCPIL[~margF[CCPIL]]  # exclude margin around nuclei
            else:
                CCPIL = CCPIL[~rawF[CCPIL]]  # exclude nuclei before cleanup
                CCPIL = CCPIL[~nucF[CCPIL]]  # exclude nuclei
            # exclude junk if junkmask is segmented on the MIP
            if junkmask is not None and junkmask.ndim == 2:
                CCPIL = CCPIL[~junkmask.ravel(order="F")[CCPIL]]
            # for each z slice, only keep the part of the cyt mask that is
            # segmented as foreground in that slice
            for zi in range(nz):
                ccpil = CCPIL
                if fgmask is not None:
                    ccpil = ccpil[fgmask[:, :, zi].ravel(order="F")[ccpil] != 0]
                # if junkmask is segmented across z slices, exclude junk here
                if (
                    junkmask is not None
                    and junkmask.ndim == 3
                    and junkmask.shape[2] == nz
                    and nz > 1
                ):
                    ccpil = ccpil[~junkmask[:, :, zi].ravel(order="F")[ccpil]]
                cytmask[zi].append(ccpil)

    # shrink instead of erode to preserve number of connected components to not
    # introduce mismatch between nuclear and cytoplasmic mask
    if opts["nucShrinkage"] > 0:
        nucmask = bwmorph(nucmask, "shrink", opts["nucShrinkage"])

    labels, _ = bwconncomp(nucmask)
    stats = regionprops(labels, ["PixelIdxList", "Centroid", *_NUCSTAT_FIELDS])
    nucPixels: list[NDArray[np.int64]] = stats["PixelIdxList"]
    ncells = len(nucPixels)
    XY = np.vstack(stats["Centroid"]).astype(np.float64) if ncells else np.zeros((0, 2))

    if opts["cytoplasmicLevels"]:
        # shuffle cytoplasmic masks to be in the same order as nuclear masks
        LF = L.ravel(order="F")
        cytPixelLists: list[list[NDArray[np.int64]]] = [[] for _ in range(nz)]
        for cellidx in range(ncells):
            nucidxs = np.unique(LF[nucPixels[cellidx]])
            if nucidxs.size != 1:
                raise RuntimeError("nucleus overlaps several watershed regions")
            # double check that indexing for cyto pixel indices works
            ind = (
                np.unique(LF[cytmask[0][cellidx]]) if cellidx < len(cytmask[0]) else []
            )
            if len(ind) and np.all(ind != cellidx + 1):
                raise RuntimeError("cytCC indexing is wrong")
            for zi in range(nz):
                cytPixelLists[zi].append(cytmask[zi][int(nucidxs[0]) - 1])
        cytmask = cytPixelLists

    # rename fields to match what we usually use in cellData
    nucstats = [
        {target: float(stats[source][ii]) for source, target in _NUCSTAT_FIELDS.items()}
        for ii in range(ncells)
    ]
    return NucCytMasks(
        nucmask=nucPixels,
        XY=XY,
        cytmask=cytmask,
        bgmask=np.asarray(bgmask, dtype=np.bool_),
        fgmask=fgmask,
        nucmaskraw=nucmaskraw,
        nucstats=nucstats,
    )
