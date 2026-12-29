from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.segmentation import clear_border

from ..general.shared import bwareaopen, strel
from .separateFusedNuclei import separateFusedNuclei

if TYPE_CHECKING:
    from collections.abc import Mapping

_DEFAULT_OPTIONS = {
    "minArea": 100,
    "openSize": 5,
    "separateFused": True,
    "clearMinSolidity": 0,
    "fillholes": True,
}


def nuclearCleanup(
    nuclearMask: NDArray[Any], options: Mapping[str, Any] | None = None
) -> NDArray[np.bool_]:
    """
    Clean up nuclear mask.

    Parameters
    ----------
    nuclearMask : numpy.ndarray
        input binary mask of nuclei; nonzero pixels are foreground
    options : mapping
        fields:

        - minArea: remove junk smaller than this (in pixels), default 100
        - openSize: disk radius for imopen strel, default 5
        - separateFused: boolean, default True
        - clearBorder: boolean, required (MATLAB has no default either)
        - clearMinSolidity: delete objects that have solidity smaller than this
          value, default 0 (off)
        - fillholes: boolean, default True

        and the options of ``separateFusedNuclei`` (minAreaStd, minFusedArea,
        minSolidity, erodeSize), passed through.

    Returns
    -------
    numpy.ndarray
        clean mask
    """
    # merge into a copy: MATLAB structs are passed by value
    options = {**_DEFAULT_OPTIONS, **(options or {})}

    nuclearMask = np.asarray(nuclearMask) != 0
    if options["clearMinSolidity"] > 0:
        CC = cast(
            "NDArray[np.int64]", label(nuclearMask, connectivity=nuclearMask.ndim)
        )
        stats = regionprops(CC)
        area = np.array([s.area for s in stats], dtype=np.float64)
        convexArea = np.array([s.area_convex for s in stats], dtype=np.float64)
        deletables = area / convexArea < options["clearMinSolidity"]
        sublist = [s.label for s, d in zip(stats, deletables, strict=True) if d]
        nuclearMask = nuclearMask & ~np.isin(CC, sublist)

    nuclearMask = bwareaopen(BW=nuclearMask, P=options["minArea"] / 5)
    # imopen: erosion then dilation, each padded as MATLAB pads it (D7)
    se = strel(shape="disk", r=options["openSize"])
    nuclearMask = cast(
        "NDArray[np.bool_]",
        ndi.binary_dilation(
            ndi.binary_erosion(nuclearMask, structure=se, border_value=1),
            structure=se,
            border_value=0,
        ),
    )
    # fill smaller holes that can appear in nuclear segmentation:
    nuclearMask = ~bwareaopen(BW=~nuclearMask, P=options["minArea"] / 5)

    if options["separateFused"] and nuclearMask.sum() > 0:
        nuclearMask, _ = separateFusedNuclei(nuclearMask=nuclearMask, options=options)
    # no default, as in MATLAB: a missing clearBorder raises KeyError
    if options["clearBorder"]:
        nuclearMask = cast("NDArray[np.bool_]", clear_border(nuclearMask))
    if options["fillholes"]:
        # holes: background not 4-connected to the border, as imfill(BW, 'holes')
        nuclearMask = cast("NDArray[np.bool_]", ndi.binary_fill_holes(nuclearMask))
    return bwareaopen(BW=nuclearMask, P=options["minArea"])
