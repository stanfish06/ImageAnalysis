from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.util import invert

from ..general.shared import bwareaopen, imimposemin, matlabRound, strel, watershed

if TYPE_CHECKING:
    from collections.abc import Mapping


def separateFusedNuclei(
    nuclearMask: NDArray[Any], options: Mapping[str, Any] | None = None
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Separate fused nuclei in a binary image.

    Uses erosion of fused nuclei as seeds for seeded watershed within the original
    mask.

    Parameters
    ----------
    nuclearMask : numpy.ndarray
        input binary mask of nuclei; nonzero pixels are foreground
    options : mapping or None, optional
        fields:

        - minAreaStd: only objects with A > mean(A) + minAreaStd*std(A) can be
          considered fused (default 1)
        - minSolidity: only objects with solidity less than this can be considered
          fused (default off, 0.95 is good value). NOTE: this part is
          computationally expensive, set value <= 0 to turn off and speed up
        - minFusedArea: alternative to minAreaStd that is more robust to large
          numbers of fusions but requires more thought; only used with minSolidity
        - erodeSize: in pixels

    Returns
    -------
    newNuclearMask : numpy.ndarray
        mask with separated nuclei
    fusedMask : numpy.ndarray
        mask containing potentially fused nuclei
    """
    if options is None:
        options = {}
    minSolidity = options.get("minSolidity", 0)
    minAreaStd = options.get("minAreaStd", 1)

    nuclearMask = np.asarray(nuclearMask) != 0
    CC = cast("NDArray[np.int64]", label(nuclearMask, connectivity=nuclearMask.ndim))
    stats = regionprops(CC)
    area = np.array([s.area for s in stats], dtype=np.float64)
    # MATLAB std normalizes by N - 1 and returns 0 for one value (D6)
    areaStd = float(np.std(area, ddof=1)) if area.size > 1 else 0.0

    # alternative to minAreaStd that is more robus to large numbers of
    # fusions but requires more thought
    minFusedArea = (
        options["minFusedArea"]
        if "minFusedArea" in options
        else area.mean() + minAreaStd * areaStd
    )

    if "erodeSize" not in options:
        # MATLAB round on a non-negative value (D5)
        erodeSize = int(matlabRound(np.array(np.sqrt(area.mean()) / np.pi)))
        print(f"separate fused nuclei erode size:{erodeSize}")
    else:
        erodeSize = options["erodeSize"]

    if minSolidity > 0:
        convexArea = np.array([s.area_convex for s in stats], dtype=np.float64)
        fusedCandidates = (area / convexArea < minSolidity) & (area > minFusedArea)
    else:
        fusedCandidates = area > area.mean() + minAreaStd * areaStd
    sublist = [
        s.label for s, fused in zip(stats, fusedCandidates, strict=True) if fused
    ]

    fusedMask = np.isin(CC, sublist)

    # pad with foreground for erosion and background for dilation, as MATLAB does (D7)
    nucmin = cast(
        "NDArray[np.bool_]",
        ndi.binary_erosion(
            fusedMask, structure=strel(shape="disk", r=erodeSize), border_value=1
        ),
    )

    # dilation by 1 pixel because otherwise the distance on the edge is
    # zero so the mask is shrunk by 1 pixel
    outside = ~cast(
        "NDArray[np.bool_]",
        ndi.binary_dilation(
            fusedMask, structure=strel(shape="disk", r=1), border_value=0
        ),
    )
    # bwdist returns single: distance of each pixel to the nearest outside pixel
    distance = cast("NDArray[np.float64]", ndi.distance_transform_edt(~outside))
    basin = invert(distance.astype(np.float32))
    basin = imimposemin(I=basin, BW=nucmin | outside)

    L = watershed(basin)
    # MATLAB precedence: (nuclearMask & L > 1) | (nuclearMask - fusedMask)
    newNuclearMask = (nuclearMask & (L > 1)) | (
        nuclearMask.astype(np.int8) - fusedMask.astype(np.int8) != 0
    )

    newNuclearMask = bwareaopen(
        BW=newNuclearMask, P=float(matlabRound(np.array(0.2 * area.mean())))
    )
    return newNuclearMask, fusedMask
