from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import median, nanmean

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def readIntensityValues(
    img: NDArray[Any],
    masks: Sequence[Mapping[str, NDArray[np.int64]]],
    bgmask: NDArray[Any],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """
    Read out nuclear, cytoplasmic and background levels of one channel's stack.

    Parameters
    ----------
    img : numpy.ndarray
        rows x columns x z image stack of one channel (2-D for one slice)
    masks : sequence of mapping
        per cell 'nucmask' and 'cytmask': 0-based column-major pixel indices into
        the stack, as ``linkMasksInZ`` returns them
    bgmask : numpy.ndarray
        rows x columns x z background mask

    Returns
    -------
    nucLevel, cytLevel, NCratio : numpy.ndarray
        per cell mean nuclear and cytoplasmic levels, and their ratio after
        subtracting bg
    bg : float
        median over z of the median background level of each slice
    """
    # replace zero-padding with NaNs before reading out values so padding is not
    # included in averages; image must be cast to double first
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        img = img[:, :, None]
    img = np.where(img == 0, np.nan, img)
    flat = img.ravel(order="F")

    ncells = len(masks)
    nz = img.shape[2]

    nucLevel = np.full(ncells, np.nan, dtype=np.float64)
    cytLevel = np.full(ncells, np.nan, dtype=np.float64)
    for cii, mask in enumerate(masks):
        nucLevel[cii] = nanmean(flat[mask["nucmask"]])
        cytLevel[cii] = nanmean(flat[mask["cytmask"]])

    bgmask = np.asarray(bgmask) != 0
    if bgmask.ndim == 2:
        bgmask = bgmask[:, :, None]
    bgmedians = np.full(nz, np.nan, dtype=np.float64)
    for zi in range(nz):
        im = img[:, :, zi]
        bgmedians[zi] = median(im[bgmask[:, :, zi]], omitnan=True)
    bg = float(median(bgmedians, omitnan=True))

    with np.errstate(divide="ignore", invalid="ignore"):
        NCratio = (nucLevel - bg) / (cytLevel - bg)
    return nucLevel, cytLevel, NCratio, bg
