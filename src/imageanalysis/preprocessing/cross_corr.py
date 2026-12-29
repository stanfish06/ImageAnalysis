from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabCast, matlabSum


def cross_corr(
    im1: NDArray[Any], im2: NDArray[Any], dim: int, k: int | None = None
) -> tuple[int, NDArray[np.float64]]:
    """
    Overlap of two images by zero-normalized cross correlation of their edges.

    For each overlap j = 1..k, correlates the last j rows (dim 0) or columns (dim 1)
    of im1 with the first j of im2, in single precision as MATLAB.

    Parameters
    ----------
    im1 : numpy.ndarray
        first image, above (dim 0) or to the left of (dim 1) im2; 2-D
    im2 : numpy.ndarray
        second image, 2-D
    dim : int
        0 to shift along rows, 1 along columns (MATLAB: 1 and 2)
    k : int, optional
        largest overlap checked, default the size of the smaller image along dim

    Returns
    -------
    offset : int
        overlap in pixels with the largest correlation (a count, the same number as
        MATLAB's)
    corrs : numpy.ndarray
        correlation for each overlap 1..k

    Raises
    ------
    ValueError
        for color images, which MATLAB converts with rgb2gray (not ported)
    """
    im1, im2 = np.asarray(im1), np.asarray(im2)
    if im1.ndim > 2 or im2.ndim > 2:
        raise ValueError("cross_corr takes grayscale images")
    if k is None:
        k = int(min(im1.shape[dim], im2.shape[dim]))

    # stores the cross-correlation value for each shift from 1 to k
    corrs = np.full(k, np.inf, dtype=np.float64)
    for j in range(1, k + 1):
        # extract the overlapping portion of the images after shifting
        if dim == 0:
            test1, test2 = im1[im1.shape[0] - j :, :], im2[:j, :]
        else:
            test1, test2 = im1[:, im1.shape[1] - j :], im2[:, :j]
        corrs[j - 1] = float(np.sum(_centered(test1) * _centered(test2)))
    # MATLAB's max skips NaN (a flat strip has norm 0)
    return int(np.argmax(np.where(np.isnan(corrs), -np.inf, corrs))) + 1, corrs


def _centered(test: NDArray[Any]) -> NDArray[np.float32]:
    """Column-major vector minus its mean, normalized, in single precision."""
    rows = test.shape[0]
    # mean(mean(test)): column means, then their mean
    colmeans = [
        matlabSum(test[:, c].astype(np.float64)) / rows for c in range(test.shape[1])
    ]
    mean = matlabSum(np.asarray(colmeans, dtype=np.float64)) / len(colmeans)
    v = test.ravel(order="F")
    # an integer image minus a double stays integer in MATLAB, rounded and clipped
    if np.issubdtype(v.dtype, np.integer):
        centered = matlabCast(x=v.astype(np.float64) - mean, dtype=v.dtype)
    else:
        centered = v.astype(np.float64) - mean
    single = centered.astype(np.float32)
    return single / np.float32(np.linalg.norm(single))
