from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def computeLabelOverlap(
    mask1: NDArray[Any], mask2: NDArray[Any]
) -> NDArray[np.float64]:
    """
    Count the pixels each pair of labels of two label images shares.

    Parameters
    ----------
    mask1, mask2 : numpy.ndarray
        label images of the same size, labels starting from 1

    Returns
    -------
    numpy.ndarray
        overlap[i, j]: number of pixels with label i + 1 in mask1 and j + 1 in mask2
    """
    mask1 = np.asarray(mask1).astype(np.int64)
    mask2 = np.asarray(mask2).astype(np.int64)
    overlap = np.zeros((int(mask1.max(initial=0)), int(mask2.max(initial=0))))
    both = (mask1 > 0) & (mask2 > 0)
    np.add.at(overlap, (mask1[both] - 1, mask2[both] - 1), 1)
    return overlap
