"""Python port of imageanalysis/preprocessing/applyRandomIndices.m."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    checkerboard,
    firstImage,
    gridShape,
    shiftUpperleft,
    stitchedSize,
)


def applyRandomIndices(
    upperleft: NDArray[Any], ims: ImageGrid, zidxs: NDArray[np.int64]
) -> NDArray[Any]:
    """
    Apply random indices in overlap regions to stitch a large image.

    Parameters
    ----------
    upperleft : numpy.ndarray
        m x n x 2 upper left corners from ``registerImageGrid_v3``
    ims : grid of numpy.ndarray
        images, rows and columns corresponding to the grid; None for no image
    zidxs : numpy.ndarray
        0-based layer per pixel from ``randomIndicesDistWeighted``

    Returns
    -------
    numpy.ndarray
        stitched image in the class of the first image
    """
    ul = shiftUpperleft(upperleft)
    first = firstImage(ims)
    M, N = first.shape[:2]  # image size
    imclass = first.dtype  # data type of the images (usually uint16)
    totalSize = stitchedSize(ul, M, N)

    m, n = gridShape(ims)
    Z = checkerboard(m, n)
    IS = np.zeros((4, *totalSize), dtype=imclass)
    for ii in range(m):
        for jj in range(n):
            img = ims[ii][jj]
            if img is not None:
                upper, left = int(ul[ii, jj, 0]), int(ul[ii, jj, 1])
                IS[Z[ii, jj], upper : upper + M, left : left + N] = img
            else:
                print(f"skipping {ii} {jj}")

    stitched = np.zeros(totalSize, dtype=imclass)
    for ii in range(4):
        mask = zidxs == ii
        stitched[mask] = IS[ii][mask]
    return stitched
