from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    firstImage,
    gridShape,
    shiftUpperleft,
    stitchedSize,
)


def stitchImageGrid(
    upperleft: NDArray[Any], imgs: ImageGrid
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """
    Combine an image grid into a single image, taking the maximum in overlaps.

    MATLAB assumes square images and uses the number of rows for both dimensions;
    the port uses the number of rows and of columns (docs/issues.md).

    Parameters
    ----------
    upperleft : numpy.ndarray
        m x n x 2 upper left corners (row, column), as ``registerImageGrid_v3``
        returns them
    imgs : grid of numpy.ndarray
        images, rows and columns corresponding to the grid; None for no image

    Returns
    -------
    stitched : numpy.ndarray
        combined image in the class of the first image
    upperleft : numpy.ndarray
        corners shifted so that the smallest row and column are 0
    """
    ul = shiftUpperleft(upperleft)
    # not all positions on grid have to contain an image, so find the first one
    first = firstImage(imgs)
    M, N = first.shape[:2]
    stitched = np.zeros(stitchedSize(ul, M, N), dtype=first.dtype)
    m, n = gridShape(imgs)
    for i in range(m):
        for j in range(n):
            img = imgs[i][j]
            if img is None:
                print(f"skipping {i} {j}")
                continue
            r, c = int(ul[i, j, 0]), int(ul[i, j, 1])
            region = stitched[r : r + M, c : c + N]
            stitched[r : r + M, c : c + N] = np.maximum(region, img)
    return stitched, ul
