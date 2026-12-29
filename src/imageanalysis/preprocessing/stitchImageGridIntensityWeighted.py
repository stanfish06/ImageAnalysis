from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabCast, medfilt2
from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    firstImage,
    gridShape,
    shiftUpperleft,
    stitchedSize,
)


def stitchImageGridIntensityWeighted(
    upperleft: NDArray[Any], imgs: ImageGrid
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """
    Combine an image grid into a single image, averaging overlaps by intensity.

    Each tile's pixels are weighted by its 3 x 3 median filtered intensity. Pixels
    no tile covers divide 0 by 0 and become 0.

    Parameters
    ----------
    upperleft : numpy.ndarray
        m x n x 2 upper left corners from ``registerImageGrid_v3``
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
    first = firstImage(imgs)
    M, N = first.shape[:2]
    imclass = first.dtype
    totalSize = stitchedSize(ul, M, N)

    m, n = gridShape(imgs)
    S = np.zeros(totalSize, dtype=np.float64)  # summed matrix
    WS = np.zeros(totalSize, dtype=np.float64)  # weighted sum matrix
    for ii in range(m):
        for jj in range(n):
            tile = imgs[ii][jj]
            if tile is not None:
                upper, left = int(ul[ii, jj, 0]), int(ul[ii, jj, 1])
                img = tile.astype(np.float64)
                filtered = medfilt2(img)
                WS[upper : upper + M, left : left + N] += img * filtered
                S[upper : upper + M, left : left + N] += filtered
            else:
                print(f"skipping {ii} {jj}")

    with np.errstate(divide="ignore", invalid="ignore"):
        return matlabCast(x=WS / S, dtype=imclass), ul
