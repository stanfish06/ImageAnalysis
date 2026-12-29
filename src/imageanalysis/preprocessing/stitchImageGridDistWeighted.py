from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabCast
from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    edgeWeights,
    firstImage,
    gridShape,
    shiftUpperleft,
    stitchedSize,
)


def stitchImageGridDistWeighted(
    upperleft: NDArray[Any], imgs: ImageGrid
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """
    Combine an image grid into a single image, averaging overlaps by edge distance.

    Empty grid positions are skipped, as in the other stitch functions (MATLAB fails on
    them in the matrix product).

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
    stitched = np.zeros(totalSize, dtype=np.float64)
    for ii in range(m):
        for jj in range(n):
            img = imgs[ii][jj]
            if img is None:
                print(f"skipping {ii} {jj}")
                continue
            leftweight, rightweight = edgeWeights(ul, ii, jj, M, N)
            upper, left = int(ul[ii, jj, 0]), int(ul[ii, jj, 1])
            # diag(leftweight) * img * diag(rightweight), in MATLAB's rounding order
            weighted = (leftweight[:, None] * img.astype(np.float64)) * rightweight
            stitched[upper : upper + M, left : left + N] += weighted

    return matlabCast(x=stitched, dtype=imclass), ul
