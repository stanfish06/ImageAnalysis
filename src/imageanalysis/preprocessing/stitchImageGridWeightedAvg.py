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


def stitchImageGridWeightedAvg(
    upperleft: NDArray[Any], imgs: ImageGrid
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """
    Combine an image grid into a single image, averaging overlaps by edge distance.

    Each tile is weighted by ramps across its overlaps, cast to the image class and
    added in that class, as MATLAB does; ``stitchImageGridDistWeighted`` adds in
    double instead. Deviations (docs/issues.md): the port uses the number of rows
    and of columns where MATLAB assumes square images, takes grids of one row or
    column (MATLAB indexes past the grid), skips empty grid positions as the other
    stitch functions, and adds tiles of every class (MATLAB adds only uint16, uint8
    and double tiles).

    Parameters
    ----------
    upperleft : numpy.ndarray
        m x n x 2 upper left corners (row, column)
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
    stitched = np.zeros(stitchedSize(ul, M, N), dtype=imclass)
    m, n = gridShape(imgs)
    for ii in range(m):
        for jj in range(n):
            img = imgs[ii][jj]
            if img is None:
                print(f"skipping {ii} {jj}")
                continue
            leftweight, rightweight = edgeWeights(ul, ii, jj, M, N)
            upper, left = int(ul[ii, jj, 0]), int(ul[ii, jj, 1])
            # leftmat*double(img)*rightmat, cast to the class of the image
            weighted = (leftweight[:, None] * img.astype(np.float64)) * rightweight
            region = stitched[upper : upper + M, left : left + N]
            if np.issubdtype(imclass, np.integer):
                tile = matlabCast(x=weighted, dtype=imclass).astype(np.float64)
                # integer addition saturates at the class limits
                total = matlabCast(x=region.astype(np.float64) + tile, dtype=imclass)
            else:
                total = (region + weighted).astype(imclass)
            stitched[upper : upper + M, left : left + N] = total
    return stitched, ul
