from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    checkerboard,
    drawRows,
    edgeWeights,
    firstImage,
    gridShape,
    newRandomState,
    shiftUpperleft,
    stitchedSize,
)


def randomIndicesDistWeighted(
    upperleft: NDArray[Any], ims: ImageGrid, rng: np.random.RandomState | None = None
) -> NDArray[np.int64]:
    """
    Find random indices for stitching overlapping images, weighted by edge distance.

    Each tile goes into one of four layers in a checkerboard pattern, weighted by
    ``edgeWeights``. Pixels with one nonzero weight take that tile's layer; pixels
    with more than one draw a layer from the normalized weights, one uniform number
    per pixel in column-major order (MATLAB calls ``drawmnrnd`` in a loop). Covered
    pixels without a nonzero weight (where the ramps reach 0) take the first layer
    covering them. MATLAB gives layer 1 to every pixel without full weight from one
    tile, so seam pixels can come from a layer with no tile there (black pixels).

    Parameters
    ----------
    upperleft : numpy.ndarray
        m x n x 2 upper left corners from ``registerImageGrid_v3``
    ims : grid of numpy.ndarray
        images, rows and columns corresponding to the grid; None for no image
    rng : numpy.random.RandomState or None
        generator; RandomState(seed) reproduces MATLAB's ``rng(seed, 'twister')``

    Returns
    -------
    numpy.ndarray
        zidxs: 0-based layer of each pixel of the stitched image, -1 where the draw
        failed (NaN in MATLAB)
    """
    ul = shiftUpperleft(upperleft)
    M, N = firstImage(ims).shape[:2]  # image size
    totalSize = stitchedSize(ul, M, N)

    m, n = gridShape(ims)
    Z = checkerboard(m, n)
    W = np.zeros((*totalSize, 4), dtype=np.float64)
    # tiles covering each pixel, per layer
    C = np.zeros((*totalSize, 4), dtype=np.bool_)
    for ii in range(m):
        for jj in range(n):
            if ims[ii][jj] is not None:
                upper, left = int(ul[ii, jj, 0]), int(ul[ii, jj, 1])
                leftweight, rightweight = edgeWeights(ul, ii, jj, M, N)
                W[upper : upper + M, left : left + N, Z[ii, jj]] = np.outer(
                    leftweight, rightweight
                )
                C[upper : upper + M, left : left + N, Z[ii, jj]] = True
            else:
                print(f"skipping {ii} {jj}")

    # z index of max weight at each pixel
    Wi = W.argmax(axis=2)
    numinds = (W > 0).sum(axis=2)  # number of nonzero weights at each pixel

    # zidxs keeps track of the index to use at each pixel in the large image: the
    # first covering layer, or the layer of the largest weight where there is one
    zidxs = C.argmax(axis=2).astype(np.int64)
    weighted = numinds >= 1
    zidxs[weighted] = Wi[weighted]

    # use (weighted) random sampling for the other pixels, in column-major order
    col, row = np.nonzero((numinds > 1).T)
    q = newRandomState(rng).random_sample(row.size)
    zidxs[row, col] = drawRows(P=W[row, col, :], q=q)
    return zidxs
