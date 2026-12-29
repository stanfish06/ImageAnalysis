from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    checkerboard,
    firstImage,
    gridShape,
    newRandomState,
    shiftUpperleft,
    stitchedSize,
)


def stitchImageGridRandSample(
    upperleft: NDArray[Any], imgs: ImageGrid, rng: np.random.RandomState | None = None
) -> tuple[NDArray[Any], NDArray[np.int64]]:
    """
    Combine an image grid into a single image, sampling overlaps at random.

    Each overlap pixel takes the value of one of the tiles covering it with a nonzero
    value, picked uniformly (MATLAB ``randi``, which is ``ceil(k*rand)``), one draw
    per pixel in column-major order, for 2, then 3, then 4 covering tiles.

    Parameters
    ----------
    upperleft : numpy.ndarray
        m x n x 2 upper left corners from ``registerImageGrid_v3``
    imgs : grid of numpy.ndarray
        images, rows and columns corresponding to the grid; None for no image
    rng : numpy.random.RandomState or None
        generator; RandomState(seed) reproduces MATLAB's ``rng(seed, 'twister')``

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
    stream = newRandomState(rng)

    stitched = np.zeros(totalSize, dtype=imclass)
    ims = np.zeros((4, *totalSize), dtype=imclass)
    m, n = gridShape(imgs)
    Z = checkerboard(m, n)
    for ii in range(m):
        for jj in range(n):
            img = imgs[ii][jj]
            if img is not None:
                # MATLAB spans N rows here, which fails for non-square tiles
                I = slice(int(ul[ii, jj, 0]), int(ul[ii, jj, 0]) + M)
                J = slice(int(ul[ii, jj, 1]), int(ul[ii, jj, 1]) + N)
                ims[Z[ii, jj], I, J] = img
                stitched[I, J] = img
            else:
                print(f"skipping {ii} {jj}")

    Nsamps = (ims > 0).sum(axis=0)
    for ll in range(2, 5):
        # linear indices in column-major order, as MATLAB's find
        col, row = np.nonzero((Nsamps == ll).T)
        perminds = np.ceil(ll * stream.random_sample(row.size)).astype(np.int64)
        positive = ims[:, row, col] > 0
        # layer of the perminds-th positive value at each pixel
        layer = np.argmax(np.cumsum(positive, axis=0) == perminds, axis=0)
        stitched[row, col] = ims[layer, row, col]
    return stitched, ul
