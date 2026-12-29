"""
Steps shared by the image grid stitching ports.

The MATLAB files (``stitchImageGridDistWeighted.m``, ``randomIndicesDistWeighted.m``,
``applyRandomIndices.m``, ...) repeat these blocks inline; the ports call them here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import linspace

# grid of tiles, rows and columns as on the microscope stage; None for no image
ImageGrid = Sequence[Sequence[NDArray[Any] | None]]


def gridShape(imgs: ImageGrid) -> tuple[int, int]:
    """Return the number of grid rows and columns."""
    return len(imgs), len(imgs[0]) if len(imgs) else 0


def firstImage(imgs: ImageGrid) -> NDArray[Any]:
    """
    First image of the grid in column-major order.

    Not all positions on the grid have to contain an image; MATLAB finds the first with
    ``find(~emptycells, 1, 'first')`` on the column-major cell array.
    """
    m, n = gridShape(imgs)
    for jj in range(n):
        for ii in range(m):
            img = imgs[ii][jj]
            if img is not None and np.asarray(img).size > 0:
                return np.asarray(img)
    raise ValueError("the image grid holds no images")


def shiftUpperleft(upperleft: NDArray[Any]) -> NDArray[np.int64]:
    """
    Shift the corners so that the smallest row and column are 0.

    MATLAB adds ``dUL = 1 - min(UL)`` so the upper left image starts at (1, 1).
    """
    ul = np.asarray(upperleft, dtype=np.int64)
    return ul - ul.reshape(-1, 2).min(axis=0)


def stitchedSize(ul: NDArray[np.int64], M: int, N: int) -> tuple[int, int]:
    """Return the size of the image that M x N tiles at the corners ul span."""
    last = ul.reshape(-1, 2).max(axis=0)
    return int(last[0]) + M, int(last[1]) + N


def checkerboard(m: int, n: int) -> NDArray[np.int64]:
    """
    Layer of each grid position, so that no two adjacent tiles share a layer.

    MATLAB fills ``Z`` from ``starts = [1,1;1,2;2,1;2,2]`` in steps of 2; 0-based
    that is ``2*(ii % 2) + jj % 2``.
    """
    ii, jj = np.mgrid[:m, :n]
    return (2 * (ii % 2) + jj % 2).astype(np.int64)


def edgeWeights(
    upperleft: NDArray[np.int64], ii: int, jj: int, M: int, N: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Weights that ramp from 0 to 1 across the overlaps with the neighbors.

    Returns the row weights ``leftweight`` (length M) and the column weights
    ``rightweight`` (length N); the tile weight is their outer product.
    """
    m, n = upperleft.shape[:2]
    upper, left = int(upperleft[ii, jj, 0]), int(upperleft[ii, jj, 1])

    def ones(k: int) -> NDArray[np.float64]:
        # MATLAB ones(1, k) is empty for k <= 0
        return np.ones(max(k, 0), dtype=np.float64)

    if ii == 0:
        if ii == m - 1:  # i.e., if m == 1
            leftweight = ones(M)
        else:
            boverlap = M - (int(upperleft[ii + 1, jj, 0]) - upper)  # bottom overlap
            leftweight = np.concatenate([ones(M - boverlap), linspace(1, 0, boverlap)])
    elif ii == m - 1:
        toverlap = M - (upper - int(upperleft[ii - 1, jj, 0]))  # top overlap
        leftweight = np.concatenate([linspace(0, 1, toverlap), ones(M - toverlap)])
    else:
        boverlap = M - (int(upperleft[ii + 1, jj, 0]) - upper)
        toverlap = M - (upper - int(upperleft[ii - 1, jj, 0]))
        leftweight = np.concatenate(
            [
                linspace(0, 1, toverlap),
                ones(M - toverlap - boverlap),
                linspace(1, 0, boverlap),
            ]
        )

    if jj == 0:
        if jj == n - 1:  # i.e., if n == 1
            rightweight = ones(N)
        else:
            roverlap = N - (int(upperleft[ii, jj + 1, 1]) - left)  # right overlap
            rightweight = np.concatenate([ones(N - roverlap), linspace(1, 0, roverlap)])
    elif jj == n - 1:
        loverlap = N - (left - int(upperleft[ii, jj - 1, 1]))  # left overlap
        rightweight = np.concatenate([linspace(0, 1, loverlap), ones(N - loverlap)])
    else:
        roverlap = N - (int(upperleft[ii, jj + 1, 1]) - left)
        loverlap = N - (left - int(upperleft[ii, jj - 1, 1]))
        rightweight = np.concatenate(
            [
                linspace(0, 1, loverlap),
                ones(N - loverlap - roverlap),
                linspace(1, 0, roverlap),
            ]
        )
    return leftweight, rightweight


def newRandomState(rng: np.random.RandomState | None) -> np.random.RandomState:
    """
    Return rng, or a freshly seeded Mersenne Twister when it is None.

    ``RandomState(seed)`` draws the same doubles as MATLAB's ``rng(seed, 'twister')``
    for seed > 0 (MATLAB's seed 0 is ``RandomState(5489)``), so a seeded generator
    reproduces MATLAB's random stitching.
    """
    return np.random.RandomState() if rng is None else rng


def pixelOverlaps(pixelOverlap: float | Sequence[float]) -> tuple[int, int]:
    """Overlap in rows and columns from a scalar or a (rows, columns) pair."""
    values = np.atleast_1d(np.asarray(pixelOverlap)).ravel()
    if values.size == 1:
        return int(values[0]), int(values[0])
    if values.size == 2:
        return int(values[0]), int(values[1])
    # MATLAB leaves pixelOverlapY undefined and fails on its first use
    raise ValueError("pixelOverlap must be a scalar or a (rows, columns) pair")


def drawRows(P: NDArray[np.float64], q: NDArray[np.float64]) -> NDArray[np.int64]:
    """
    One draw per row of P with the uniform numbers q, as drawmnrnd's loop.

    Rows of P are normalized and summed column by column, left to right, the order
    MATLAB's ``p/sum(p)`` and ``cumsum(p)`` add in. Returns the first column whose
    cumulative probability reaches q, or -1 where none does (MATLAB's NaN).
    """
    total = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        total = total + P[:, k]
    p = P / total[:, None]  # normalize p (e.g. in case of rounding errors)
    r = np.full(P.shape[0], -1, dtype=np.int64)
    cp = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        cp = cp + p[:, k]
        r[(r < 0) & (q <= cp)] = k
    return r
