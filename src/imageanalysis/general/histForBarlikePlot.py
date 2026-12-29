from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def histForBarlikePlot(
    bins: NDArray[Any], n: NDArray[Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Turn histogram counts into a step outline for a line plot.

    Each interior bin edge appears twice in x, and each count but the last
    twice in y, so plot(x, y) draws flat steps between the edges.

    Parameters
    ----------
    bins : numpy.ndarray
        bin edges (nBins,)
    n : numpy.ndarray
        counts, (nBins,) or (nBins, nSeries)

    Returns
    -------
    x : numpy.ndarray
        (2 * nBins - 2,)
    y : numpy.ndarray
        (2 * nBins - 2,) or (2 * nBins - 2, nSeries)
    """
    edges = np.asarray(bins, dtype=np.float64).ravel()
    counts = np.asarray(n, dtype=np.float64)
    x = np.sort(np.concatenate([edges, edges[1:-1]]))
    y = np.repeat(counts[:-1], 2, axis=0)
    return x, y
