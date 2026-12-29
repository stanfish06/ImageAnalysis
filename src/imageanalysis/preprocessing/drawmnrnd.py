from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.preprocessing._imageGrid import drawRows, newRandomState


def drawmnrnd(
    n: int, p: NDArray[Any], rng: np.random.RandomState | None = None
) -> NDArray[np.int64]:
    """
    Draw n times from a multinomial distribution.

    Parameters
    ----------
    n : int
        number of draws
    p : numpy.ndarray
        vector of probabilities; normalized here
    rng : numpy.random.RandomState or None
        generator for the uniform numbers; RandomState(seed) reproduces MATLAB's
        ``rng(seed, 'twister')``

    Returns
    -------
    numpy.ndarray
        n 0-based category indices; -1 where rounding leaves the uniform number above
        the cumulative sum (NaN in MATLAB)
    """
    q = newRandomState(rng).random_sample(n)
    P = np.broadcast_to(np.asarray(p, dtype=np.float64).ravel(), (n, np.size(p)))
    return drawRows(P=P, q=q)
