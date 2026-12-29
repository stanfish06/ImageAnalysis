from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence


def alignImage(
    im1: NDArray[Any], im2: NDArray[Any], shiftyx: Sequence[float]
) -> NDArray[Any]:
    """
    Shift im2 onto the grid of im1.

    source: alignImage.m

    Pixel (r, c) of the result is pixel (r + shiftyx[1], c + shiftyx[0]) of im2,
    or 0 where that falls outside im2. MATLAB names the row shift dx and the
    column shift dy; the port keeps its order of shiftyx.

    Parameters
    ----------
    im1 : numpy.ndarray
        2-D image whose size the result takes
    im2 : numpy.ndarray
        2-D image to shift; the result has its class
    shiftyx : sequence of float
        integer shifts [dy, dx]

    Returns
    -------
    numpy.ndarray
    """
    m1, n1 = im1.shape[:2]
    m2, n2 = im2.shape[:2]

    dy = int(shiftyx[0])
    dx = int(shiftyx[1])

    # 1-based ranges as in MATLAB, converted to slices below
    xin1 = max(1, 1 + dx)
    xin2 = min(m2, m1 + dx)
    xdiff = xin2 - xin1 + 1

    yin1 = max(1, 1 + dy)
    yin2 = min(n2, n1 + dy)
    ydiff = yin2 - yin1 + 1

    xout1 = max(1, 1 - dx)
    xout2 = min(m1, xout1 + xdiff - 1)

    yout1 = max(1, 1 - dy)
    yout2 = min(n1, yout1 + ydiff - 1)

    aligned = np.zeros(im1.shape, dtype=im2.dtype)
    if xdiff > 0 and ydiff > 0:
        aligned[xout1 - 1 : xout2, yout1 - 1 : yout2] = im2[
            xin1 - 1 : xin2, yin1 - 1 : yin2
        ]
    return aligned
