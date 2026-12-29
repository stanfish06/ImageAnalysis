"""
Sebastian J Streichan, EMBL, February 29, 2012.

Python port of HeemskerkLab/external/xcorr2fft.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def xcorr2fft(
    image1: NDArray[Any], image2: NDArray[Any]
) -> tuple[float, float, float, NDArray[np.float64]]:
    """
    Compute the offset between two images from their cross correlation.

    source: xcorr2fft.m

    Computes offsets between image1 and image2 based on the phase correlation
    method, without normalising. The images are assumed to have the same
    dimensions. ``shiftx`` is the offset along axis 0 (rows) and ``shifty``
    along axis 1 (columns), as in MATLAB.

    Parameters
    ----------
    image1, image2 : numpy.ndarray
        2-D images of the same size

    Returns
    -------
    shiftx, shifty : float
        offsets along rows and columns
    cmax : float
        maximum of the cross correlation
    c : numpy.ndarray
        cross correlation map
    """
    F = np.fft.fftn(np.asarray(image1, dtype=np.float64))
    Fc = np.conj(np.fft.fftn(np.asarray(image2, dtype=np.float64)))
    # do not normalise
    R = F * Fc
    # inverse fft of phase correlation gives cross correlation map; real for real
    # images, as MATLAB returns it for conjugate symmetric input
    c = np.real(np.fft.ifftn(R))
    # first maximum in column-major order; I, J are 1-based as in MATLAB
    i = int(np.argmax(c.ravel(order="F")))
    I, J = (k + 1 for k in np.unravel_index(i, c.shape, order="F"))
    rows, cols = image1.shape[0], image1.shape[1]

    shiftx = -I + 1 if abs(I - 1) < abs(rows - I + 1) else rows - I + 1
    shifty = -J + 1 if abs(J - 1) < abs(cols - J + 1) else cols - J + 1

    cmax = float(c[I - 1, J - 1])
    return float(shiftx), float(shifty), cmax, c
