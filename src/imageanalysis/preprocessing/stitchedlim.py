from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..general.shared import imhist

if TYPE_CHECKING:
    from collections.abc import Sequence

_DEFAULT_TOL = (0.01, 0.99)
_IMAGE_CLASSES = (np.uint8, np.uint16, np.float64, np.int16, np.float32)


def stitchedlim(
    img: NDArray[Any],
    tol: float | Sequence[float] | NDArray[Any] = _DEFAULT_TOL,
    blackvalue: float = 0,
) -> NDArray[np.float64]:
    """
    Find limits to contrast stretch an image, while ignoring zero-padding.

    Returns a pair of gray values that ``imadjust`` can use to increase the
    contrast of an image. TOL = (LOW_FRACT, HIGH_FRACT) specifies the fraction
    of the image to saturate at low and high pixel values; the fractions are
    taken over only the values above blackvalue. A scalar TOL means
    (TOL, 1 - TOL). If TOL is too big, such that no pixels would be left after
    saturating low and high pixel values, the limits are (0, 1). MATLAB's
    ``stitchedlim(I, opts)`` with fields ``Tol`` and ``blackvalue`` is the
    keyword form here.

    An empty tol takes the default, as the MATLAB help says for
    ``stitchedlim(I, [], BV)`` (MATLAB itself errors on the empty TOL).

    Parameters
    ----------
    img : numpy.ndarray
        uint8, uint16, int16, single or double image, 2-D or a stack of planes
        along axis 2
    tol : float or sequence of float, optional
        saturation fractions, default (0.01, 0.99)
    blackvalue : float, optional
        background value; only values above it are counted, default 0

    Returns
    -------
    numpy.ndarray
        (2,) limits in [0, 1] for a 2-D image, (2, p) for p planes; (0, 1) for
        a plane with no value above blackvalue

    Raises
    ------
    ValueError
        for an image of another class or with more than 3 dimensions, or an
        invalid tol
    """
    image = np.asarray(img)
    if image.dtype not in [np.dtype(c) for c in _IMAGE_CLASSES] or image.size == 0:
        raise ValueError(
            "Expected input number 1, I or RGB, to be one of these types: "
            "uint8, uint16, double, int16, single, and nonempty."
        )
    if image.ndim > 3:
        raise ValueError("Input image must be 2-D or 3-D.")
    tolArr = np.asarray(tol, dtype=np.float64).ravel()
    if tolArr.size == 0:
        tolArr = np.asarray(_DEFAULT_TOL, dtype=np.float64)
    if tolArr.size == 1:
        tolArr = np.array([tolArr[0], 1 - tolArr[0]])
    elif tolArr.size == 2:
        if tolArr[0] >= tolArr[1]:
            raise ValueError("TOL(1) must be less than TOL(2).")
    else:
        raise ValueError("TOL must have 1 or 2 elements.")
    if np.any(tolArr < 0) or np.any(tolArr > 1) or np.any(np.isnan(tolArr)):
        raise ValueError("TOL must be in the range [0 1].")

    nbins = 256 if image.dtype == np.uint8 else 65536
    tolLow, tolHigh = float(tolArr[0]), float(tolArr[1])
    planes = image[:, :, np.newaxis] if image.ndim == 2 else image
    p = planes.shape[2]

    if tolLow < tolHigh:
        ilowhigh = np.zeros((2, p), dtype=np.float64)
        # find limits, one plane at a time
        for i in range(p):
            im = planes[:, :, i]
            N = imhist(im[im > blackvalue], nbins)
            if np.sum(N) > 0:
                # cumulative distribution function
                cdf = np.cumsum(N) / np.sum(N)
                ilow = int(np.flatnonzero(cdf > tolLow)[0]) + 1
                ihigh = int(np.flatnonzero(cdf >= tolHigh)[0]) + 1
            else:
                # image is all zero (or <= blackvalue)
                ilow = ihigh = 0
            # equal limits could happen if img is flat
            ilowhigh[:, i] = [1, nbins] if ilow == ihigh else [ilow, ihigh]
        # convert to range [0 1]
        lowhigh = (ilowhigh - 1) / (nbins - 1)
    else:
        # tol_low >= tol_high does not make sense, e.g. a tolerance of .5 leaves
        # no pixels after saturating low and high values: return [0; 1]
        lowhigh = np.tile(np.array([[0.0], [1.0]]), (1, p))
    return lowhigh[:, 0] if image.ndim == 2 else lowhigh
