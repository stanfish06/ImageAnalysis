from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import linspace, matlabCast, matlabRound


def zShiftScale(
    img: NDArray[Any], shift: float, scale: float, nz1: int
) -> NDArray[np.uint16]:
    """
    Shift and scale a stack along z, then crop or zero-pad it to nz1 slices.

    Resamples the stack at round(nz*scale) slices from 1 - shift to nz - shift
    (1-based slice coordinates) by linear interpolation in single precision,
    (1 - t)*v0 + t*v1, as MATLAB's ``interp3`` of ``single(img)`` computes it along
    z when x and y stay on the grid. Slices outside the stack are 0 (``interp3`` gives NaN, ``uint16`` makes
    it 0).

    Parameters
    ----------
    img : numpy.ndarray
        rows x columns x z stack, at least 2 slices
    shift : float
        z shift in slices
    scale : float
        z scaling factor
    nz1 : int
        number of slices of the result

    Returns
    -------
    numpy.ndarray
        rows x columns x nz1 uint16 stack
    """
    img = np.asarray(img)
    m, n, nz = img.shape
    nznew = int(matlabRound(np.array(nz * scale)))

    Znew = linspace(1 - shift, nz - shift, nznew)
    data = img.astype(np.float32)
    imz = np.zeros((m, n, Znew.size), dtype=np.float64)
    for k, zq in enumerate(Znew):
        if not 1 <= zq <= nz:
            continue
        # 0-based lower slice; the last slice is its own upper neighbour
        zlow = min(int(np.floor(zq)), nz - 1) - 1
        t = np.float32(zq - (zlow + 1))
        v0 = data[:, :, zlow]
        v1 = data[:, :, min(zlow + 1, nz - 1)]
        imz[:, :, k] = ((np.float32(1) - t) * v0 + t * v1).astype(np.float64)
    imz = matlabCast(imz, np.dtype(np.uint16))

    nznew = imz.shape[2]
    if nznew > nz1:
        imz = imz[:, :, :nz1]
    elif nznew < nz1:
        imz = np.concatenate(
            [imz, np.zeros((m, n, nz1 - nznew), dtype=np.uint16)], axis=2
        )
    return imz
