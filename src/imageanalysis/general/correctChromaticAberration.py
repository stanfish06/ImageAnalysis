from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabCast

if TYPE_CHECKING:
    from imageanalysis.general.Metadata import Metadata

# absolute z shift in microns
_ABSSHIFT = 3.0
# z scaling factor
_SCALE = 0.85


def correctChromaticAberration(
    img: NDArray[Any],
    chan: int,
    meta: Metadata,
    absshift: float = _ABSSHIFT,
    scale: float = _SCALE,
) -> NDArray[Any]:
    """
    Shift and scale a non-nuclear channel in z against the DAPI channel.

    Handles chromatic aberration if the data is from the Dragonfly 40x water
    objective: with ``meta.chromAbFlag`` set and a DAPI nuclear channel, slice
    zi (1-based) of another channel becomes the linear interpolation of the stack
    at (zi + absshift/zres)*scale, cast to uint16; slices whose position falls
    outside the stack stay 0. Otherwise the image is returned unchanged.

    Parameters
    ----------
    img : numpy.ndarray
        rows x columns x z stack of channel chan
    chan : int
        0-based channel of img
    meta : Metadata
        'nucChannel', 'chromAbFlag', 'channelLabel' and 'zres'
    absshift : float, optional
        absolute z shift in microns, default 3
    scale : float, optional
        z scaling factor, default 0.85

    Returns
    -------
    numpy.ndarray
        stack of the class of img
    """
    nucChannel = meta.nucChannel
    channelLabel = meta.channelLabel or []
    if (
        meta.chromAbFlag
        and nucChannel is not None
        and channelLabel[nucChannel] == "DAPI"
        and chan != nucChannel
    ):
        print("correcting")
        img = np.asarray(img)
        if img.ndim == 2:
            img = img[:, :, None]
        nz = img.shape[2]

        zres = float(meta.zres or 0)
        shift = absshift / zres

        print(f"shift = {_g3(shift)} slices, scale = {_g3(scale)}")

        newimg = np.zeros(img.shape, dtype=img.dtype)
        for zi in range(1, nz + 1):
            zq = (zi + shift) * scale
            zlow, zhigh = int(np.floor(zq)), int(np.ceil(zq))
            wlow, whigh = zhigh - zq, zq - zlow
            if zlow == zhigh:
                if 1 <= zq <= nz:
                    newimg[:, :, zi - 1] = img[:, :, zlow - 1]
            elif 1 < zq < nz:
                newimg[:, :, zi - 1] = _uint16(
                    wlow * img[:, :, zlow - 1].astype(np.float64)
                    + whigh * img[:, :, zhigh - 1].astype(np.float64),
                    img.dtype,
                )
            elif nz < zq < nz + 1:
                newimg[:, :, zi - 1] = _uint16(
                    wlow * img[:, :, zlow - 1].astype(np.float64), img.dtype
                )
            # don't think this is actually possible
            elif 0 < zq < 1:
                newimg[:, :, zi - 1] = _uint16(
                    whigh * img[:, :, zhigh - 1].astype(np.float64), img.dtype
                )
        return newimg

    print("nuclear channel; no correction")
    return img


def _uint16(x: NDArray[np.float64], dtype: np.dtype[Any]) -> NDArray[Any]:
    """MATLAB's uint16(x) stored into an array of class dtype."""
    return matlabCast(x, np.dtype(np.uint16)).astype(dtype)


def _g3(value: float) -> str:
    """MATLAB's %.3g."""
    return f"{value:.3g}"
