from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.cellpose.alignImage import alignImage

if TYPE_CHECKING:
    from collections.abc import Sequence


def xyalignImageStack(img: NDArray[Any], shiftyx: Sequence[float]) -> NDArray[Any]:
    """
    Shift every slice of a stack by shiftyx with ``alignImage``.

    Parameters
    ----------
    img : numpy.ndarray
        rows x columns x z stack
    shiftyx : sequence of float
        integer shift, as ``alignImage`` takes it

    Returns
    -------
    numpy.ndarray
        shifted stack of the class of img, zero where nothing shifts in
    """
    img = np.asarray(img)
    if img.ndim == 2:
        img = img[:, :, None]
    IMa = np.zeros(img.shape, dtype=img.dtype)
    for zi in range(img.shape[2]):
        im = img[:, :, zi]
        IMa[:, :, zi] = alignImage(im1=im, im2=im, shiftyx=shiftyx)
    return IMa
