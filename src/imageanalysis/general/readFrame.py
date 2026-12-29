from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def readFrame(
    fullfname: str | Path, channels: Sequence[int] | None = None, time: int = 0
) -> NDArray[np.uint16]:
    """
    Read one time point of a multichannel stack.

    Same as readStack but only reads a single time point. The Bio-Formats metadata
    store MATLAB returns as a second output is not ported; ``BioImage`` holds it.

    Parameters
    ----------
    fullfname : str or pathlib.Path
        file Bio-Formats can read
    channels : sequence of int, optional
        0-based channels (MATLAB: 1-based), default all
    time : int, optional
        0-based time point (MATLAB: 1-based), default 0

    Returns
    -------
    numpy.ndarray
        rows x columns x channels x z, uint16; channels stays a dimension even when
        it is a singleton, because makeMIP needs xyczt
    """
    from bioio import BioImage

    print(fullfname)
    reader = BioImage(fullfname)
    dims = reader.dims
    if channels is None or len(channels) == 0:
        channels = list(range(dims.C))
    img = np.zeros((dims.Y, dims.X, len(channels), dims.Z), dtype=np.uint16)
    for cii, ci in enumerate(channels):
        # Z x Y x X planes of the channel at the time point
        planes = np.asarray(reader.get_image_data("ZYX", C=ci, T=time))
        img[:, :, cii, :] = np.moveaxis(planes, 0, -1)
    return img
