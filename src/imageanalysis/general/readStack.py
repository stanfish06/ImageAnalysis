from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def readStack(
    fullfname: str | Path,
    channels: Sequence[int] | None = None,
    tmax: int | None = None,
    series: int | None = None,
) -> NDArray[np.uint16]:
    """
    Read the data from a single multichannel stack, xyczt.

    The Bio-Formats metadata store MATLAB returns as a second output is not ported;
    ``BioImage`` holds it.

    Parameters
    ----------
    fullfname : str or pathlib.Path
        file Bio-Formats can read
    channels : sequence of int, optional
        0-based channels (MATLAB: 1-based), default all
    tmax : int, optional
        number of time points to read, default all
    series : int, optional
        0-based series (MATLAB: 1-based), default the first

    Returns
    -------
    numpy.ndarray
        rows x columns x channels x z x time, uint16; singleton dimensions are kept
        because makeMIP needs xyczt even if c is singleton
    """
    from bioio import BioImage

    print(fullfname)
    reader = BioImage(fullfname)
    if series is not None:
        reader.set_scene(series)
    dims = reader.dims
    if channels is None or len(channels) == 0:
        channels = list(range(dims.C))
    nt = dims.T if tmax is None else tmax
    img = np.zeros((dims.Y, dims.X, len(channels), dims.Z, nt), dtype=np.uint16)
    for ti in range(nt):
        for cii, ci in enumerate(channels):
            # Z x Y x X planes of the channel at the time point
            planes = np.asarray(reader.get_image_data("ZYX", C=ci, T=ti))
            img[:, :, cii, :, ti] = np.moveaxis(planes, 0, -1)
    return img
