from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

# probability exports with this many classes are thresholded at 0.5
_BINARY_CLASSES = 2
_THRESHOLD = 0.5


def ilastikRead(fname: str | Path, binarize: bool = True) -> NDArray[Any]:
    """
    Read an ilastik export as a row x column (x z) array.

    The export type comes from the file name: 'Simple Segmentation' (label 1 is
    foreground when binarizing), 'Probabilities' (class 1 above 0.5 for two classes,
    otherwise the most probable class, numbered from 1 as ilastik's labels), or
    'Object Predictions' (read as is).

    Parameters
    ----------
    fname : str or pathlib.Path
        ilastik .h5 export with an '/exported_data' dataset
    binarize : bool
        threshold segmentations and two-class probabilities

    Returns
    -------
    numpy.ndarray
        rows x columns, or rows x columns x z
    """
    name = str(fname)
    with h5py.File(name, "r") as handle:
        # h5read reverses the stored axis order, .T reproduces it
        seg = np.squeeze(np.asarray(handle["/exported_data"]).T)
    if "Simple Segmentation" in name:
        if binarize:
            seg = seg == 1
    elif "Probabilities" in name:
        # take first ilastik class and threshold if you have probabilities
        nclass = seg.shape[0]
        if nclass == _BINARY_CLASSES:
            seg = seg[0] > _THRESHOLD if binarize else seg[0]
        else:
            print(f"discretizing {nclass} classes")
            seg = np.argmax(seg, axis=0) + 1
    elif "Object Predictions" not in name:
        raise ValueError("Unknown output type")
    # ilastik output data has x and y transposed
    return np.swapaxes(seg, 0, 1)
