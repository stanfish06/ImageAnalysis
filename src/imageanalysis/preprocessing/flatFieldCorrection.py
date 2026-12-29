from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabCast
from imageanalysis.preprocessing._imageGrid import ImageGrid


def flatFieldCorrection(
    ims: ImageGrid, G: NDArray[Any], D: NDArray[Any]
) -> list[list[NDArray[np.uint16]]]:
    """
    Correct a grid of images for dark field and uneven illumination.

    Each image becomes ``uint16((double(im) - D).*G + mean(D, 'all'))``. The mean is
    numpy's pairwise sum, which can differ from MATLAB's in the last bit.

    Parameters
    ----------
    ims : grid of numpy.ndarray
        images, rows and columns corresponding to the grid
    G : numpy.ndarray
        gain for the channel (``Gps{I}`` in ``correctionMats.mat``)
    D : numpy.ndarray
        dark field (``D`` in ``correctionMats.mat``)

    Returns
    -------
    list of list of numpy.ndarray
        corrected uint16 images in the same grid
    """
    D = np.asarray(D, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    Dmean = float(np.mean(D))
    newims: list[list[NDArray[np.uint16]]] = []
    for row in ims:
        newrow: list[NDArray[np.uint16]] = []
        for im in row:
            if im is None:
                # MATLAB fails subtracting D from an empty image
                raise ValueError("Arrays have incompatible sizes for this operation.")
            corrected = (np.asarray(im, dtype=np.float64) - D) * G + Dmean
            newrow.append(matlabCast(x=corrected, dtype=np.dtype(np.uint16)))
        newims.append(newrow)
    return newims
