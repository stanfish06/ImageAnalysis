from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    firstImage,
    gridShape,
    pixelOverlaps,
)


def registerImageGrid_nominal(
    imgs: ImageGrid, pixelOverlap: float | Sequence[float]
) -> NDArray[np.int64]:
    """
    Place a grid of images at their nominal positions, without registration.

    Assumes the images are in their nominal location based on pixelOverlap. MATLAB
    declares a second output ``links`` that it never assigns; the port returns only
    upperleft.

    Parameters
    ----------
    imgs : grid of numpy.ndarray
        images, rows and columns corresponding to the grid; None for no image
    pixelOverlap : float or (float, float)
        width of the overlapping strip in pixels, or (rows, columns)

    Returns
    -------
    numpy.ndarray
        upperleft, m x n x 2: (row, column) of the upper left corner of each image
    """
    # find the first actual image on the grid
    M, N = firstImage(imgs).shape[:2]
    pixelOverlapY, pixelOverlapX = pixelOverlaps(pixelOverlap)
    m, n = gridShape(imgs)
    ii, jj = np.mgrid[:m, :n]
    return np.stack(
        [ii * (M - pixelOverlapY), jj * (N - pixelOverlapX)], axis=2
    ).astype(np.int64)
