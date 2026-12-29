from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .colormaps import jet
from .shared import histcounts, imadjust, mat2gray

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def cellDataOverlay(
    im: NDArray[Any],
    XY: NDArray[Any],
    celldata: NDArray[Any],
    tol: float,
    ax: Axes | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Show an image with the cells colored by a value, jet colors clipped at tol.

    The value range is cut at the edges of the 20 bins (MATLAB's ``histcounts``)
    where the cumulative fraction first exceeds tol and 1 - tol.

    Parameters
    ----------
    im : numpy.ndarray
        2-D image, contrast-stretched with stitchedlim at 0.1 %, or an RGB image
        shown as it is
    XY : numpy.ndarray
        n x 2 cell positions (x, y), 0-based
    celldata : numpy.ndarray
        value per cell; NaN cells are not drawn
    tol : float
        fraction of cells saturated at each end
    ax : matplotlib.axes.Axes, optional
        axes to draw on, default a new figure

    Returns
    -------
    colormap : numpy.ndarray
        256 x 3 jet colormap
    colidx : numpy.ndarray
        0-based colormap row per cell (MATLAB: 1-based), NaN for NaN values
    """
    import matplotlib.pyplot as plt

    from ..preprocessing.stitchedlim import stitchedlim

    celldata = np.asarray(celldata, dtype=np.float64).ravel().copy()
    N, bins = histcounts(celldata, 20)
    cumdist = np.cumsum(N / N.sum())
    maxval = bins[np.flatnonzero(cumdist > 1 - tol)[0]]
    minval = bins[np.flatnonzero(cumdist > tol)[0]]

    celldata[celldata > maxval] = maxval
    celldata[celldata < minval] = minval

    celldata = (celldata - minval) / (maxval - minval)

    colidx = np.floor(celldata * 255 + 1) - 1
    colormap = jet(256)

    if im.ndim == 2 or im.shape[2] == 1:
        gray = mat2gray(np.squeeze(im))
        A = imadjust(gray, stitchedlim(gray, 0.001))
    else:
        A = im

    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(A, cmap="gray")
    ax.set_axis_off()
    good = ~np.isnan(celldata)
    XY = np.asarray(XY, dtype=np.float64)
    ax.scatter(XY[good, 0], XY[good, 1], 20, c=colormap[colidx[good].astype(np.int64)])
    return colormap, colidx
