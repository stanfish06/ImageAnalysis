"""
Steps shared by the radial profile ports.

``radialPositive.m`` and ``plotRadialProfiles.m`` repeat the true radius estimate
inline; ``radialPositive2D.m`` and ``radialProfile2D.m`` repeat the bin centers,
mirroring and smoothing; the ports call them here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import (
    fspecial,
    interp1,
    ksdensity,
    matlabRound,
    matlabSum,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

# MATLAB's PI = 3.1415 in the cell density, kept so the radii match
_PI = 3.1415
# kernel bandwidth of the cell density, micron
TRUE_RADIUS_BANDWIDTH = 5.0


def radialDistance(XY: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Distance from the colony center, MATLAB's ``sqrt(sum(XY.^2, 2))``.

    Sums all columns left to right, so a Z column counts as MATLAB's does.
    """
    total = np.zeros(XY.shape[0], dtype=np.float64)
    for k in range(XY.shape[1]):
        total = total + XY[:, k] ** 2
    return np.sqrt(total)


def trueRadius(
    Rs: NDArray[np.float64], nominalradius: float
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """
    Colony radius where the cell density drops to 10% of its mean inside.

    The density per area is ``n * f / (2 pi r)`` from a kernel density estimate f
    of the cell radii (bandwidth 5 micron, MATLAB's default 100 points); its mean is
    taken over 5 micron < r < 0.9 nominal radius. The radius may differ slightly from
    the nominal radius of the micropattern.

    Returns
    -------
    trueradius : float
        largest r above 5 micron where the density exceeds 10% of the mean inside
    celldensity : numpy.ndarray
        cell density at xi
    xi : numpy.ndarray
        radii of the density estimate
    """
    bw = TRUE_RADIUS_BANDWIDTH
    f, xi, _ = ksdensity(Rs, Bandwidth=bw, BoundaryCorrection="reflection")
    dx = xi[1] - xi[0]
    Ncells = Rs.size
    celldensity = Ncells * f / (2 * _PI * xi)
    inside = (xi > bw) & (xi < 0.9 * nominalradius)
    avgdensityinside = matlabSum(
        2 * _PI * celldensity[inside] * xi[inside] * dx
    ) / matlabSum(2 * _PI * xi[inside] * dx)
    # the radius is where the density drops to 10% of the mean inside
    fullxrange = (xi > bw) & (celldensity > 0.1 * avgdensityinside)
    return float(xi[fullxrange].max()), celldensity, xi


def sampleStats(
    samples: Sequence[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Return the standard deviation (N - 1) and mean over samples, per element.

    MATLAB's ``std(X, [], 3)`` and ``mean(X, 3)``: the sums run over the samples in
    order; one sample has standard deviation 0.
    """
    n = len(samples)
    total = np.zeros_like(samples[0], dtype=np.float64)
    for x in samples:
        total = total + x
    mu = total / n
    if n == 1:
        return np.zeros_like(mu), mu
    squares = np.zeros_like(mu)
    for x in samples:
        squares = squares + np.abs(x - mu) ** 2
    return np.sqrt(squares / (n - 1)), mu


def griddedLinearNearest(
    x: NDArray[np.float64], v: NDArray[np.float64], xq: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Interpolate linearly in 1-D, with the end values outside.

    MATLAB's ``griddedInterpolant(x, v, 'linear', 'nearest')``.
    """
    xs = np.asarray(x, dtype=np.float64).ravel()
    q = np.clip(np.asarray(xq, dtype=np.float64).ravel(), xs[0], xs[-1])
    return interp1(xs, np.asarray(v, dtype=np.float64).ravel(), q)


def smoothingKernel(Rlin: NDArray[np.float64], xres: float) -> NDArray[np.float64]:
    """
    Gaussian of 7 micron on the grid Rlin (pixels), as the 2-D radial profiles smooth.

    MATLAB: ``fspecial('gaussian', round(5*[sig sig]), sig)``.
    """
    # smoothing in micron over the micron per grid step
    sig = 7 / ((Rlin[1] - Rlin[0]) * xres)
    return fspecial("gaussian", float(matlabRound(np.array(5 * sig))), sig)


def kernelSums(
    k: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """MATLAB's sum(k, 1) (a row) and sum(k, 2) (a column), each added in order."""
    rows = k[0].copy()
    for i in range(1, k.shape[0]):
        rows = rows + k[i]
    cols = k[:, 0].copy()
    for j in range(1, k.shape[1]):
        cols = cols + k[:, j]
    return rows[np.newaxis, :], cols[:, np.newaxis]


def mirror(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """MATLAB's cat(2, fliplr(A), A): a mirror boundary at r = 0 for smoothing."""
    return np.concatenate([A[:, ::-1], A], axis=1)


def binCenters(
    edges: NDArray[np.float64], fromZero: bool = False
) -> NDArray[np.float64]:
    """
    Centers of neighboring edges, MATLAB's conv(edges, [1 1]/2, 'valid').

    With fromZero the first is 0, so the r grid has no hole in the middle.
    """
    centers = edges[:-1] * 0.5 + edges[1:] * 0.5
    if fromZero:
        centers[0] = 0
    return centers
