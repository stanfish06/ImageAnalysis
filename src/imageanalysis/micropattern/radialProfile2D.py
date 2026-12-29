from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import (
    imfilter,
    imresize,
    interp2,
    linspace,
    matlabRound,
    nanmean,
)
from imageanalysis.micropattern._radial import (
    binCenters,
    griddedLinearNearest,
    mirror,
    smoothingKernel,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.Metadata import Metadata

# margin in pixels around the largest r (half of it above the largest z)
_MARGIN = 55
# bins along r; a quarter of them along z
_NRBINS = 100
# fewer cells in a bin leave it NaN
_MIN_CELLS = 5


def _columnMeans(levels: NDArray[np.float64]) -> NDArray[np.float64]:
    """Nanmean of each channel; NaN for no cells (MATLAB: nanmean(X, 1))."""
    return np.array([nanmean(levels[:, ci]) for ci in range(levels.shape[1])])


def radialProfile2D(
    stats: cellStats,
    meta: Metadata,
    condi: int,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Mean nuclear level of each channel over radius r and height z of a condition.

    r is the distance of each cell to its colony center and z its Z column of
    ``stats.XY`` (the 1-based centroid slice) times round(zres / xres), in pixels.
    Means over bins of equal volume (99 along r, 24 along z; NaN below 6 cells) are
    interpolated bilinearly on a linear grid, shifted to a minimum of 0, mirrored at
    r = 0, smoothed with a 7 micron Gaussian and resized to Zmax x 2 Rmax pixels
    (Rmax with ``half``). The DAPI channel (channel 0) is divided by its mean per z
    for the intensity loss with depth.

    Parameters
    ----------
    stats : cellStats
        cells of the first time point; XY with a Z column
    meta : Metadata
        xres, zres and nChannels
    condi : int
        0-based condition
    options : mapping, optional
        - half: keep r >= 0 only, default False
        - Rmax, Zmax: grid size in pixels, default ceil(largest r + 55) and
          ceil(largest z + 27.5)

    Returns
    -------
    dict
        nuc_profile (Zmax x (2) Rmax x nChannels), R, Z, Rmax, Zmax

        Deviation (docs/issues.md): a bin with a single cell has its levels per
        channel (MATLAB's nanmean of a 1 x nChannels row averages the channels).
    """
    options = dict(options or {})
    half = bool(options.get("half", False))
    xres, zres = float(meta.xres or 0), float(meta.zres or 0)
    scalefactor = float(matlabRound(np.array(zres / xres)))

    # get stats of the first time point
    XY = np.asarray(stats.XY[condi][0], dtype=np.float64)
    Z = XY[:, 2] * scalefactor
    R = np.sqrt(XY[:, 0] ** 2 + XY[:, 1] ** 2)
    nucLevel = np.asarray(stats.nucLevel[condi][0], dtype=np.float64)

    Rmax = (
        float(options["Rmax"])
        if "Rmax" in options
        else float(np.ceil(R.max() + _MARGIN))
    )
    Zmax = (
        float(options["Zmax"])
        if "Zmax" in options
        else float(np.ceil(Z.max() + _MARGIN / 2))
    )

    # equal volume bins
    Redges = np.sqrt(linspace(0, Rmax**2, _NRBINS))
    # less Z bins needed for smooth result
    Nzbins = int(matlabRound(np.array(_NRBINS / 4)))
    Zedges = linspace(0, Zmax, Nzbins)

    # grid of bin centers, and the linear grid for interpolation
    Rgeqvol, Zgeqvol = np.meshgrid(
        binCenters(Redges, fromZero=True), binCenters(Zedges)
    )
    Rlin = linspace(0, Rmax, _NRBINS)
    Zlin = linspace(0, Zmax, float(matlabRound(np.array(_NRBINS * (Zmax / Rmax)))))
    Rgl, Zgl = np.meshgrid(Rlin, Zlin)

    nc = meta.nChannels or 0
    nuc_profile_tmp = np.full((Nzbins - 1, _NRBINS - 1, nc), np.nan)
    nuc_profile_r_tmp = np.full((_NRBINS - 1, nc), np.nan)
    nuc_profile_z_tmp = np.full((Nzbins - 1, nc), np.nan)
    for i in range(Nzbins - 1):
        zidx = (Zedges[i] <= Z) & (Zedges[i + 1] > Z)
        nuc_profile_z_tmp[i] = _columnMeans(nucLevel[zidx])
        for j in range(_NRBINS - 1):
            ridx = (Redges[j] <= R) & (Redges[j + 1] > R)
            combidx = zidx & ridx
            if i == 0:
                nuc_profile_r_tmp[j] = _columnMeans(nucLevel[ridx])
            if combidx.sum() > _MIN_CELLS:
                nuc_profile_tmp[i, j] = _columnMeans(nucLevel[combidx])

    # interpolate on the linear grid, minimum 0
    nuc_profile = np.zeros((*Rgl.shape, nc))
    nuc_profile_z = np.zeros((Rgl.shape[0], nc))
    for ci in range(nc):
        prof = interp2(Rgeqvol, Zgeqvol, nuc_profile_tmp[:, :, ci], Rgl, Zgl)
        # MATLAB's min skips NaN
        prof[np.isnan(prof)] = np.nanmin(prof)
        nuc_profile[:, :, ci] = prof - prof.min()
        nuc_profile_z[:, ci] = griddedLinearNearest(
            Zgeqvol[:, 0], nuc_profile_z_tmp[:, ci], Zgl[:, 0]
        )

    # normalize DAPI for the intensity loss in z; only DAPI suffers from it
    # significantly and it only defines the colony borders
    with np.errstate(invalid="ignore", divide="ignore"):
        DAPI_profile = nuc_profile[:, :, 0] / nuc_profile_z[:, [0]]
    DAPI_profile[np.isnan(DAPI_profile)] = 0
    nuc_profile[:, :, 0] = DAPI_profile

    # mirror at R = 0 for smoothing, then smooth
    nuc_profile = np.stack([mirror(nuc_profile[:, :, ci]) for ci in range(nc)], axis=2)
    k = smoothingKernel(Rlin, xres)
    for ci in range(nc):
        nuc_profile[:, :, ci] = imfilter(nuc_profile[:, :, ci], k, "symmetric")

    # cut back in half after smoothing if needed (MATLAB s = size/2, 1-based)
    if half:
        s = nuc_profile.shape[1] // 2
        nuc_profile = nuc_profile[:, s - 1 :, :]

    # scale to original proportions for scatter overlays
    newsize = [Zmax, Rmax] if half else [Zmax, 2 * Rmax]
    resized = np.stack(
        [imresize(nuc_profile[:, :, ci], newsize) for ci in range(nc)], axis=2
    )
    return {"nuc_profile": resized, "R": R, "Z": Z, "Rmax": Rmax, "Zmax": Zmax}
