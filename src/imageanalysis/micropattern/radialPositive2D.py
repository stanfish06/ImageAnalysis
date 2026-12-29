from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import (
    bwboundaries,
    histcounts2,
    imfilter,
    imresize,
    interp2,
    linspace,
    matlabRound,
    scatteredInterpolant,
)
from imageanalysis.micropattern._radial import (
    binCenters,
    griddedLinearNearest,
    kernelSums,
    mirror,
    smoothingKernel,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.micropattern.Colony import Colony

# margin in pixels around the largest r (half of it, rounded, above the largest z)
_MARGIN = 55
# cells per bin of the marginal-equalized histograms
_POINTS_PER_BIN = 100


def radialPositive2D(
    positions: Sequence[Colony],
    meta: Metadata,
    channelThresholds: Sequence[float] | NDArray[np.float64],
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Fraction of marker-positive cells over radius r and height z of colonies.

    The cells of all positions are pooled with r the distance to the colony center
    and z the 'Z' cellData field (the centroid slice from linkMasksInZ, 1-based as
    MATLAB stores it) times round(zres / xres), both in pixels. The cell density
    comes from bins of equal volume; the positive fractions from bins holding about
    100 cells along r (and along z). Both are interpolated on a linear grid
    (scatteredInterpolant, D49), mirrored at r = 0, smoothed with a 7 micron
    Gaussian and resized to Zmax x Rmax pixels (2 Rmax without ``half``). The
    density outline is where the density exceeds 10% of its maximum.

    Parameters
    ----------
    positions : sequence of Colony
        colonies whose first cellData has XY, nucLevel, background and Z
    meta : Metadata
        xres, zres and nChannels
    channelThresholds : sequence of float
        per channel, a cell is positive above its threshold (background subtracted)
    options : mapping, optional
        - half: keep r >= 0 only, default False
        - channels: 0-based channels counted as 'any positive', default [1, 2, 3];
          NaN entries are skipped. The positive fractions are always of channels
          1, 2 and 3, as in MATLAB.
        - Rmax, Zmax: grid size in pixels, default the largest r plus 55 and the
          largest z plus 28

    Returns
    -------
    dict
        MATLAB's fields: density, density_scaled, anypositive_norm_scaled,
        negative_norm_scaled, negativeR_norm_scaled, negativeZ_norm_scaled,
        positive_norm_scaled, positiveR_norm_scaled, positiveZ_norm_scaled (lists of
        three), densitymask, densitymask_scaled, R, Z, r_scaled, z_scaled, Rmax, Zmax,
        boundaries (0-based (row, column) outlines of the mask objects).

        Deviation (docs/issues.md): without half, r_scaled runs from -Rmax to Rmax
        like the mirrored profiles (MATLAB stretches 0..Rmax over both halves).
    """
    options = dict(options or {})
    half = bool(options.get("half", False))
    channels = np.asarray(options.get("channels", [1, 2, 3]), dtype=np.float64)
    xres, zres = float(meta.xres or 0), float(meta.zres or 0)
    scalefactor = float(matlabRound(np.array(zres / xres)))

    # combine data from different positions (if any)
    Zs, Rs, levels = [], [], []
    for position in positions:
        cell = position.cellData[0]
        XY = np.asarray(cell.XY, dtype=np.float64).reshape(-1, 2)
        center = np.asarray(position.center, dtype=np.float64).reshape(-1, 2)[0]
        d = XY - center
        Zs.append(np.asarray(cell.extra["Z"], dtype=np.float64).ravel() * scalefactor)
        Rs.append(np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2))
        levels.append(
            np.asarray(cell.nucLevel, dtype=np.float64)
            - np.asarray(cell.background, dtype=np.float64).ravel()
        )
    Z = np.concatenate(Zs)
    R = np.concatenate(Rs)
    nucLevel = np.vstack(levels)

    # index for positive cells
    thresholds = np.asarray(channelThresholds, dtype=np.float64).ravel()
    positive = [nucLevel[:, ci] > thresholds[ci] for ci in range(meta.nChannels or 0)]

    Rmax = float(options["Rmax"]) if "Rmax" in options else float(R.max()) + _MARGIN
    Zmax = (
        float(options["Zmax"])
        if "Zmax" in options
        else float(Z.max()) + float(matlabRound(np.array(_MARGIN / 2)))
    )

    # create equal volume bins to obtain density
    Nbins = int(matlabRound(np.array(R.size / 100)))
    Redges = np.sqrt(linspace(0, Rmax**2, Nbins))
    # less Z bins needed for smooth result
    Zedges = linspace(0, Zmax, float(matlabRound(np.array(Nbins / 2))))
    totaldensity = histcounts2(R, Z, Redges, Zedges).T

    # grid of bin centers, interpolated on a linear grid
    Rgeqvol, Zgeqvol = np.meshgrid(
        binCenters(Redges, fromZero=True), binCenters(Zedges)
    )
    Rlin = linspace(0, Rmax, Nbins)
    Zlin = linspace(0, Zmax, float(matlabRound(np.array(Nbins * Zmax / Rmax))))
    Rgl, Zgl = np.meshgrid(Rlin, Zlin)
    totaldensity = interp2(Rgeqvol, Zgeqvol, totaldensity, Rgl, Zgl)
    totaldensity[np.isnan(totaldensity)] = 0

    # bins with a fixed number of cells along r or z; this prevents artifacts in low
    # density regions like the colony edge (unique: many cells can share a z)
    Redges = np.unique(np.sort(R)[::_POINTS_PER_BIN])
    zpts = int(matlabRound(np.array(_POINTS_PER_BIN * Rmax / Zmax)))
    Zedges = np.unique(np.sort(Z)[::zpts])

    # cell counts per bin; not a density (bin sizes vary), only used to normalize
    totalhist = histcounts2(R, Z, Redges, Zedges).T

    def hist(selected: NDArray[np.bool_]) -> NDArray[np.float64]:
        return histcounts2(R[selected], Z[selected], Redges, Zedges).T

    usedchannels = channels[~np.isnan(channels)].astype(np.int64)
    anypositive = np.zeros(R.size, dtype=bool)
    for ci in usedchannels:
        anypositive = anypositive | positive[ci]
    anyposhist = hist(anypositive)
    with np.errstate(invalid="ignore", divide="ignore"):
        anyposhist_norm = anyposhist / totalhist
        anyposhist_norm[np.isnan(anyposhist_norm)] = 0

        # negative hist
        neghist = totalhist - anyposhist
        neghistR_norm = neghist.sum(axis=0) / totalhist.sum(axis=0)
        neghistZ_norm = neghist.sum(axis=1) / totalhist.sum(axis=1)
        neghist_norm = neghist / totalhist

        # positive for channels 1, 2, 3
        poshist, poshist_norm, poshistR_norm, poshistZ_norm = [], [], [], []
        for ci in range(3):
            counts = hist(positive[ci + 1])
            poshist.append(counts)
            poshistR_norm.append(counts.sum(axis=0) / totalhist.sum(axis=0))
            poshistZ_norm.append(counts.sum(axis=1) / totalhist.sum(axis=1))
            normed = counts / totalhist
            normed[np.isnan(normed)] = 0
            poshist_norm.append(normed)

    # grid of bin centers
    r = binCenters(Redges, fromZero=True)
    z = binCenters(Zedges)
    Rg, Zg = np.meshgrid(r, z)

    # interpolate everything on the linear grid; normalized quantities are NaN where
    # the total is zero and are left out; nearest extrapolation keeps the fractions
    # adding up to 1 at the edge
    totalhist = interp2(Rg, Zg, totalhist, Rgl, Zgl)
    totalhist[np.isnan(totalhist)] = 0

    def scattered(V: NDArray[np.float64]) -> NDArray[np.float64]:
        # MATLAB: F = scatteredInterpolant(Rg(good), Zg(good), V(good), ...)
        good = ~np.isnan(V.T)
        return scatteredInterpolant(
            Rg.T[good], Zg.T[good], V.T[good], Rgl, Zgl, "linear", "nearest"
        )

    neghist = scattered(neghist)
    neghist_norm = scattered(neghist_norm)
    anyposhist_norm = scattered(anyposhist_norm)
    neghistR_norm = griddedLinearNearest(r, neghistR_norm, Rlin)
    neghistZ_norm = griddedLinearNearest(z, neghistZ_norm, Zlin)
    for ci in range(3):
        poshist[ci] = scattered(poshist[ci])
        poshist_norm[ci] = scattered(poshist_norm[ci])
        poshistR_norm[ci] = griddedLinearNearest(r, poshistR_norm[ci], Rlin)
        poshistZ_norm[ci] = griddedLinearNearest(z, poshistZ_norm[ci], Zlin)

    # mirror: a mirror boundary condition at R = 0 for smoothing
    def row(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return v.reshape(1, -1)

    totaldensity = mirror(totaldensity)
    totalhist = mirror(totalhist)
    neghist_norm = mirror(neghist_norm)
    anyposhist_norm = mirror(anyposhist_norm)
    neghistR_norm = mirror(row(neghistR_norm))
    neghist = mirror(neghist)
    poshist_norm = [mirror(p) for p in poshist_norm]
    poshistR_norm = [mirror(row(p)) for p in poshistR_norm]
    poshist = [mirror(p) for p in poshist]

    # smoothing, symmetric padding so the z-profiles have no artefacts at z = 0
    k = smoothingKernel(Rlin, xres)
    krow, kcol = kernelSums(k)

    def smooth(
        A: NDArray[np.float64], kernel: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.asarray(imfilter(A, kernel, "symmetric"), dtype=np.float64)

    totaldensity = smooth(totaldensity, k)
    totalhist = smooth(totalhist, k)
    neghist = smooth(neghist, k)
    neghist_norm = smooth(neghist_norm, k)
    anyposhist_norm = smooth(anyposhist_norm, k)
    neghistR_norm = smooth(neghistR_norm, krow)
    neghistZ_norm = smooth(neghistZ_norm.reshape(-1, 1), kcol)
    for ci in range(3):
        poshist[ci] = smooth(poshist[ci], k)
        poshist_norm[ci] = smooth(poshist_norm[ci], k)
        poshistR_norm[ci] = smooth(poshistR_norm[ci], krow)
        poshistZ_norm[ci] = smooth(poshistZ_norm[ci].reshape(-1, 1), kcol)

    # cut back in half after smoothing if needed (MATLAB s = size/2 + 1, 1-based)
    if half:
        s = neghist.shape[1] // 2
        neghist = neghist[:, s:]
        neghist_norm = neghist_norm[:, s:]
        anyposhist_norm = anyposhist_norm[:, s:]
        neghistR_norm = neghistR_norm[:, s:]
        totaldensity = totaldensity[:, s:]
        totalhist = totalhist[:, s:]
        for ci in range(3):
            poshist[ci] = poshist[ci][:, s:]
            poshist_norm[ci] = poshist_norm[ci][:, s:]
            poshistR_norm[ci] = poshistR_norm[ci][:, s:]

    # density outline: 10% of the maximal density
    densitycutoff = float(totaldensity.max()) * 0.1
    mask = totaldensity > densitycutoff

    # scale to original proportions for scatter overlays
    newsize = [Zmax, Rmax] if half else [Zmax, 2 * Rmax]
    density_scaled = imresize(totaldensity, newsize)
    mask_scaled = density_scaled > densitycutoff
    negative_norm_scaled = imresize(neghist_norm, newsize) * mask_scaled
    anypositive_norm_scaled = imresize(anyposhist_norm, newsize) * mask_scaled
    negativeR_norm_scaled = imresize(neghistR_norm, [1, newsize[1]]).ravel()
    negativeZ_norm_scaled = imresize(neghistZ_norm, [newsize[0], 1]).ravel()
    # without half the profiles are mirrored, so r runs from -Rmax (MATLAB stretches
    # Rgl(1,:), 0..Rmax, over both halves)
    rline = Rlin if half else np.concatenate([-Rlin[::-1], Rlin])
    r_scaled = imresize(row(rline), [1, newsize[1]]).ravel()
    z_scaled = imresize(Zlin.reshape(-1, 1), [newsize[0], 1]).ravel()
    positive_norm_scaled = [imresize(p, newsize) * mask_scaled for p in poshist_norm]
    positiveR_norm_scaled = [
        imresize(p, [1, newsize[1]]).ravel() for p in poshistR_norm
    ]
    positiveZ_norm_scaled = [
        imresize(p, [newsize[0], 1]).ravel() for p in poshistZ_norm
    ]

    # outline: object boundaries only (MATLAB 'noholes')
    B, _, N, _ = bwboundaries(mask_scaled)

    return {
        "density": totaldensity,
        "density_scaled": density_scaled,
        "anypositive_norm_scaled": anypositive_norm_scaled,
        "negative_norm_scaled": negative_norm_scaled,
        "negativeR_norm_scaled": negativeR_norm_scaled,
        "negativeZ_norm_scaled": negativeZ_norm_scaled,
        "positive_norm_scaled": positive_norm_scaled,
        "positiveR_norm_scaled": positiveR_norm_scaled,
        "positiveZ_norm_scaled": positiveZ_norm_scaled,
        "densitymask": mask,
        "densitymask_scaled": mask_scaled,
        "R": R,
        "Z": Z,
        "r_scaled": r_scaled,
        "z_scaled": z_scaled,
        "Rmax": Rmax,
        "Zmax": Zmax,
        "boundaries": B[:N],
    }
