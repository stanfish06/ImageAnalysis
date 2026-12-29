"""Python port of imageanalysis/micropattern/plotRadialProfiles.m."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.colormaps import lines
from imageanalysis.general.shared import (
    imfilter,
    interp1,
    linspace,
    matlabRound,
    matlabSum,
    nanmean,
    nanstd,
)
from imageanalysis.micropattern._radial import radialDistance, trueRadius

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pandas as pd

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.Metadata import Metadata

_FONTSIZE = 20
_LINEWIDTH = 3
# radial grid: step and margin past the nominal radius, micron
_GRID_STEP = 3.0
_GRID_MARGIN = 50.0
# cells per bin (and bin overlap) of the profiles of single colonies
_COLONY_POINTS_PER_BIN = 10
# with edgeDistance, profiles stop at this multiple of the nominal radius
_EDGE_CUTOFF = 1.05
# per-colony standard deviation, averaged over this many grid points
_COLSTD_SMOOTHING = 5
# rows of lines(5) in plotting order, MATLAB's colors([2 5 1 3 4],:)
_COLOR_ORDER = [1, 4, 0, 2, 3]


def _binnedProfiles(
    R: NDArray[np.float64],
    values: Sequence[NDArray[np.float64]],
    pointsPerBin: int,
    overlap: int,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """
    Mean radius and per-channel nanmean and nanstd in bins of equal cell counts.

    The cells are sorted by R and cut at round(linspace(1, n, round(n / pointsPerBin)))
    (1-based); each bin reaches overlap cells past its edges for smoothness.
    """
    I = np.argsort(R, kind="stable")
    N = int(matlabRound(np.array(I.size / pointsPerBin)))
    edges = matlabRound(linspace(1, I.size, N)).astype(np.int64)
    nbins = max(N - 1, 0)
    r = np.zeros(nbins, dtype=np.float64)
    means = [np.zeros((nbins, v.shape[1]), dtype=np.float64) for v in values]
    stds = [np.zeros((nbins, v.shape[1]), dtype=np.float64) for v in values]
    for i in range(nbins):
        start = max(int(edges.min()), int(edges[i]) - overlap)
        stop = min(int(edges[i + 1]) + overlap, int(edges.max()))
        ptidx = I[np.arange(start, stop + 1) - 1]
        r[i] = matlabSum(R[ptidx]) / ptidx.size
        for v, m, s in zip(values, means, stds, strict=True):
            for ci in range(v.shape[1]):
                m[i, ci] = nanmean(v[ptidx, ci])
                s[i, ci] = nanstd(v[ptidx, ci])
    return r, means, stds


def _columnLimits(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """[min max] per column ignoring NaN, as MATLAB's min and max; NaN for all-NaN."""
    limits = np.full((A.shape[1], 2), np.nan, dtype=np.float64)
    for ci in range(A.shape[1]):
        column = A[~np.isnan(A[:, ci]), ci]
        if column.size:
            limits[ci] = column.min(), column.max()
    return limits


def plotRadialProfiles(
    stats: cellStats, meta: Metadata, options: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Average radial profiles of a condition, with equal numbers of cells per bin.

    Nuclear and cytoplasmic levels and their ratio are averaged in bins of
    pointsPerBin cells sorted by distance (half a bin of overlap), for all colonies
    of the condition together; this avoids artefacts from a few junk points on the
    colony edge. Each colony also gets its own profile (bins of 10 cells), whose
    standard deviation over colonies, smoothed over 5 grid points, is the
    'perColony' error. Profiles are interpolated (linear, extrapolated) on a grid
    every 3 micron up to 50 micron past the nominal radius and cut where there is no
    data. The chosen channels are drawn in the current matplotlib axes (MATLAB: hold
    on in the current axes).

    Deviations (docs/issues.md): ratio channels without cytoplasmic channels plot
    (MATLAB errors on an undefined plotcount2); log1p of a negative level is NaN
    (MATLAB: complex). Sample-keyed outputs are dicts keyed by the sample id (MATLAB:
    cells indexed by it).

    Parameters
    ----------
    stats : cellStats
        XY, nucLevel, cytLevel, sample and radiusMicron
    meta : Metadata
        xres, nChannels and channelLabel
    options : mapping
        - conditionIdx: 0-based condition (required; MATLAB: 1-based)
        - nucChannels, cytChannels, ratioChannels: 0-based channels to plot (at
          least one of them)
        - normalize: scale each profile to [0, 1] by nuclimits, cytlimits,
          ratiolimits (nc x 2, default the profile's min and max) (False)
        - std: draw error bands (False), stdMethod 'perColony' or 'neighborCells'
        - pointsPerBin: 400; useTrueRadius: True; edgeDistance: True
        - time: 0-based time point (default the last; MATLAB: 1-based)
        - ratioMode: 'N:C' or 'C:N'; log1p: log2 of the nuclear levels (False)
        - interpmethod: 'linear'; lw: 3; legend: True; colors; FontSize: 20

    Returns
    -------
    dict
        r (the grid), nuc_profile, nuc_profile_std, cyt_profile, cyt_profile_std,
        ratio_profile, ratio_profile_std (grid x channels), celldensity (per sample
        id, on the grid in edge distance), nuc_profile_colstd, cyt_profile_colstd,
        trueradius (radius used per sample id) and datatable (a DataFrame with r and
        a column ``<name>_<channel>`` per profile and channel)
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    normalize = bool(options.get("normalize", False))
    if not any(k in options for k in ("nucChannels", "cytChannels", "ratioChannels")):
        raise ValueError("please specify channels")

    def channelList(key: str) -> list[int]:
        return [int(c) for c in np.atleast_1d(np.asarray(options.get(key, []))).ravel()]

    nucChannels = channelList("nucChannels")
    cytChannels = channelList("cytChannels")
    ratioChannels = channelList("ratioChannels")
    lw = float(options.get("lw", _LINEWIDTH))
    showLegend = bool(options.get("legend", True))
    if "colors" in options:
        colors = np.asarray(options["colors"], dtype=np.float64)
    else:
        colors = lines(5)[_COLOR_ORDER]
    showStd = bool(options.get("std", False))
    stdMethod = str(options.get("stdMethod", "perColony"))
    if stdMethod not in ("perColony", "neighborCells"):
        # MATLAB leaves the error undefined and fails on its first use
        raise ValueError(f"unknown stdMethod {stdMethod!r}")
    fs = float(options.get("FontSize", _FONTSIZE))
    if "conditionIdx" not in options:
        raise ValueError("please specify options['conditionIdx']")
    condi = int(options["conditionIdx"])
    ptsperbin = int(options.get("pointsPerBin", 400))
    useTrueRadius = bool(options.get("useTrueRadius", True))
    edgeDistance = bool(options.get("edgeDistance", True))
    time = int(options.get("time", len(stats.XY[condi]) - 1))
    ratioMode = str(options.get("ratioMode", "N:C"))
    interpmethod = str(options.get("interpmethod", "linear"))
    log1p = bool(options.get("log1p", False))
    channelLabel = list(meta.channelLabel or [])
    nc = meta.nChannels or 0

    def onGrid(x: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
        return interp1(x, v, radialgrid, method=interpmethod, extrap=True)

    # average with an equal number of cells per bin for all colonies combined;
    # this reduces artefacts due to small numbers of junk points on the colony edge
    XY = stats.XY[condi][time]
    if XY is None:
        raise ValueError(f"condition {condi} has no cell positions")
    R = radialDistance(XY) * float(meta.xres or 0)
    nL = np.array(stats.nucLevel[condi][time], dtype=np.float64)
    cL = np.asarray(stats.cytLevel[condi][time], dtype=np.float64)
    # nL and cL are already background subtracted
    match ratioMode:
        case "N:C":
            ratio = nL / cL
        case "C:N":
            ratio = cL / nL
        case _:
            # MATLAB leaves ratio undefined and fails on its first use
            raise ValueError(f"unknown ratioMode {ratioMode!r}")
    rpref = f"{ratioMode} ratio "
    print(rpref)

    if log1p:
        # MATLAB: log2 is complex for negative levels; numpy gives NaN
        with np.errstate(invalid="ignore", divide="ignore"):
            nL[:, :nc] = np.log2(nL[:, :nc])

    # a regularly spaced grid for interpolation
    nominalradius = float(stats.radiusMicron[condi])
    maxradius = nominalradius + _GRID_MARGIN
    Ngrid = int(matlabRound(np.array(maxradius / _GRID_STEP)))
    radialgrid = linspace(0, maxradius, Ngrid)

    # profiles of individual colonies
    nuc_profiles: dict[int, NDArray[np.float64]] = {}
    cyt_profiles: dict[int, NDArray[np.float64]] = {}
    ratio_profiles: dict[int, NDArray[np.float64]] = {}
    celldensity: dict[int, NDArray[np.float64]] = {}
    radii: dict[int, float] = {}
    sampleNow = stats.sample[condi][time]
    # MATLAB takes the samples from the first time point
    for si in np.unique(stats.sample[condi][0]):
        sbi = sampleNow == si
        Rs = R[sbi]
        trueradius, density, xi = trueRadius(Rs, nominalradius)
        if useTrueRadius:
            radius = trueradius
            if time == 0:
                print("adjusting for true radius of colony")
        else:
            radius = nominalradius
        radii[int(si)] = radius

        r_tmp, means, _ = _binnedProfiles(
            Rs,
            [nL[sbi], cL[sbi], ratio[sbi]],
            _COLONY_POINTS_PER_BIN,
            _COLONY_POINTS_PER_BIN,
        )
        # convert radius to edge distance
        if edgeDistance:
            r_tmp = radius - r_tmp
            R[sbi] = radius - R[sbi]

        # interpolate on the radial grid; skip empty or nearly empty colonies
        if r_tmp.size > 1:
            nuc_profiles[int(si)] = onGrid(r_tmp, means[0][:, :nc])
            cyt_profiles[int(si)] = onGrid(r_tmp, means[1][:, :nc])
            ratio_profiles[int(si)] = onGrid(r_tmp, means[2][:, :nc])
            celldensity[int(si)] = onGrid(radius - xi, density)
        else:
            for profiles in (nuc_profiles, cyt_profiles, ratio_profiles):
                profiles[int(si)] = np.full((Ngrid, nc), np.nan, dtype=np.float64)
            celldensity[int(si)] = np.full(Ngrid, np.nan, dtype=np.float64)

    # average over all colonies with an equal number of cells per bin
    r_tmp, means, stds = _binnedProfiles(
        R, [nL, cL, ratio], ptsperbin, int(matlabRound(np.array(ptsperbin / 2)))
    )
    nuc_profile, cyt_profile, ratio_profile = (onGrid(r_tmp, m[:, :nc]) for m in means)
    nuc_profile_std, cyt_profile_std, ratio_profile_std = (
        onGrid(r_tmp, s[:, :nc]) for s in stds
    )

    # alternative error bar: std over colonies; the std of a few colonies is noisy
    # but the true std varies smoothly, so it is averaged between neighbors
    def colonyStd(profiles: dict[int, NDArray[np.float64]]) -> NDArray[np.float64]:
        stack = np.stack(list(profiles.values()), axis=2)
        std = np.zeros(stack.shape[:2], dtype=np.float64)
        for g in range(stack.shape[0]):
            for ci in range(stack.shape[1]):
                std[g, ci] = nanstd(stack[g, ci])
        kernel = np.ones((_COLSTD_SMOOTHING, 1), dtype=np.float64) / _COLSTD_SMOOTHING
        return imfilter(std, kernel, boundary="replicate")

    nuc_profile_colstd = colonyStd(nuc_profiles)
    cyt_profile_colstd = colonyStd(cyt_profiles)
    ratio_profile_colstd = colonyStd(ratio_profiles)

    # cut off the plot where there is no data, or with edge distances where the
    # colony is much larger than the nominal radius
    if edgeDistance:
        cut = radialgrid > nominalradius * _EDGE_CUTOFF
    else:
        cut = radialgrid > max(radii.values())
    for A in (
        nuc_profile,
        cyt_profile,
        ratio_profile,
        nuc_profile_colstd,
        cyt_profile_colstd,
        ratio_profile_colstd,
    ):
        A[cut] = np.nan

    # limits for normalization
    nuclimits = np.asarray(options.get("nuclimits", _columnLimits(nuc_profile)))
    cytlimits = np.asarray(options.get("cytlimits", _columnLimits(cyt_profile)))
    ratiolimits = np.asarray(options.get("ratiolimits", _columnLimits(ratio_profile)))
    if normalize:
        for ci in range(nc):
            nuc_range = nuclimits[ci, 1] - nuclimits[ci, 0]
            cyt_range = cytlimits[ci, 1] - cytlimits[ci, 0]
            ratio_range = ratiolimits[ci, 1] - ratiolimits[ci, 0]
            nuc_profile[:, ci] = (nuc_profile[:, ci] - nuclimits[ci, 0]) / nuc_range
            cyt_profile[:, ci] = (cyt_profile[:, ci] - cytlimits[ci, 0]) / cyt_range
            nuc_profile_std[:, ci] = nuc_profile_std[:, ci] / nuc_range
            cyt_profile_std[:, ci] = cyt_profile_std[:, ci] / cyt_range
            nuc_profile_colstd[:, ci] = nuc_profile_colstd[:, ci] / nuc_range
            cyt_profile_colstd[:, ci] = cyt_profile_colstd[:, ci] / cyt_range
            ratio_profile[:, ci] = (
                ratio_profile[:, ci] - ratiolimits[ci, 0]
            ) / ratio_range
            ratio_profile_std[:, ci] = ratio_profile_std[:, ci] / ratio_range
            ratio_profile_colstd[:, ci] = ratio_profile_colstd[:, ci] / ratio_range

    r = radialgrid
    ax = plt.gca()
    legendentries: list[str] = []
    plotcount = 0
    for ci in nucChannels:
        ax.plot(r, nuc_profile[:, ci], linewidth=lw, color=colors[plotcount])
        plotcount += 1
        legendentries.append(channelLabel[ci])
    # fix: defined without cytoplasmic channels (MATLAB errors for ratio channels)
    plotcount2 = plotcount
    for ci in reversed(cytChannels):
        ax.plot(r, cyt_profile[:, ci], linewidth=lw, color=colors[plotcount2])
        plotcount2 += 1
        legendentries.append(f"cyt {channelLabel[ci]}")
    plotcount3 = plotcount2
    for ci in reversed(ratioChannels):
        ax.plot(r, ratio_profile[:, ci], linewidth=_LINEWIDTH, color=colors[plotcount3])
        plotcount3 += 1
        legendentries.append(f"{rpref}{channelLabel[ci]}")

    def band(
        profile: NDArray[np.float64], err: NDArray[np.float64], color: Any
    ) -> None:
        plerr = profile + err
        minerr = profile - err
        good = ~np.isnan(plerr)
        ax.fill(
            np.concatenate([r[good], r[good][::-1]]),
            np.concatenate([plerr[good], minerr[good][::-1]]),
            color=color,
            alpha=0.2,
            edgecolor="none",
        )

    perColony = stdMethod == "perColony"
    unit = " (a.u.)" if normalize else ""
    if nucChannels:
        plotcount = 0
        for cii, ci in enumerate(nucChannels):
            if showStd:
                err = nuc_profile_colstd if perColony else nuc_profile_std
                # MATLAB colors the band by the channel's position, not plotcount
                band(nuc_profile[:, ci], err[:, ci], colors[cii])
                plotcount += 1
        ax.set_ylabel(("log( intensity )" if log1p else "intensity") + unit)
    # fix: defined without cytoplasmic channels, as above
    plotcount2 = plotcount
    if cytChannels:
        plotcount2 = plotcount
        for ci in reversed(cytChannels):
            if showStd:
                err = cyt_profile_colstd if perColony else cyt_profile_std
                band(cyt_profile[:, ci], err[:, ci], colors[plotcount2])
                plotcount2 += 1
        ax.set_ylabel(("log(intensity)" if log1p else "intensity") + unit)
    if ratioChannels:
        plotcount3 = plotcount2
        for ci in reversed(ratioChannels):
            if showStd:
                err = ratio_profile_colstd if perColony else ratio_profile_std
                # extrapolated errors can be negative; MATLAB draws them flipped
                ax.errorbar(
                    r,
                    ratio_profile[:, ci],
                    np.abs(err[:, ci]),
                    linewidth=1,
                    color=colors[plotcount3],
                )
                plotcount3 += 1
        ax.set_ylabel("ratio (a.u.)" if normalize else "ratio")

    if showLegend:
        ax.legend(legendentries, loc="upper right")
    xlabel = "edge distance (\u00b5m)" if edgeDistance else "r (\u00b5m)"
    ax.set_xlabel(xlabel, fontsize=fs, fontweight="bold")
    ax.tick_params(labelsize=fs, width=2)
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    datatable = _datatable(
        r,
        {
            "nuc_profile": nuc_profile,
            "nuc_profile_std": nuc_profile_std,
            "nuc_profile_colstd": nuc_profile_colstd,
            "cyt_profile_colstd": cyt_profile_colstd,
            "cyt_profile": cyt_profile,
            "cyt_profile_std": cyt_profile_std,
            "ratio_profile": ratio_profile,
            "ratio_profile_std": ratio_profile_std,
        },
        pd,
    )
    return {
        "r": r,
        "nuc_profile": nuc_profile,
        "nuc_profile_std": nuc_profile_std,
        "cyt_profile": cyt_profile,
        "cyt_profile_std": cyt_profile_std,
        "ratio_profile": ratio_profile,
        "ratio_profile_std": ratio_profile_std,
        "celldensity": celldensity,
        "nuc_profile_colstd": nuc_profile_colstd,
        "cyt_profile_colstd": cyt_profile_colstd,
        "trueradius": radii,
        "datatable": datatable,
    }


def _datatable(
    r: NDArray[np.float64], profiles: dict[str, NDArray[np.float64]], pd: Any
) -> pd.DataFrame:
    """MATLAB's table of r and the profiles; matrix variables split per channel."""
    columns: dict[str, NDArray[np.float64]] = {"r": r}
    for name, A in profiles.items():
        for ci in range(A.shape[1]):
            columns[f"{name}_{ci}"] = A[:, ci]
    return pd.DataFrame(columns)
