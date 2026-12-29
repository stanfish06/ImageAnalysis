from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.colormaps import lines
from imageanalysis.general.shared import ksdensity, linspace
from imageanalysis.micropattern._radial import radialDistance, sampleStats, trueRadius

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.Metadata import Metadata

# kernel bandwidth of the profiles, micron; MATLAB sets bw = 15 but overwrites it with
# the 5 of the true radius estimate before the first use
_BANDWIDTH = 5.0
# evaluation points from 0 to the largest true radius
_NPOINTS = 100
_FONTSIZE = 20
_LINEWIDTH = 3
# rows of lines(8) in plotting order, MATLAB's colors([2 5 1 3 4 6 7 8],:)
_COLOR_ORDER = [1, 4, 0, 2, 3, 5, 6, 7]


def radialPositive(
    stats: cellStats,
    condi: int,
    meta: Metadata,
    combos: Sequence[Sequence[int]] | None = None,
    options: Mapping[str, Any] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Radial profile of the fraction of marker-positive cells, plotted per channel.

    Per marker channel, the positive fraction at distance r is
    ``(npos / n) * fpos(r) / f(r)``, with f and fpos kernel density estimates (normal
    kernel, bandwidth 5 micron, reflection boundary correction) of the radii of all
    cells and of the cells above the channel threshold. Each sample (colony) gets its
    own profile and the standard deviation over samples is the error band; the
    returned profile pools all samples. Radii are distances from the colony center,
    or edge distances (radius minus distance) with ``edgeDistance``; the radius is
    the nominal one or the estimated true radius (``useTrueRadius``). The profiles
    and the error bands are drawn in the current matplotlib figure (cleared first,
    MATLAB: clf).

    Deviations (docs/issues.md): all samples are evaluated on one grid from 0 to the
    largest true radius (MATLAB grows the grid sample by sample, so the standard
    deviation mixes radii); a combination without positive cells in a sample is 0
    there (MATLAB keeps the previous sample's profile); combos may be omitted
    (MATLAB errors in the legend); the error bands span the non-NaN part of the
    profile (MATLAB errors on a NaN).

    Parameters
    ----------
    stats : cellStats
        XY (pixels from the colony center), nucLevel, sample, radiusMicron,
        markerChannels and thresholds; the first time point is used
    condi : int
        0-based condition (MATLAB: 1-based)
    meta : Metadata
        xres and channelLabel
    combos : sequence of pairs of int, optional
        0-based channel pairs for the fraction positive for both (MATLAB: 1-based)
    options : mapping, optional
        - useTrueRadius: use the estimated colony radius (False)
        - edgeDistance: distance from the edge instead of the center (True)
        - channelOrder: 0-based positions in markerChannels to plot, in order
        - FontSize: 20

    Returns
    -------
    P : numpy.ndarray
        positive fraction of all samples pooled, one row per channel up to the
        largest marker channel (0-based rows; other rows 0), at xi
    xi : numpy.ndarray
        radii, micron
    Pstd : numpy.ndarray
        standard deviation of the per-sample fractions, rows as P
    """
    import matplotlib.pyplot as plt

    if options is None:
        print("no options passed, using defaults")
        options = {}
    useTrueRadius = bool(options.get("useTrueRadius", False))
    edgeDistance = bool(options.get("edgeDistance", True))
    markerChannels = np.asarray(stats.markerChannels, dtype=np.int64).ravel()
    order = np.asarray(
        options.get("channelOrder", np.arange(markerChannels.size)), dtype=np.int64
    ).ravel()
    fs = float(options.get("FontSize", _FONTSIZE))
    channels = markerChannels[order]
    pairs = [] if combos is None else [(c[0], c[1]) for c in combos]
    if stats.thresholds is None:
        raise ValueError("stats.thresholds is not set; run getThresholds first")
    thresholds = np.asarray(stats.thresholds, dtype=np.float64).ravel()
    channelLabel = list(meta.channelLabel or [])

    XY = stats.XY[condi][0]
    if XY is None:
        raise ValueError(f"condition {condi} has no cell positions")
    nucLevel = stats.nucLevel[condi][0]
    sample = stats.sample[condi][0]
    R = radialDistance(XY) * float(meta.xres or 0)
    nominalradius = float(stats.radiusMicron[condi])

    sampleid = np.unique(sample)
    Nsamples = sampleid.size
    # fix: estimate every true radius first so all samples share one grid
    trueradius = np.array(
        [trueRadius(R[sample == s], nominalradius)[0] for s in sampleid],
        dtype=np.float64,
    )
    xi = linspace(0, float(trueradius.max()), _NPOINTS)

    def fraction(
        Rall: NDArray[np.float64], Rpos: NDArray[np.float64], npos: int, n: int
    ) -> NDArray[np.float64]:
        f = ksdensity(Rall, xi, Bandwidth=_BANDWIDTH, BoundaryCorrection="reflection")[
            0
        ]
        fpos = ksdensity(
            Rpos, xi, Bandwidth=_BANDWIDTH, BoundaryCorrection="reflection"
        )[0]
        return (npos / n) * fpos / f

    P = np.zeros((int(channels.max()) + 1, xi.size), dtype=np.float64)
    Psample: list[NDArray[np.float64]] = []
    # the last iteration combines all samples
    for si in range(Nsamples + 1):
        if si < Nsamples:
            sampleidx = sample == sampleid[si]
        else:
            sampleidx = np.ones(sample.shape, dtype=bool)
        Rs = R[sampleidx]
        if si < Nsamples:
            if useTrueRadius:
                radius = float(trueradius[si])
                print("adjusting for true radius of colony")
            else:
                radius = nominalradius
            # convert radius to edge distance
            if edgeDistance:
                Rs = radius - Rs
                R[sampleidx] = Rs

        for ci in channels:
            posidx = nucLevel[sampleidx, ci] > thresholds[ci]
            npos = int(np.count_nonzero(posidx))
            n = int(np.count_nonzero(sampleidx))
            if npos > 0:
                P[ci] = fraction(Rs, Rs[posidx], npos, n)
            else:
                # MATLAB: fpos = xi*0, so the fraction is 0 (NaN where f is 0)
                f = ksdensity(
                    Rs, xi, Bandwidth=_BANDWIDTH, BoundaryCorrection="reflection"
                )[0]
                P[ci] = (npos / n) * (xi * 0) / f
                warnings.warn(
                    f"no positive cells for {channelLabel[ci]}",
                    UserWarning,
                    stacklevel=2,
                )
        Psample.append(P.copy())

    Pstd = np.zeros_like(P)
    for ci in channels:
        Pstd[ci] = sampleStats([p[ci] for p in Psample[:Nsamples]])[0]

    Pc = np.zeros((len(pairs), xi.size), dtype=np.float64)
    Pcstd = np.zeros_like(Pc)
    Pcavg = np.zeros_like(Pc)
    if pairs:
        Pcsample: list[NDArray[np.float64]] = []
        for si in range(Nsamples + 1):
            if si == Nsamples:
                sampleidx = np.ones(sample.shape, dtype=bool)
            else:
                sampleidx = sample == sampleid[si]
            Rs = R[sampleidx]
            # fix: reset per sample (MATLAB keeps the previous sample's profile of a
            # combination without positive cells)
            Pc = np.zeros((len(pairs), xi.size), dtype=np.float64)
            for ci, (a, b) in enumerate(pairs):
                posidx = (
                    (nucLevel[:, a] > thresholds[a])
                    & (nucLevel[:, b] > thresholds[b])
                    & sampleidx
                )
                npos = int(np.count_nonzero(posidx))
                if npos > 0:
                    Pc[ci] = fraction(
                        Rs, R[posidx], npos, int(np.count_nonzero(sampleidx))
                    )
                else:
                    warnings.warn(
                        f"no positive cells for combo {a} {b}",
                        UserWarning,
                        stacklevel=2,
                    )
            Pcsample.append(Pc.copy())
        for ci in range(len(pairs)):
            Pcstd[ci], Pcavg[ci] = sampleStats([p[ci] for p in Pcsample[:Nsamples]])

    colors = lines(8)[_COLOR_ORDER]
    fig = plt.gcf()
    fig.clf()
    ax = fig.add_subplot()
    for i, c in enumerate(channels):
        ax.plot(xi, P[c], linewidth=_LINEWIDTH, color=colors[i])
    for i in range(len(pairs)):
        ax.plot(xi, Pcavg[i], linewidth=_LINEWIDTH, color=colors[channels.size + i])
    # error bands; fix: over the non-NaN part only
    bands = [(P[c], Pstd[c], colors[i]) for i, c in enumerate(channels)]
    bands += [(Pc[i], Pcstd[i], colors[channels.size + i]) for i in range(len(pairs))]
    for profile, err, color in bands:
        good = ~np.isnan(profile)
        x = xi[good]
        ax.fill(
            np.concatenate([x, x[::-1]]),
            np.concatenate(
                [profile[good] + err[good], (profile[good] - err[good])[::-1]]
            ),
            color=color,
            alpha=0.2,
            edgecolor="none",
        )
    legendstr = [channelLabel[c] for c in channels]
    legendstr += [f"{channelLabel[a]} & {channelLabel[b]}" for a, b in pairs]
    ax.legend(
        legendstr,
        fontsize=fs - 10,
        loc="upper right" if edgeDistance else "upper left",
    )
    ax.set_box_aspect(1)
    ax.set_xlim(0, float(trueradius.max()))
    ax.set_xlabel("edge distance ( \u00b5m )", fontsize=fs, fontweight="bold")
    ax.set_ylabel("positive fraction ", fontsize=fs, fontweight="bold")
    ax.tick_params(labelsize=fs, width=2)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    return P, xi, Pstd
