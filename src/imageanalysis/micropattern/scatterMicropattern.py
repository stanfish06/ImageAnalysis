from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from imageanalysis.general.colormaps import lines
from imageanalysis.general.shared import interp2, ksdensity, num2str

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.Metadata import Metadata

# default channel triples (x, y, color), 0-based
_CHANNEL_COMBOS = [[2, 1, 3], [3, 2, 1], [3, 1, 2]]
# levels are divided by threshold / (e - 1), so log(1 + threshold) = 1
_E1 = np.exp(1) - 1
# fraction of cells saturated at each end of the density colors
_DENSITY_TOL = 0.02
# z of the third channel is cut at this many norms in the shuffled plots
_ZCUT = 3
# figure size in inches at 100 dpi: MATLAB's 'Position' in pixels
_FIGSIZE = (7, 5)
_FIGSIZE_COMBINED = (6, 5)
_LEGEND_FONT_SIZE = 20


def _log1(x: Any) -> Any:
    """MATLAB's ``log(1 + x)``; NaN below -1 (MATLAB: complex)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(1 + np.asarray(x, dtype=np.float64))


def _style(ax: Any, lw: float, fs: float) -> None:
    """MATLAB's LineWidth, FontSize, FontWeight bold and axis square."""
    for spine in ax.spines.values():
        spine.set_linewidth(lw)
    ax.tick_params(labelsize=fs, width=lw)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(fs)
    ax.yaxis.label.set_fontsize(fs)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.set_box_aspect(1)


def scatterMicropattern(
    stats: cellStats,
    meta: Metadata,
    dataDir: Path,
    options: dict[str, Any],
) -> dict[str, Any]:
    """
    Scatter the nuclear levels of channel pairs per cell and save the plots.

    Per condition in ``options['conditionIdx']`` and channel triple (x, y, color) it
    saves one plot per case: 1 colored by the third channel
    (``<x>_<y>_<condition>_scatter_<third>.png``), 2 by the distance from the
    colony edge or center (``_scatter_dist``, micropatterns only), 3 by the point
    density from a 2-D kernel density estimate (``_scatter_density``). Levels are
    divided by the norm (the threshold, by threshold / (e - 1) for log1p channels)
    and log1p channels are shown as log(1 + level). Each plot carries the
    percentage of cells in each threshold quadrant (also printed). With
    ``conditionsCombined`` it also saves the conditions combined, colored by
    condition (``<x>_<y>_<conditionIdx>_scatter_conditions.png``), and shuffled,
    colored by the third channel and by condition (``_scatter3_conditions``,
    ``_scatter_conditions_shuffle``). File names carry the 0-based indices.

    The combined plots keep MATLAB's older code: their norm is always threshold /
    (e - 1), and they log-transform only when every channel is log1p (MATLAB's ``if
    log1p`` on the vector). The third channel is clipped at 0 only when no channel
    is log1p, for the same reason. log(1 + x) below x = -1 is NaN (MATLAB: complex,
    whose real part the density case uses).

    Differences from MATLAB, where MATLAB errors:

    - ``axisLabel`` is optional; MATLAB reads it before checking for it
    - with one threshold line shown, the label of the right half sits at the
      middle of the x range above the threshold; MATLAB passes a vector x to
      ``text``
    - the shuffled plots run cases 1 and 2 only; MATLAB also runs case 3 with the
      colors of the previous case, which errors for conditions of different sizes
    - the combined plots do not compute the unused edge distance, which needs
      ``radiusMicron`` (absent for 'Disordered')
    - more than 7 conditions cycle through the 7 condition colors

    Parameters
    ----------
    stats : cellStats
        ``nucLevel``, ``cytLevel``, ``XY`` (relative to the colony center, in
        pixels) per condition at the first time point, and ``lim`` per channel
    meta : Metadata
        ``xres``, ``channelLabel``, ``conditions``, ``nChannels``
    dataDir : pathlib.Path
        folder for the plots
    options : dict
        imageType : str
            'MP' (micropatterns, cases 1-3) or 'Disordered' (cases 1 and 3)
        conditionIdx : sequence of int
            conditions, 0-based
        channelThresholds : array_like
            1 x nChannels, or nConditions x nChannels (one row per condition)
        channelCombos : sequence of sequence of int, optional
            channel triples, 0-based; default [[2, 1, 3], [3, 2, 1], [3, 1, 2]]
        normIdx : sequence of int, optional
            per condition, the row of ``channelThresholds``/``norm`` to normalize
            by; default 0
        norm : array_like, optional
            nNorms x nChannels x 2: offset and scale per channel, instead of the
            threshold
        log1p : sequence of bool, optional
            per channel; default all True
        selectDisType : sequence of int, optional
            per channel 1 nuclear, 2 cytoplasmic, 3 N:C ratio, 4 C:N ratio;
            default 1
        axisLabel : sequence of str, optional
            per channel, prefixed with 'cyto', 'NCratio', 'CNratio' by type
        channelMax : sequence of float, optional
            per channel axis maximum in units of the norm; default ``stats.lim``
        radiusMicron : float
            colony radius for the distance (case 2 and 'MP' results)
        edgeDistance : bool, optional
            distance from the edge (default) or from the center
        conditionsCombined : bool, optional
            also the combined plots, default True
        colorDensity : bool, optional
            False drops the density case, unless imageType sets the cases
        showThreshold : sequence of bool, optional
            per channel, draw its threshold line and quadrant labels
        minimal : bool, optional
            no colorbar, ticks or labels, larger font
        title : bool, optional
            condition as title, default True
        checkPos : sequence of array_like, optional
            per condition, cells to mark in magenta (1) at their levels
        legendstr : sequence of str, optional
            legend of the plot colored by condition

    Returns
    -------
    dict
        ``dataTable``: pandas DataFrame of the last plotted condition and triple,
        the three channels (as plotted), ``distance`` ('MP') and ``density``;
        empty for other image types
    """
    import matplotlib.pyplot as plt

    nChannels = meta.nChannels or 0
    labels = list(meta.channelLabel or [])
    conditions = meta.conditionsLinear
    if "channelCombos" in options:
        channelCombos = [list(c) for c in options["channelCombos"]]
        if min(len(c) for c in channelCombos) < 3:
            raise ValueError("channel combos needs 3 channels, e.g. [[2, 1, 3]]")
    else:
        channelCombos = [list(c) for c in _CHANNEL_COMBOS]
    channelThresholds = np.atleast_2d(
        np.asarray(options["channelThresholds"], dtype=np.float64)
    )
    normIdx = np.asarray(
        options.get("normIdx", np.zeros(len(conditions), dtype=np.int64)),
        dtype=np.int64,
    ).ravel()
    log1p = np.asarray(
        options.get("log1p", np.ones(nChannels, dtype=bool)), dtype=bool
    ).ravel()
    edgeDistance = bool(options.get("edgeDistance", True))
    conditionsCombined = bool(options.get("conditionsCombined", True))
    DisType = np.asarray(
        options.get("selectDisType", np.ones(nChannels, dtype=np.int64)),
        dtype=np.int64,
    ).ravel()
    axisLabel: list[str] | None = None
    if "axisLabel" in options:
        prefix = {2: "cyto", 3: "NCratio", 4: "CNratio"}
        axisLabel = [
            prefix.get(int(DisType[i]), "") + label
            for i, label in enumerate(options["axisLabel"])
        ]
    showThreshold = np.asarray(
        options.get("showThreshold", np.ones(nChannels, dtype=bool)), dtype=bool
    ).ravel()
    minimal = bool(options.get("minimal", False))
    showTitle = bool(options.get("title", True))
    if "checkPos" in options:
        positive = [
            np.asarray(p, dtype=np.float64).ravel() for p in options["checkPos"]
        ]
    else:
        positive = [
            np.zeros(stats.nucLevel[i][0].shape[0], dtype=np.float64)
            for i in range(len(conditions))
        ]
    conditionIdxs = [int(c) for c in np.atleast_1d(options["conditionIdx"])]

    # case 1: color for 3rd gene, case 2: color for edge distance, case 3: density
    # of points (like FACS)
    if "colorDensity" in options and options["colorDensity"] is False:
        cases = [1, 2]
    else:
        cases = [1, 2, 3]
    if options["imageType"] == "MP":
        cases = [1, 2, 3]
    elif options["imageType"] == "Disordered":
        cases = [1, 3]

    if not minimal:
        lw, fs, pfs, s = 5, 36, 32, 20
    else:
        lw, fs, pfs, s = 5, 50, 20, 20

    def label(ch: int) -> str:
        return axisLabel[ch] if axisLabel is not None else labels[ch]

    x: list[NDArray[np.float64]] = []
    dist: NDArray[np.float64] | None = None
    density: NDArray[np.float64] | None = None
    channelIdx = channelCombos[-1]
    for casei in cases:
        for conditionIdx in conditionIdxs:
            ni = int(normIdx[conditionIdx])
            nucLevel = np.asarray(stats.nucLevel[conditionIdx][0], dtype=np.float64)
            cytLevel = (
                np.asarray(stats.cytLevel[conditionIdx][0], dtype=np.float64)
                if stats.cytLevel
                else None
            )

            if casei == 2:
                XY = np.asarray(stats.XY[conditionIdx][0], dtype=np.float64)[:, :2]
                # pdist2(XY, [0 0], 'squaredeuclidean')
                r = np.sqrt(XY[:, 0] ** 2 + XY[:, 1] ** 2)
                if edgeDistance:
                    d = options["radiusMicron"] - r * meta.xres
                    # cut off what is outside the true radius (shouldn't be much)
                    d[d < 0] = 0
                else:
                    d = r * meta.xres
                    d[d > options["radiusMicron"]] = options["radiusMicron"]
                dist = d

            for channelIdx in channelCombos:
                xmin = np.zeros(3, dtype=np.float64)
                xmax = np.zeros(3, dtype=np.float64)
                xthresh = np.zeros(3, dtype=np.float64)
                norm = np.zeros((3, 2), dtype=np.float64)  # columns: min, max
                ticklist: list[list[float]] = []
                x = []
                xP = []
                for ci in range(3):
                    ch = channelIdx[ci]
                    # we usually normalize to threshold, and if log1p, then
                    # log(1 + threshold) = 1, so threshold = exp(1) - 1
                    if log1p[ch]:
                        if "norm" in options:
                            norm[ci, 0] = options["norm"][ni][ch][0] / _E1
                            norm[ci, 1] = options["norm"][ni][ch][1] / _E1
                        else:
                            norm[ci, 1] = channelThresholds[ni, ch] / _E1
                        ticklist.append([0, 1, 2, 3, 4])
                    else:
                        if "norm" in options:
                            norm[ci, 0] = options["norm"][ni][ch][0]
                            norm[ci, 1] = options["norm"][ni][ch][1]
                        else:
                            norm[ci, 1] = channelThresholds[ni, ch]
                        ticklist.append([0, 5, 10, 20, 30, 40, 50])

                    # define each of the coordinates
                    match int(DisType[ch]):
                        case 1:
                            level = nucLevel[:, ch]
                        case 2:
                            assert cytLevel is not None
                            level = cytLevel[:, ch]
                        case 3:
                            assert cytLevel is not None
                            level = nucLevel[:, ch] / cytLevel[:, ch]
                        case _:
                            assert cytLevel is not None
                            level = cytLevel[:, ch] / nucLevel[:, ch]
                    x.append((level - norm[ci, 0]) / norm[ci, 1])
                    xP.append(
                        (level - norm[ci, 0]) * positive[conditionIdx] / norm[ci, 1]
                    )

                    # limits on the graph
                    if "channelMax" in options:
                        xmax[ci] = options["channelMax"][ch]
                    else:
                        xmax[ci] = (stats.lim[ch][1] - norm[ci, 0]) / norm[ci, 1]

                    # thresholds; different thresholds per condition should
                    # typically not be used
                    row = conditionIdx if channelThresholds.shape[0] > 1 else 0
                    xthresh[ci] = (channelThresholds[row, ch] - norm[ci, 0]) / norm[
                        ci, 1
                    ]

                    # log transform
                    if log1p[ch]:
                        x[ci] = _log1(x[ci])
                        xP[ci] = _log1(xP[ci])
                        xmin[ci] = _log1(xmin[ci])
                        xmax[ci] = _log1(xmax[ci])
                        xthresh[ci] = _log1(xthresh[ci])

                # for 3rd coordinate set cutoff (on colorbar)
                x[2][x[2] > xmax[2]] = xmax[2]
                # MATLAB's ``if ~log1p``: true when no channel is log1p
                if np.all(~log1p):
                    x[2][x[2] < 0] = 0

                if casei == 1:
                    c = x[2]
                    suffix = f"scatter_{labels[channelIdx[2]]}"
                    collabel = label(channelIdx[2])
                elif casei == 2:
                    assert dist is not None
                    c = dist
                    suffix = "scatter_dist"
                    collabel = "distance from edge" if edgeDistance else r"r ($\mu$m)"
                else:
                    f, xi, _ = ksdensity(np.column_stack([x[0], x[1]]))
                    npts = round(np.sqrt(xi.shape[0]))
                    Xi = xi[:, 0].reshape((npts, npts), order="F")
                    Yi = xi[:, 1].reshape((npts, npts), order="F")
                    F = f.reshape((npts, npts), order="F")
                    z = interp2(Xi, Yi, F, x[0], x[1])
                    n = z.size
                    # np.sort puts NaN last, as MATLAB's sort
                    zs = np.sort(z)
                    zmin = zs[max(int(np.ceil(n * _DENSITY_TOL)), 1) - 1]
                    zmax = zs[int(np.floor(n * (1 - _DENSITY_TOL))) - 1]
                    z[z < zmin] = zmin
                    z[z > zmax] = zmax
                    density = z
                    c = z
                    collabel = "cell density"
                    suffix = "scatter_density"

                fig, ax = plt.subplots(figsize=_FIGSIZE, layout="constrained")
                sc = ax.scatter(x[0], x[1], s=s, c=c, cmap="turbo")
                if "checkPos" in options:
                    ax.scatter(xP[0], xP[1], s=s, c="magenta")
                if not minimal:
                    cb = fig.colorbar(sc, ax=ax)
                    cb.set_label(collabel, fontsize=fs, fontweight="bold")
                    cb.ax.tick_params(labelsize=fs)
                    if casei == 3:  # the numbers for density have no meaning
                        cb.set_ticklabels([])
                ax.set_xlim(xmin[0], xmax[0])
                ax.set_ylim(xmin[1], xmax[1])
                ax.set_xlabel(label(channelIdx[0]))
                ax.set_ylabel(label(channelIdx[1]))
                if minimal:
                    ax.set_xticks([])
                    ax.set_yticks([])
                else:
                    ax.set_xticks(ticklist[0])
                    ax.set_yticks(ticklist[1])
                    ax.set_xlim(xmin[0], xmax[0])
                    ax.set_ylim(xmin[1], xmax[1])
                _style(ax, lw, fs)

                # +-, ++, -+, --
                pnidx = (x[1] > xthresh[1]) & (x[0] <= xthresh[0])
                ppidx = (x[1] > xthresh[1]) & (x[0] > xthresh[0])
                npidx = (x[1] <= xthresh[1]) & (x[0] > xthresh[0])
                nnidx = (x[1] <= xthresh[1]) & (x[0] <= xthresh[0])
                pn = 100 * np.sum(pnidx) / x[1].size
                pp = 100 * np.sum(ppidx) / x[1].size
                np_ = 100 * np.sum(npidx) / x[1].size
                nn = 100 * np.sum(nnidx) / x[1].size
                print(f"y+x-: {pn:.3g}%")
                print(f"y+x+: {pp:.3g}%")
                print(f"y-x+: {np_:.3g}%")
                print(f"y-x-: {nn:.3g}%")

                if showThreshold[channelIdx[0]]:
                    ax.plot(
                        xthresh[0] * np.ones(2),
                        [xmin[1], xmax[1]],
                        "--k",
                        linewidth=lw,
                    )
                if showThreshold[channelIdx[1]]:
                    ax.plot(
                        [xmin[0], xmax[0]],
                        xthresh[1] * np.ones(2),
                        "--k",
                        linewidth=lw,
                    )
                if not minimal and showTitle:
                    ax.set_title(
                        conditions[conditionIdx], fontsize=fs, fontweight="bold"
                    )

                if not minimal:
                    textOptions: dict[str, Any] = {
                        "fontsize": pfs,
                        "color": "k",
                        "fontweight": "bold",
                        "backgroundcolor": "w",
                        "ha": "center",
                        "va": "top",
                    }
                    left = xmin[0] + (xthresh[0] - xmin[0]) / 2
                    right = xthresh[0] + (xmax[0] - xthresh[0]) / 2
                    bottom = xmin[1] + (xthresh[1] - xmin[1]) / 2
                    top = xthresh[1] + (xmax[1] - xthresh[1]) / 2
                    if showThreshold[channelIdx[0]] and showThreshold[channelIdx[1]]:
                        ax.text(left, bottom, f"{nn:.0f}%", **textOptions)
                        ax.text(left, top, f"{pn:.0f}%", **textOptions)
                        ax.text(right, bottom, f"{np_:.0f}%", **textOptions)
                        ax.text(right, top, f"{pp:.0f}%", **textOptions)
                    elif showThreshold[channelIdx[0]]:
                        ax.text(left, xthresh[1], f"{nn + pn:.0f}%", **textOptions)
                        # MATLAB: (xmax(1) - xthresh)/2 with the vector xthresh
                        ax.text(right, xthresh[1], f"{np_ + pp:.0f}%", **textOptions)
                    elif showThreshold[channelIdx[1]]:
                        ax.text(
                            xthresh[0],
                            xthresh[1] / 2,
                            f"{nn + np_:.0f}%",
                            **textOptions,
                        )
                        ax.text(xthresh[0], top, f"{pn + pp:.0f}%", **textOptions)
                fig.savefig(
                    dataDir / f"{labels[channelIdx[0]]}_{labels[channelIdx[1]]}_"
                    f"{conditions[conditionIdx]}_{suffix}.png"
                )
                plt.close(fig)

    # return results table to write to CSV
    results: dict[str, Any] = {}
    names = [labels[ch] for ch in channelIdx[:3]]
    if options["imageType"] == "MP":
        results["dataTable"] = pd.DataFrame(
            dict(zip([*names, "distance", "density"], [*x, dist, density], strict=True))
        )
    elif options["imageType"] == "Disordered":
        results["dataTable"] = pd.DataFrame(
            dict(zip([*names, "density"], [*x, density], strict=True))
        )

    if conditionsCombined:
        _plotConditionsCombined(
            stats,
            meta,
            dataDir,
            options,
            channelCombos,
            channelThresholds,
            normIdx,
            log1p,
            showThreshold,
            axisLabel,
            cases,
            (lw, fs, s),
        )
    return results


def _plotConditionsCombined(
    stats: cellStats,
    meta: Metadata,
    dataDir: Path,
    options: dict[str, Any],
    channelCombos: list[list[int]],
    channelThresholds: NDArray[np.float64],
    normIdx: NDArray[np.int64],
    log1p: NDArray[np.bool_],
    showThreshold: NDArray[np.bool_],
    axisLabel: list[str] | None,
    cases: Sequence[int],
    style: tuple[float, float, float],
) -> None:
    """Draw and save the plots with the conditions combined."""
    import matplotlib.pyplot as plt

    lw, fs, s = style
    labels = list(meta.channelLabel or [])
    conditions = meta.conditionsLinear
    conditionIdxs = [int(c) for c in np.atleast_1d(options["conditionIdx"])]
    nc = len(conditionIdxs)
    # MATLAB's ``if log1p`` on the vector: every channel log1p
    allLog = bool(np.all(log1p))
    condStr = num2str(conditionIdxs)

    def limits(
        conditionIdx: int, channelIdx: list[int]
    ) -> tuple[NDArray[np.float64], float, float, float, float]:
        """Norm, axis maxima and thresholds of an x, y pair."""
        ni = int(normIdx[conditionIdx])
        norm = channelThresholds[ni, :] / _E1
        if "channelMax" in options:
            xmax = float(options["channelMax"][channelIdx[0]])
            ymax = float(options["channelMax"][channelIdx[1]])
        else:
            xmax = stats.lim[channelIdx[0]][1] / norm[channelIdx[0]]
            ymax = stats.lim[channelIdx[1]][1] / norm[channelIdx[1]]
        row = conditionIdx if channelThresholds.shape[0] > 1 else 0
        xthresh = channelThresholds[row, channelIdx[0]] / norm[channelIdx[0]]
        ythresh = channelThresholds[row, channelIdx[1]] / norm[channelIdx[1]]
        return norm, xmax, ymax, xthresh, ythresh

    def finish(ax: Any) -> None:
        _style(ax, lw, fs)

    # ---- combine conditions in one plot and color for condition
    colors = lines(7)[[0, 1, 2, 4, 3, 5, 6]]
    for combo in channelCombos:
        fig, ax = plt.subplots(figsize=_FIGSIZE_COMBINED, layout="constrained")
        channelIdx = combo[:2]
        xlims = ylims = np.zeros(2, dtype=np.float64)
        xmax = ymax = xthresh = ythresh = 0.0
        for i in range(nc):
            conditionIdx = conditionIdxs[nc - 1 - i]
            norm, xmax, ymax, xthresh, ythresh = limits(conditionIdx, channelIdx)
            nucLevel = np.asarray(stats.nucLevel[conditionIdx][0], dtype=np.float64)
            x = nucLevel[:, channelIdx[0]] / norm[channelIdx[0]]
            y = nucLevel[:, channelIdx[1]] / norm[channelIdx[1]]
            xlims = (
                np.asarray(stats.lim[channelIdx[0]], dtype=np.float64)
                / norm[channelIdx[0]]
            )
            ylims = (
                np.asarray(stats.lim[channelIdx[1]], dtype=np.float64)
                / norm[channelIdx[1]]
            )
            xlims[1] = xmax
            ylims[1] = ymax
            if allLog:
                x, y = _log1(x), _log1(y)
                xmax, ymax = float(_log1(xmax)), float(_log1(ymax))
                xthresh, ythresh = float(_log1(xthresh)), float(_log1(ythresh))
                xlims, ylims = _log1(xlims), _log1(ylims)
            # MATLAB indexes 7 colors; more conditions cycle
            ax.scatter(x, y, s=s, color=colors[i % colors.shape[0]])
        ax.set_xlim(*xlims)
        ax.set_ylim(*ylims)
        name = axisLabel if axisLabel is not None else labels
        ax.set_xlabel(name[channelIdx[0]])
        ax.set_ylabel(name[channelIdx[1]])
        finish(ax)
        if showThreshold[channelIdx[0]]:
            ax.plot(xthresh * np.ones(2), [0, ymax], "--k", linewidth=lw)
        if showThreshold[channelIdx[1]]:
            ax.plot([0, xmax], ythresh * np.ones(2), "--k", linewidth=lw)
        legendstr = options.get(
            "legendstr", [conditions[c] for c in conditionIdxs[::-1]]
        )
        ax.legend(
            ax.collections, legendstr, fontsize=_LEGEND_FONT_SIZE, loc="upper left"
        )
        fig.savefig(
            dataDir / f"{labels[channelIdx[0]]}_{labels[channelIdx[1]]}_{condStr}"
            "_scatter_conditions.png"
        )
        plt.close(fig)

    # ---- combine conditions in one plot and color for remaining marker or
    # condition with shuffled points
    colors = lines(nc)
    rng = np.random.default_rng()
    # MATLAB also loops case 3, with the colors left from case 2
    for casei in [c for c in cases if c in (1, 2)]:
        suffix = "scatter3_conditions" if casei == 1 else "scatter_conditions_shuffle"
        for combo in channelCombos:
            fig, ax = plt.subplots(figsize=_FIGSIZE_COMBINED, layout="constrained")
            channelIdx = combo[:2]
            xall, yall, call = [], [], []
            xlims = ylims = np.zeros(2, dtype=np.float64)
            xmax = ymax = xthresh = ythresh = 0.0
            cidx3 = 0
            for i, conditionIdx in enumerate(conditionIdxs):
                norm, xmax, ymax, xthresh, ythresh = limits(conditionIdx, channelIdx)
                nucLevel = np.asarray(stats.nucLevel[conditionIdx][0], dtype=np.float64)
                x = nucLevel[:, channelIdx[0]] / norm[channelIdx[0]]
                y = nucLevel[:, channelIdx[1]] / norm[channelIdx[1]]
                if len(combo) == 3:
                    cidx3 = combo[2]
                else:
                    # in case one of the indices is DAPI so that there are multiple
                    # channels remaining, which is usually not the case
                    cidx3 = next(c for c in (1, 2, 3) if c not in channelIdx)
                z = nucLevel[:, cidx3] / norm[cidx3]
                z[z < 0] = 0
                z[z > _ZCUT] = _ZCUT
                if casei == 1:
                    c = z[:, None]
                else:
                    c = np.tile(colors[i], (x.size, 1))
                    print(f"{conditions[conditionIdx]}{colors[i]}")
                xall.append(x)
                yall.append(y)
                call.append(c)
                xlims = (
                    np.asarray(stats.lim[channelIdx[0]], dtype=np.float64)
                    / norm[channelIdx[0]]
                )
                ylims = (
                    np.asarray(stats.lim[channelIdx[1]], dtype=np.float64)
                    / norm[channelIdx[1]]
                )
                xlims[1] = xmax
                ylims[1] = ymax
            shuffleidx = rng.permutation(sum(v.size for v in xall))
            xs = np.concatenate(xall)[shuffleidx]
            ys = np.concatenate(yall)[shuffleidx]
            cs = np.concatenate(call)[shuffleidx]
            if allLog:
                xs, ys = _log1(xs), _log1(ys)
                xmax, ymax = float(_log1(xmax)), float(_log1(ymax))
                xthresh, ythresh = float(_log1(xthresh)), float(_log1(ythresh))
                xlims, ylims = _log1(xlims), _log1(ylims)
            if casei == 1:
                sc = ax.scatter(xs, ys, s=s, c=cs[:, 0], cmap="turbo")
                cb = fig.colorbar(sc, ax=ax)
                cb.set_label(labels[cidx3], fontsize=fs, fontweight="bold")
                cb.ax.tick_params(labelsize=fs)
            else:
                ax.scatter(xs, ys, s=s, color=cs)
            ax.set_xlim(*xlims)
            ax.set_ylim(*ylims)
            ax.set_xlabel(labels[channelIdx[0]])
            ax.set_ylabel(labels[channelIdx[1]])
            finish(ax)
            ax.plot(xthresh * np.ones(2), [0, ymax], "--k", linewidth=lw)
            ax.plot([0, xmax], ythresh * np.ones(2), "--k", linewidth=lw)
            fig.savefig(
                dataDir
                / f"{labels[channelIdx[0]]}_{labels[channelIdx[1]]}_{condStr}_{suffix}.png"
            )
            plt.close(fig)
