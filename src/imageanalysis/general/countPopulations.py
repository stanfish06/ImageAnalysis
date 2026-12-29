from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from imageanalysis.general.colormaps import lines
from imageanalysis.general.shared import matlabSum, median, num2str

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.Position import Position

# marker channels of the combinations, 0-based: MATLAB hard-codes channels 2:4
_COMBO_CHANNELS = (1, 2, 3)
# figure style
_FONT_SIZE = 24
_LINE_WIDTH = 2


def _mean(x: NDArray[np.float64]) -> float:
    """MATLAB's ``mean`` of a vector: NaN when empty, summed in MATLAB's order."""
    return matlabSum(x) / x.size if x.size else float("nan")


def _std(x: NDArray[np.float64], w: int) -> float:
    """
    MATLAB's ``std(x, w)`` of a vector: ``w = 0`` divides by N - 1, ``w = 1`` by N.

    0 for one value, NaN for none, as in MATLAB.
    """
    n = x.size
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    mu = matlabSum(x) / n
    return float(np.sqrt(matlabSum(np.abs(x - mu) ** 2) / (n - 1 + w)))


def _fraction(mask: NDArray[np.bool_]) -> float:
    """``sum(mask)/numel(mask)``: NaN for a position without cells."""
    return float(np.sum(mask)) / mask.size if mask.size else float("nan")


def _columnMean(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    ``mean(X, 1)`` of a positions x ...

    array.
    """
    flat = X.reshape(X.shape[0], -1)
    out = np.array([_mean(flat[:, j]) for j in range(flat.shape[1])], dtype=np.float64)
    return out.reshape(X.shape[1:])


def _columnStd(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """``std(X, 1)`` of a positions x ... array: normalized by N, as MATLAB's w = 1."""
    flat = X.reshape(X.shape[0], -1)
    out = np.array(
        [_std(flat[:, j], w=1) for j in range(flat.shape[1])], dtype=np.float64
    )
    return out.reshape(X.shape[1:])


def countPopulations(
    positions: Sequence[Position],
    meta: Metadata,
    stats: cellStats,
    dataDir: Path,
    combo: Sequence[int],
    conditionsidx: Sequence[int],
) -> dict[str, NDArray[np.float64]]:
    """
    Count marker-positive cells per position and per condition, and plot them.

    A cell is positive in a channel when its background-subtracted nuclear level is
    above ``stats.thresholds``. Reads the first time point of each position. The
    combinations are of channels 1, 2 and 3 (0-based), as MATLAB hard-codes them.
    The per-condition standard deviations of the fractions are normalized by N
    (MATLAB's ``std(X, 1)``), that of ``Ncells`` by N - 1.

    Saves five bar charts to ``dataDir``: ``positiveFractions_bar``,
    ``positive_bar``, ``positiveFractionsCombo_<combo>_bar``,
    ``positiveCombo_<combo>_bar`` and ``cellnumbers_bar``, each followed by
    ``num2str(conditionsidx)`` and ``.png``. The file names carry the 0-based
    indices.

    Differences from MATLAB:

    - the positions of a condition start at ``meta.conditionStartPos`` and number
      ``meta.posPerCondition[condi]``; MATLAB takes the first count for every
      condition
    - ``positive_bar`` divides each condition's counts by its own number of
      positions; MATLAB divides channel j by the count of condition j, or errors
      unless 1 or 3 conditions are plotted
    - the standard deviations over positions are 0 for a condition with one
      position; MATLAB's ``std(X, 1)`` then runs along the channels (one value for
      all channels) or errors for the combinations
    - the x10^3 label of ``cellnumbers_bar`` sits at the top left of the axes;
      MATLAB writes it at data coordinates (0.1, 8.25)

    Parameters
    ----------
    positions : sequence of Position
        positions ordered by condition, with ``cellData[0].nucLevel`` and
        ``background``
    meta : Metadata
        ``nPositions``, ``nChannels``, ``posPerCondition``, ``conditions``,
        ``channelLabel``
    stats : cellStats
        ``thresholds`` per channel
    dataDir : pathlib.Path
        folder for the figures
    combo : sequence of int
        permutation of channels 1, 2, 3 (0-based); the combination plots break
        down the cells positive in ``combo[0]`` by ``combo[1]`` and ``combo[2]``
    conditionsidx : sequence of int
        conditions to plot, 0-based

    Returns
    -------
    dict
        ``Ncells`` (nPositions), ``NcellsTotal`` and ``NcellsStd`` (nWells),
        ``positivemean``, ``positivemedian``, ``positivemax``,
        ``positivefraction`` (nPositions x nChannels), ``positivefractionavg``,
        ``positivefractionstd`` (nWells x nChannels), ``positivefraction_combo``
        (nPositions x 2 x 2 x 2, index 0 positive, 1 negative, in channel order
        1, 2, 3), ``positivefractionavg_combo``, ``positivefractionstd_combo``
        (nWells x 2 x 2 x 2), ``intensitymean_combo`` (nPositions x nChannels x
        2 x 2 x 2, mean level of the cells in each combination)
    """
    nPositions = meta.nPositions or 0
    nChannels = meta.nChannels or 0
    nWells = meta.nWells
    # a scalar posPerCondition holds for every condition
    posPerCondition = np.broadcast_to(
        np.atleast_1d(np.asarray(meta.posPerCondition, dtype=np.int64)), (nWells,)
    )
    startPos = meta.conditionStartPos
    thresholds = np.asarray(stats.thresholds, dtype=np.float64).ravel()

    Ncells = np.zeros(nPositions, dtype=np.float64)
    NcellsTotal = np.zeros(nWells, dtype=np.float64)
    NcellsStd = np.zeros(nWells, dtype=np.float64)

    positivefraction = np.zeros((nPositions, nChannels), dtype=np.float64)
    positivefractionavg = np.zeros((nWells, nChannels), dtype=np.float64)
    positivefractionstd = np.zeros((nWells, nChannels), dtype=np.float64)

    positivemean = np.zeros((nPositions, nChannels), dtype=np.float64)
    positivemedian = np.zeros((nPositions, nChannels), dtype=np.float64)
    positivemax = np.zeros((nPositions, nChannels), dtype=np.float64)

    positivefraction_combo = np.zeros((nPositions, 2, 2, 2), dtype=np.float64)
    positivefractionavg_combo = np.zeros((nWells, 2, 2, 2), dtype=np.float64)
    positivefractionstd_combo = np.zeros((nWells, 2, 2, 2), dtype=np.float64)

    # MATLAB preallocates nWells rows and grows to nPositions
    intensitymean_combo = np.zeros((nPositions, nChannels, 2, 2, 2), dtype=np.float64)

    condPos = [
        range(int(startPos[condi]), int(startPos[condi] + posPerCondition[condi]))
        for condi in range(nWells)
    ]
    for condi in range(nWells):
        for pi in condPos[condi]:
            cell = positions[pi].cellData[0]
            nucLevel = np.asarray(cell.nucLevel, dtype=np.float64).reshape(
                -1, nChannels
            )
            Ncells[pi] = nucLevel.shape[0]
            background = np.asarray(cell.background, dtype=np.float64).ravel()
            nucLevel = nucLevel - background
            positive = nucLevel > thresholds[:nChannels]
            for ci in range(nChannels):
                values = nucLevel[positive[:, ci], ci]
                positivemean[pi, ci] = _mean(values)
                positivemedian[pi, ci] = median(values)
                # max of no cells is 0
                positivemax[pi, ci] = values.max() if values.size else 0.0
                positivefraction[pi, ci] = _fraction(positive[:, ci])

            a, b, c = (positive[:, ch] for ch in _COMBO_CHANNELS)
            for ia, sa in enumerate((a, ~a)):
                for ib, sb in enumerate((b, ~b)):
                    for ic, sc in enumerate((c, ~c)):
                        idx = sa & sb & sc
                        positivefraction_combo[pi, ia, ib, ic] = _fraction(idx)
                        for ci in range(nChannels):
                            intensitymean_combo[pi, ci, ia, ib, ic] = _mean(
                                nucLevel[idx, ci]
                            )

    for condi in range(nWells):
        rows = np.array(condPos[condi], dtype=np.int64)
        NcellsTotal[condi] = np.sum(Ncells[rows])
        NcellsStd[condi] = _std(Ncells[rows], w=0)

        positivefractionavg[condi] = _columnMean(positivefraction[rows])
        positivefractionstd[condi] = _columnStd(positivefraction[rows])

        positivefractionavg_combo[condi] = _columnMean(positivefraction_combo[rows])
        positivefractionstd_combo[condi] = _columnStd(positivefraction_combo[rows])

    counts = {
        "Ncells": Ncells,
        "NcellsTotal": NcellsTotal,
        "NcellsStd": NcellsStd,
        "positivemean": positivemean,
        "positivemedian": positivemedian,
        "positivemax": positivemax,
        "positivefraction": positivefraction,
        "positivefractionavg": positivefractionavg,
        "positivefractionstd": positivefractionstd,
        "positivefraction_combo": positivefraction_combo,
        "positivefractionavg_combo": positivefractionavg_combo,
        "positivefractionstd_combo": positivefractionstd_combo,
        "intensitymean_combo": intensitymean_combo,
    }
    _plotCounts(
        counts, meta, dataDir, list(combo), list(conditionsidx), posPerCondition
    )
    return counts


def _plotCounts(
    counts: dict[str, NDArray[np.float64]],
    meta: Metadata,
    dataDir: Path,
    combo: list[int],
    conditionsidx: list[int],
    posPerCondition: NDArray[np.int64],
) -> None:
    """Draw and save the five bar charts of countPopulations."""
    import matplotlib.pyplot as plt

    if len(combo) != 3:
        # MATLAB: error('implement this') for 2 channels
        raise NotImplementedError("combo must list 3 channels")
    labels = list(meta.channelLabel or [])
    conditions = meta.conditionsLinear
    ci = np.asarray(conditionsidx, dtype=np.int64)
    perCondition = posPerCondition[ci].astype(np.float64)
    NcellsTotal = counts["NcellsTotal"][ci]
    markers = np.array(_COMBO_CHANNELS, dtype=np.int64)

    # rows of the combination plots: combo[1] and combo[2] are ++, +-, -+, --,
    # combo[0] positive; 0 = positive, 1 = negative per channel 1, 2, 3
    combosub = np.zeros((4, 3), dtype=np.int64)
    combosub[:, combo[1] - 1] = [0, 0, 1, 1]
    combosub[:, combo[2] - 1] = [0, 1, 0, 1]
    comboStr = num2str(combo)

    for casei in range(1, 6):
        legendstr: list[str] | None
        titlestr: str | None = None
        match casei:
            case 1:  # FRACTIONS OF EACH MARKER
                fnameprefix = "positiveFractions_bar"
                legendstr = [labels[c] for c in markers]
                vals = counts["positivefractionavg"][np.ix_(ci, markers)].T * 100
                errs = counts["positivefractionstd"][np.ix_(ci, markers)].T * 100
                ylabelstr = "+% of all cells"
            case 2:  # NUMBERS OF EACH MARKER
                fnameprefix = "positive_bar"
                legendstr = [labels[c] for c in markers]
                # per condition: total cells x fraction / positions
                scale = (NcellsTotal / perCondition)[:, None]
                vals = (counts["positivefractionavg"][np.ix_(ci, markers)] * scale).T
                errs = (counts["positivefractionstd"][np.ix_(ci, markers)] * scale).T
                ylabelstr = "+cells / colony"
            case 3 | 4:  # COMBO = SUBSET FRACTION or NUMBERS
                rows = []
                errRows = []
                for i in range(4):
                    s = combosub[i]
                    dvals = counts["positivefractionavg_combo"][ci, s[0], s[1], s[2]]
                    derrs = counts["positivefractionstd_combo"][ci, s[0], s[1], s[2]]
                    if casei == 4:
                        dvals = NcellsTotal * dvals / perCondition
                        derrs = NcellsTotal * derrs / perCondition
                    else:
                        dvals = dvals * 100
                        derrs = derrs * 100
                    rows.append(dvals)
                    errRows.append(derrs)
                vals = np.array(rows, dtype=np.float64)
                errs = np.array(errRows, dtype=np.float64)
                a, b = labels[combo[1]], labels[combo[2]]
                legendstr = [f"{a}+{b}+", f"{a}+{b}-", f"{a}-{b}+", f"{a}-{b}-"]
                titlestr = f"breakdown of {labels[combo[0]]}+"
                if casei == 3:
                    fnameprefix = f"positiveFractionsCombo_{comboStr}_bar"
                    ylabelstr = "% of all cells"
                else:
                    fnameprefix = f"positiveCombo_{comboStr}_bar"
                    ylabelstr = "cells / colony"
            case _:  # CELL NUMBERS
                fnameprefix = "cellnumbers_bar"
                vals = (NcellsTotal / perCondition)[None, :] / 1000
                errs = counts["NcellsStd"][ci][None, :] / 1000
                ylabelstr = "cells / colony"
                legendstr = None

        fig, ax = plt.subplots()
        bars = _errorbarGroups(ax, vals, errs, [conditions[c] for c in ci])
        ax.set_ylim(0, np.nanmax(vals) + np.nanmax(errs))
        if legendstr is not None:
            # MATLAB's legend labels the bars, drawn before the error bars
            ax.legend(bars, legendstr, loc="best", fontsize=_FONT_SIZE - 10)
        if titlestr:
            ax.set_title(titlestr, fontsize=_FONT_SIZE, fontweight="bold")
        if casei == 5:
            ax.text(0, 1.01, r"x10$^3$", transform=ax.transAxes, fontsize=_FONT_SIZE)
        ax.set_ylabel(ylabelstr, fontsize=_FONT_SIZE, fontweight="bold")
        ax.tick_params(labelsize=_FONT_SIZE, width=_LINE_WIDTH)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        for spine in ax.spines.values():
            spine.set_linewidth(_LINE_WIDTH)
        ax.set_box_aspect(0.5)  # pbaspect([2 1 1])
        fig.savefig(
            dataDir / f"{fnameprefix}{num2str(conditionsidx)}.png", bbox_inches="tight"
        )
        plt.close(fig)


def _errorbarGroups(
    ax: Any,
    vals: NDArray[np.float64],
    errs: NDArray[np.float64],
    barNames: list[str],
) -> list[Any]:
    """
    Draw grouped bars with black error bars: one group per column, one bar per row.

    Returns the bar containers, one per row.
    """
    barWidth = 0.75
    errorbarWidth = 0.5
    nBars, nGroups = vals.shape
    width = barWidth / nBars
    colors = lines(nBars)
    centers = np.arange(1, nGroups + 1, dtype=np.float64)
    bars = []
    for i in range(nBars):
        x = centers + (i - (nBars - 1) / 2) * width
        bars.append(ax.bar(x, vals[i], width=width, color=colors[i]))
        ax.errorbar(
            x,
            vals[i],
            yerr=np.abs(errs[i]),
            fmt="none",
            ecolor="k",
            elinewidth=_LINE_WIDTH,
            capsize=errorbarWidth * width * 30,
        )
    ax.set_xticks(centers, barNames)
    return bars
