from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..general.distinguishable_colors import distinguishable_colors
from ..general.shared import nanmean

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes

    from ..general.Metadata import Metadata
    from ..general.Position import Position

_MODES = {"N:C", "C:N", "N", "C"}


def makeSignalingGraphs(
    positions: Sequence[Position],
    meta: Metadata,
    options: Mapping[str, Any],
    ax: Axes | None = None,
) -> tuple[NDArray[np.float64], dict[int, NDArray[np.float64]], NDArray[np.float64]]:
    """
    Plot the mean signaling time trace of each position and condition.

    One well: a line per position (hsv colors) and the mean over positions in
    black. Several wells: the mean of each, in MATLAB's ``lines`` order (or
    ``distinguishable_colors``). Calls ``makeAvgTimeTraces`` on each position.

    Parameters
    ----------
    positions : sequence of Position
    meta : Metadata
        posPerCondition (the first entry is used), nTime, timeInterval as
        '<dt> <unit>', loop4well
    options : mapping
        - wellnrs: 0-based wells
        - channel: data channel to show (0-based, as in dataChannels)
        - dataChannels: channels quantified in cellData
        - mode: 'N:C' (default), 'C:N', 'N' or 'C'
        - minNCells: time points of a position with fewer cells are NaN
        - treatmentTime: 0-based frame of the treatment (time 0)
        - signalingRange: y limits, or empty
        - yLabel: y axis label
        - SNRcutoff: SNR cutoff of the channel for makeAvgTimeTraces (default 1)
        - excludeTimes: 0-based frames set to NaN
        - use_distinguishable_colors: color the wells with distinguishable_colors

    Returns
    -------
    t : numpy.ndarray
        time of each frame relative to the treatment
    F : dict of int to numpy.ndarray
        trace of each 0-based position of the wells
    FMean : numpy.ndarray
        len(wellnrs) x nTime mean traces

    Notes
    -----
    MATLAB sets ``SNRcutoff(options.channel)``, the 0-based channel used as a
    1-based index into the per-data-channel cutoffs, so the cutoff lands on the
    channel before; the port sets it on the channel shown. MATLAB's ``xlim``
    errors with a single time point; the port then leaves the x limits.
    """
    import matplotlib.pyplot as plt

    from ..general.colormaps import orderedcolors

    mode = options.get("mode", "N:C")
    if mode not in _MODES:
        raise ValueError("unknown mode")
    channelIdx = int(
        np.flatnonzero(np.asarray(options["dataChannels"]) == options["channel"])[0]
    )
    SNRcutoff = np.ones(meta.nChannels or 0, dtype=np.float64)
    if "SNRcutoff" in options:
        SNRcutoff[channelIdx] = options["SNRcutoff"]
    excludeTimes = np.asarray(options.get("excludeTimes", []), dtype=np.int64)

    wellnrs = [int(w) for w in np.atleast_1d(options["wellnrs"])]

    # experiment parameters
    posPerCondition = int(np.atleast_1d(np.asarray(meta.posPerCondition))[0])

    # time
    tmax = meta.nTime or 0
    dtText, unit = str(meta.timeInterval).split(" ")[:2]
    t = (np.arange(tmax, dtype=np.float64) - options["treatmentTime"]) * float(dtText)

    # display parameters
    colors = plt.get_cmap("hsv")(np.arange(posPerCondition) / max(posPerCondition, 1))
    if options.get("use_distinguishable_colors", False):
        colorMultiConditions = distinguishable_colors(len(wellnrs))
    else:
        gem = orderedcolors("gem")
        colorMultiConditions = gem[np.arange(len(wellnrs)) % gem.shape[0]]

    if ax is None:
        _, ax = plt.subplots()

    F: dict[int, NDArray[np.float64]] = {}
    FMean = np.zeros((len(wellnrs), tmax), dtype=np.float64)
    for wi, wellnr in enumerate(wellnrs):
        # calculate means over positions
        if meta.loop4well:
            half = posPerCondition // 2
            flipwell = 7 - wellnr
            conditionPositions = [
                *range(half * wellnr, half * (wellnr + 1)),
                *range(half * flipwell, half * (flipwell + 1)),
            ]
        else:
            conditionPositions = list(
                range(posPerCondition * wellnr, posPerCondition * (wellnr + 1))
            )

        for pi in conditionPositions:
            position = positions[pi]
            position.makeAvgTimeTraces(SNRcutoff=SNRcutoff.tolist())
            traces = position.timeTraces
            match mode:
                case "N:C":
                    f = traces["ratioAvg"][:, channelIdx]
                case "C:N":
                    f = 1 / traces["ratioAvg"][:, channelIdx]
                case "N":
                    f = traces["nucLevelAvg"][:, channelIdx]
                case _:
                    f = traces["cytLevelAvg"][:, channelIdx]
            f = np.array(f, dtype=np.float64)
            f[excludeTimes] = np.nan
            f = f[:tmax]
            ncells = np.asarray(position.ncells, dtype=np.float64).ravel()
            f[ncells[:tmax] < options["minNCells"]] = np.nan
            F[pi] = f

        if len(wellnrs) == 1:
            for i, pi in enumerate(conditionPositions):
                ax.plot(t, F[pi], color=colors[i])
            color: Any = "k"
        else:
            color = colorMultiConditions[wi]
        stacked = np.stack([F[pi] for pi in conditionPositions])
        FMean[wi] = [nanmean(stacked[:, ti]) for ti in range(tmax)]
        ax.plot(t, FMean[wi], linewidth=2, color=color)

    fs = 24
    ax.set_xlabel(f"time ({unit})", fontsize=fs, fontweight="bold")
    ax.set_ylabel(options.get("yLabel", ""), fontsize=fs, fontweight="bold")
    if tmax > 1:
        ax.set_xlim(t[0], t[-1])
    yrange = options.get("signalingRange")
    if yrange is not None and len(yrange) > 0:
        ax.set_ylim(*yrange)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.tick_params(labelsize=fs, width=2)
    return t, F, FMean
