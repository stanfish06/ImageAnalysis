"""Python port of imageanalysis/micropattern/plotRadialPositive2D.m."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from imageanalysis.cellpose.cleanSubplot import cleanSubplot
from imageanalysis.general.colormaps import lines
from imageanalysis.general.shared import nanmean, nanstd
from imageanalysis.micropattern.radialPositive2D import radialPositive2D

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.micropattern.Colony import Colony

# layout in pixels: graph height, margin, line width, extra offset of the z graph
_GRAPHH = 260
_PMARG = 130
_LW = 7
_D = 20
# MATLAB's screen pixels per inch for points
_DPI = 72
# outline color of the colonies
_GRAY = (0.5, 0.5, 0.5)


def _columnStats(
    profiles: list[NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Nanmean and nanstd over colonies (rows) per column, as MATLAB's nanmean(X, 1)."""
    X = np.vstack(profiles)
    mean = np.array([nanmean(X[:, j]) for j in range(X.shape[1])])
    std = np.array([nanstd(X[:, j]) for j in range(X.shape[1])])
    return mean, std


def plotRadialPositive2D(
    positions: Sequence[Colony],
    meta: Metadata,
    channelThresholds: Sequence[float] | NDArray[np.float64],
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Plot the positive fractions of three channels over r and z, with their marginals.

    ``radialPositive2D`` of the pooled positions is shown as a color image (each
    channel's positive fraction in one color on white where cells are negative),
    with the density outline of each colony (thin) and of all of them (thick). Below
    it the profiles along r and beside it those along z: mean and standard deviation
    over the colonies (each colony on the grid of the pooled one), up to the extent
    of the pooled outline.

    Parameters
    ----------
    positions : sequence of Colony
        colonies of one condition, as for radialPositive2D
    meta : Metadata
        xres, zres, nChannels and channelLabel
    channelThresholds : sequence of float
        per channel threshold, background subtracted
    options : mapping, optional
        radialPositive2D options and
        - channels: three 0-based channels (DAPI is 0) shown as R, G, B, NaN for none;
          default [1, 2, 3]
        - color: 'RGB' (default), 'CMY' or 'MG'
        - FontSize: default 46
        - flip: put the r profile above the image, default False

    Returns
    -------
    dict
        the radialPositive2D result of the pooled positions and dataTable, a
        DataFrame of the plotted data: per colony and pooled the outline (0-based
        rows, then columns minus Rmax without half; MATLAB's 'Col 1 bdry (x)'
        names count colonies from 1), r with mean and std per channel, z likewise.

        Deviations (docs/issues.md): the profiles of a single colony are its own
        (MATLAB averages along r); dataTable columns are NaN past their length
        (MATLAB truncates some columns to the length of the next one and leaves
        zeros in others).
    """
    options = dict(options or {})
    color = str(options.get("color", "RGB"))
    channelArg = options.get("channels")
    # index into positive_norm_scaled: channel 1 is the first
    channels = (
        [0.0, 1.0, 2.0]
        if channelArg is None
        else list(np.asarray(channelArg, dtype=np.float64) - 1)
    )
    fs = float(options.get("FontSize", 46))
    flip = bool(options.get("flip", False))
    half = bool(options.get("half", False))
    xres = float(meta.xres or 0)

    radpos2Dcomb = radialPositive2D(positions, meta, channelThresholds, options)

    # now visualize
    bg = radpos2Dcomb["negative_norm_scaled"]
    planes = [
        bg * 0 if np.isnan(c) else radpos2Dcomb["positive_norm_scaled"][int(c)]
        for c in channels
    ]
    Rp, Gp, Bp = planes
    total = radpos2Dcomb["anypositive_norm_scaled"] + bg
    match color:
        case "RGB":
            RGB = np.stack([Rp, Gp, Bp], axis=2)
        case "CMY":
            RGB = np.stack([Gp + Bp, Rp + Bp, Rp + Gp], axis=2)
        case "MG":
            RGB = np.stack([Rp, Gp, Rp], axis=2)
        case _:
            raise ValueError("invalid color mode")
    top = float(total.max())
    RGBwmask = (top - total[:, :, np.newaxis] + RGB) / top

    h, w = RGB.shape[:2]
    figwidth = w + 2 * _PMARG + _D + _GRAPHH
    figheight = _GRAPHH + 2 * _PMARG + h
    # MATLAB sizes the figure in pixels and fonts in points, 72 per inch
    fig = plt.figure(figsize=(figwidth / _DPI, figheight / _DPI), dpi=_DPI)

    def axes(left: float, bottom: float, width: float, height: float) -> Any:
        # MATLAB's pixel Position [left bottom width height]
        return fig.add_axes(
            (left / figwidth, bottom / figheight, width / figwidth, height / figheight)
        )

    if flip:
        ax0 = axes(_PMARG, _PMARG, w, h)
        ax1 = axes(_PMARG, h + 3 * _PMARG / 2, w, _GRAPHH)
        ax2 = axes(w + 3 * _PMARG / 2 + _D, _PMARG, _GRAPHH, h)
    else:
        ax0 = axes(_PMARG, _GRAPHH + 3 * _PMARG / 2, w, h)
        ax1 = axes(_PMARG, _PMARG, w, _GRAPHH)
        ax2 = axes(w + 3 * _PMARG / 2 + _D, _GRAPHH + 3 * _PMARG / 2, _GRAPHH, h)

    Rmax, Zmax = radpos2Dcomb["Rmax"], radpos2Dcomb["Zmax"]
    extent = (0.0, Rmax, 0.0, Zmax) if half else (-Rmax, Rmax, 0.0, Zmax)
    ax0.imshow(np.clip(RGBwmask, 0, 1), extent=extent, origin="lower")
    ax0.set_axis_off()

    columns: dict[str, NDArray[np.float64]] = {}

    def outline(boundary: NDArray[np.int64]) -> NDArray[np.float64]:
        B = np.asarray(boundary, dtype=np.float64).copy()
        if not half:
            B[:, 1] = B[:, 1] - Rmax
        else:
            # MATLAB keeps B(:,1) > 1 & B(:,2) > 1, 1-based
            B = B[(B[:, 0] > 0) & (B[:, 1] > 0)]
        return B

    # density outlines of the individual colonies, on the pooled grid
    radpos2D = []
    for pi, position in enumerate(positions):
        single = radialPositive2D(
            [position], meta, channelThresholds, {**options, "Rmax": Rmax, "Zmax": Zmax}
        )
        radpos2D.append(single)
        B = outline(single["boundaries"][0])
        ax0.plot(B[:, 1], B[:, 0], "-", linewidth=2, color=_GRAY)
        columns[f"Col {pi} bdry (x)"] = B[:, 0]
        columns[f"Col {pi} bdry (y)"] = B[:, 1]

    # overall density outline; its extent in micron (MATLAB's 1-based pixels)
    Bcomb = np.asarray(radpos2Dcomb["boundaries"][0])
    Rcutoff = (float(Bcomb[:, 1].max()) + 1) * xres
    Zcutoff = (float(Bcomb[:, 0].max()) + 1) * xres
    B = outline(Bcomb)
    ax0.plot(B[:, 1], B[:, 0], "-", linewidth=_LW, color=_GRAY)
    columns["Combined bdry (x)"] = B[:, 0]
    columns["Combined bdry (y)"] = B[:, 1]

    # colors of the three channels and of the negative cells
    match color:
        case "RGB":
            colors = np.vstack([lines(5)[[1, 4, 0]], [[0.0, 0.0, 0.0]]])
        case "CMY":
            colors = np.array(
                [[0, 1, 1], [1, 0, 1], [1, 0.8, 0], [0, 0, 0]], dtype=float
            )
        case _:
            colors = np.array(
                [[1, 0, 1], lines(5)[4], [0, 0, 0], [0, 0, 0]], dtype=np.float64
            )

    chanlabels = [*(meta.channelLabel or []), "negative"]
    shown = [*channels, 3.0]

    def marginals(axis: str) -> list[list[NDArray[np.float64]]]:
        coord, cutoff = (r, Rcutoff) if axis == "R" else (z, Zcutoff)
        profiles: list[list[NDArray[np.float64]]] = [[] for _ in range(4)]
        for single in radpos2D:
            for ci in range(3):
                prof = np.asarray(
                    single[f"positive{axis}_norm_scaled"][ci], dtype=float
                ).copy()
                prof[coord > cutoff] = np.nan
                profiles[ci].append(prof)
            prof = np.asarray(single[f"negative{axis}_norm_scaled"], dtype=float).copy()
            prof[coord > cutoff] = np.nan
            profiles[3].append(prof)
        return profiles

    # profiles in r
    r = np.asarray(radpos2D[0]["r_scaled"], dtype=np.float64) * xres
    z = np.asarray(radpos2D[0]["z_scaled"], dtype=np.float64) * xres
    columns["r"] = r
    plt.sca(ax1)
    handles, legendstr = [], []
    summed = marginals("R")
    for cii, ci in enumerate(shown):
        if np.isnan(ci):
            continue
        mean, std = _columnStats(summed[int(ci)])
        good = ~np.isnan(mean + std)
        ax1.fill(
            np.concatenate([r[good], r[good][::-1]]),
            np.concatenate([(mean + std)[good], (mean - std)[good][::-1]]),
            color=colors[cii], alpha=0.2, edgecolor="none",
        )  # fmt: skip
        (g,) = ax1.plot(r, mean, color=colors[cii], linewidth=_LW)
        handles.append(g)
        legendstr.append(chanlabels[int(ci) + 1])
        columns[f"{chanlabels[int(ci) + 1]} (r mean)"] = mean
        columns[f"{chanlabels[int(ci) + 1]} (r std)"] = std
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("positive fraction")
    ax1.set_xlabel("r (μm)")
    ax1.set_xlim(*((0, Rmax * xres) if half else (-Rmax * xres, Rmax * xres)))
    cleanSubplot(fs, _LW)
    # MATLAB: legend Position [0.35 0.85 0.1 0.2] in the figure, horizontal, no box,
    # font 0.9 of the axes font
    fig.legend(handles, legendstr, ncols=len(handles), frameon=False, loc="center",
               bbox_to_anchor=(0.4, 0.95), fontsize=0.9 * fs)  # fmt: skip

    # profiles in z
    columns["z"] = z
    plt.sca(ax2)
    summed = marginals("Z")
    for cii, ci in enumerate(shown):
        if np.isnan(ci):
            continue
        mean, std = _columnStats(summed[int(ci)])
        good = ~np.isnan(mean + std)
        ax2.fill(
            np.concatenate([(mean + std)[good], (mean - std)[good][::-1]]),
            np.concatenate([z[good], z[good][::-1]]),
            color=colors[cii], alpha=0.2, edgecolor="none",
        )  # fmt: skip
        ax2.plot(mean, z, color=colors[cii], linewidth=_LW)
        columns[f"{chanlabels[int(ci) + 1]} (z mean)"] = mean
        columns[f"{chanlabels[int(ci) + 1]} (z std)"] = std
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 0.9 * Zmax * xres)
    ax2.set_xlabel("positive fraction")
    ax2.set_ylabel("z (μm)")
    cleanSubplot(fs, _LW)

    # data underlying the graphs, each column NaN past its length
    n = max(len(v) for v in columns.values())
    radpos2Dcomb["dataTable"] = pd.DataFrame(
        {
            k: np.concatenate([v, np.full(n - len(v), np.nan)])
            for k, v in columns.items()
        }
    )
    return radpos2Dcomb
