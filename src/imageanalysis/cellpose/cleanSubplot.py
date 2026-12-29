from __future__ import annotations

import matplotlib.pyplot as plt


def cleanSubplot(fs: float = 20, lw: float = 2) -> None:
    """
    Style the current axes: white figure, black axes of line width lw, bold font fs.

    source: cleanSubplot.m (``cleanSubplot(fontsize, linewidth)``)

    MATLAB sets the font to Arial; matplotlib keeps its default family when Arial is
    not installed.
    """
    fig, ax = plt.gcf(), plt.gca()
    fig.set_facecolor("w")
    ax.set_facecolor("w")
    for spine in ax.spines.values():
        spine.set_linewidth(lw)
        spine.set_color("k")
    ax.tick_params(width=lw, labelsize=fs, colors="k")
    for text in [
        ax.title,
        ax.xaxis.label,
        ax.yaxis.label,
        *ax.get_xticklabels(),
        *ax.get_yticklabels(),
    ]:
        text.set_fontsize(fs)
        text.set_fontweight("bold")
