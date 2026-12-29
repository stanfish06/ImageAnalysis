from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.fixed.getIntensityLimits import mipOf
from imageanalysis.general.shared import imadjust

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# label colors per channel color: gray, red, green, blue
_COLORS = ((0.9, 0.9, 0.9), (1, 0.5, 0.5), (0.5, 1, 0.5), (0.5, 0.5, 1))
# label font size in points; MATLAB uses 5 in the overview figure, which is never made
_FONT_SIZE = 20


def previewRGB(
    img: NDArray[Any],
    Ilim: NDArray[Any],
    channels: Sequence[int],
    channelColor: Sequence[int],
) -> NDArray[np.uint16]:
    """
    RGB preview of one readStack image: adjusted channels added into color planes.

    source: the MIPRGB block of savePreviews.m

    Parameters
    ----------
    img : numpy.ndarray
        rows x columns x channels x z image
    Ilim : numpy.ndarray
        2 x channels contrast limits
    channels : sequence of int
        0-based channels to include
    channelColor : sequence of int
        per channel: 1, 2, 3 for red, green, blue, 0 for gray; others are left out

    Returns
    -------
    numpy.ndarray
        rows x columns x 3 uint16; sums saturate as in MATLAB
    """
    MIP = mipOf(img).copy()
    for ci in range(MIP.shape[2]):
        MIP[:, :, ci] = imadjust(MIP[:, :, ci], Ilim[:, ci])
    MIPRGB = np.zeros((MIP.shape[0], MIP.shape[1], 3), dtype=np.float64)
    for ci in channels:
        color = channelColor[ci]
        if 0 < color < 4:
            MIPRGB[:, :, color - 1] += MIP[:, :, ci]
        elif color == 0:
            MIPRGB += MIP[:, :, ci : ci + 1]
    # uint16 addition saturates
    return np.minimum(MIPRGB, np.iinfo(np.uint16).max).astype(np.uint16)


def _writeFigure(
    filename: Path,
    MIPRGB: NDArray[np.uint16],
    labels: list[tuple[float, float, str, Any]],
) -> None:
    """Show the RGB image at its size with the labels and save it as JPEG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dpi = 100
    ysize, xsize = MIPRGB.shape[:2]
    fig = Figure(figsize=(xsize / dpi, ysize / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(MIPRGB.astype(np.float64) / np.iinfo(np.uint16).max)
    ax.set_axis_off()
    for x, y, text, color in labels:
        ax.text(x, y, text, fontsize=_FONT_SIZE, color=color, fontweight="bold")
    fig.savefig(filename, dpi=dpi)


def savePreviews(
    images: Sequence[Sequence[Sequence[NDArray[Any] | None] | None]],
    experimentMeta: Mapping[str, Any],
    IlimAll: Sequence[NDArray[Any]],
    postfix: str = "",
    showfilename: bool = True,
) -> dict[str, NDArray[np.uint16]]:
    """
    Save an RGB preview JPEG of every image, labeled with its channels and condition.

    source: savePreviews.m

    The channels in experimentMeta['channels'] make the RGB preview; with one
    channel it is gray. Writes ``<file name>_preview<postfix>.jpg`` in
    experimentMeta['dataDir']. MATLAB draws the figure and saves it with
    ``export_fig``; the port draws it with matplotlib at the image size, so labels
    look different (D39). MATLAB's overview figure branch is switched off
    (``for overview = [false]``) and not ported. Fix: a condition that is a name,
    not a list of names per file, labels every file of the well (MATLAB errors on
    ``P.conditions{i,j}{k}``).

    Parameters
    ----------
    images : grid of lists of numpy.ndarray
        images[i][j][k]: the k-th readStack image of well (i, j)
    experimentMeta : mapping
        'dataDir', 'channels' (0-based), 'channelColor' (per label set),
        'fileNames' and 'conditions' (grids like images), 'channelLabels',
        'channelLabelIdx' (grid of 0-based label set indices)
    IlimAll : sequence of numpy.ndarray
        2 x channels limits per label set, from ``getIntensityLimits``
    postfix : str, optional
        appended to the file names
    showfilename : bool, optional
        draw the channel labels and the condition

    Returns
    -------
    dict of str to numpy.ndarray
        file name -> the RGB image shown in it (uint16)
    """
    P = experimentMeta
    channels = [int(c) for c in np.atleast_1d(P["channels"])]
    saved: dict[str, NDArray[np.uint16]] = {}
    for i, row in enumerate(images):
        for j, stacks in enumerate(row):
            for k, img in enumerate(stacks or []):
                if img is None or np.size(img) == 0:
                    continue
                li = P["channelLabelIdx"][i][j]
                colors = list(P["channelColor"][li])
                MIPRGB = previewRGB(img, IlimAll[li], channels, colors)
                labels: list[tuple[float, float, str, Any]] = []
                if showfilename:
                    ysize = MIPRGB.shape[0]
                    channelLabels = P["channelLabels"][li]
                    labels = [
                        (
                            50 + ci * 200,
                            ysize - 75,
                            channelLabels[ci],
                            _COLORS[colors[ci]],
                        )
                        for ci in channels
                    ]
                    condition = P["conditions"][i][j]
                    if not isinstance(condition, str):
                        condition = condition[k]
                    labels.append((50, 50, str(condition), (0.99, 0.99, 0.99)))
                barefname = Path(P["fileNames"][i][j][k]).stem
                filename = f"{barefname}_preview{postfix}.jpg"
                _writeFigure(Path(P["dataDir"]) / filename, MIPRGB, labels)
                saved[filename] = MIPRGB
    return saved
