"""
MATLAB color orders (`orderedcolors`) and the `jet` colormap as RGB arrays in [0, 1].

Values are MATLAB R2026a `orderedcolors(name)` printed to 4 decimals. Each array is n x
3, one color per row, in MATLAB's order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

gem: NDArray[np.float64] = np.array(
    [
        [0.0660, 0.4430, 0.7450],
        [0.8660, 0.3290, 0.0000],
        [0.9290, 0.6940, 0.1250],
        [0.5210, 0.0860, 0.8190],
        [0.2310, 0.6660, 0.1960],
        [0.1840, 0.7450, 0.9370],
        [0.8190, 0.0150, 0.5450],
    ],
    dtype=np.float64,
)
gem12: NDArray[np.float64] = np.array(
    [
        [0.0660, 0.4430, 0.7450],
        [0.8660, 0.3290, 0.0000],
        [0.9290, 0.6940, 0.1250],
        [0.5210, 0.0860, 0.8190],
        [0.2310, 0.6660, 0.1960],
        [0.1840, 0.7450, 0.9370],
        [0.8190, 0.0150, 0.5450],
        [1.0000, 0.8390, 0.0390],
        [0.3960, 0.5090, 0.9920],
        [1.0000, 0.2700, 0.2270],
        [0.0000, 0.6390, 0.6390],
        [0.7960, 0.5170, 0.3640],
    ],
    dtype=np.float64,
)
glow: NDArray[np.float64] = np.array(
    [
        [0.1490, 0.5490, 0.8660],
        [0.9600, 0.4660, 0.1600],
        [1.0000, 0.9090, 0.3920],
        [0.7520, 0.3600, 0.9840],
        [0.2860, 0.8580, 0.2500],
        [0.4230, 0.9560, 1.0000],
        [0.9490, 0.4030, 0.7720],
    ],
    dtype=np.float64,
)
glow12: NDArray[np.float64] = np.array(
    [
        [0.1490, 0.5490, 0.8660],
        [0.9600, 0.4660, 0.1600],
        [1.0000, 0.9090, 0.3920],
        [0.7520, 0.3600, 0.9840],
        [0.2860, 0.8580, 0.2500],
        [0.4230, 0.9560, 1.0000],
        [0.9490, 0.4030, 0.7720],
        [0.9960, 0.7520, 0.2980],
        [0.4900, 0.6620, 1.0000],
        [1.0000, 0.4780, 0.4540],
        [0.1210, 0.8110, 0.7450],
        [0.8620, 0.6000, 0.4230],
    ],
    dtype=np.float64,
)
sail: NDArray[np.float64] = np.array(
    [
        [0.0620, 0.2580, 0.5010],
        [0.3290, 0.7130, 1.0000],
        [1.0000, 0.2700, 0.2270],
        [0.5640, 0.1490, 0.1330],
        [0.0660, 0.4430, 0.7450],
    ],
    dtype=np.float64,
)
reef: NDArray[np.float64] = np.array(
    [
        [0.8660, 0.3290, 0.0000],
        [0.3290, 0.7130, 1.0000],
        [0.0660, 0.4430, 0.7450],
        [0.9960, 0.5640, 0.2620],
        [0.4540, 0.9210, 0.8540],
        [0.0000, 0.6390, 0.6390],
    ],
    dtype=np.float64,
)
meadow: NDArray[np.float64] = np.array(
    [
        [0.0070, 0.3450, 0.0540],
        [0.2270, 0.7840, 0.1920],
        [1.0000, 0.8390, 0.0390],
        [0.9600, 0.4660, 0.1600],
        [0.7520, 0.2980, 0.0430],
        [0.9800, 0.5410, 0.8310],
        [0.4900, 0.6620, 1.0000],
    ],
    dtype=np.float64,
)
dye: NDArray[np.float64] = np.array(
    [
        [0.7170, 0.1920, 0.1720],
        [0.2310, 0.6660, 0.1960],
        [0.3680, 0.1330, 0.5880],
        [0.0660, 0.4430, 0.7450],
        [0.8660, 0.3290, 0.0000],
        [0.0070, 0.4700, 0.5010],
        [0.9130, 0.3170, 0.7210],
    ],
    dtype=np.float64,
)
earth: NDArray[np.float64] = np.array(
    [
        [0.0620, 0.2580, 0.5010],
        [0.7170, 0.1920, 0.1720],
        [0.6110, 0.4660, 0.1250],
        [0.0070, 0.3450, 0.0540],
        [0.8620, 0.6000, 0.4230],
        [0.3720, 0.1050, 0.0310],
        [1.0000, 0.8190, 0.6190],
    ],
    dtype=np.float64,
)

_PALETTES: dict[str, NDArray[np.float64]] = {
    "gem": gem,
    "gem12": gem12,
    "glow": glow,
    "glow12": glow12,
    "sail": sail,
    "reef": reef,
    "meadow": meadow,
    "dye": dye,
    "earth": earth,
}


def jet(m: float) -> NDArray[np.float64]:
    """
    MATLAB's jet colormap with m colors, blue to red.

    source: ``jet(m)`` (MATLAB builtin), ``jet.m``
    """
    # m can come from a .mat file as a double
    m = int(m)
    n = int(np.ceil(m / 4))
    u = np.concatenate(
        [np.arange(1, n + 1) / n, np.ones(max(n - 1, 0)), np.arange(n, 0, -1) / n]
    )
    # 1-based color indices of the green, red and blue ramps
    g = int(np.ceil(n / 2)) - int(m % 4 == 1) + np.arange(1, u.size + 1)
    r = g + n
    b = g - n
    g, r, b = g[g <= m], r[r <= m], b[b >= 1]
    J = np.zeros((m, 3), dtype=np.float64)
    J[r - 1, 0] = u[: r.size]
    J[g - 1, 1] = u[: g.size]
    J[b - 1, 2] = u[u.size - b.size :]
    return J


def orderedcolors(palettename: str) -> NDArray[np.float64]:
    """
    Return a copy of a MATLAB color order.

    source: MATLAB builtin orderedcolors

    Parameters
    ----------
    palettename : str
        One of ``"gem"``, ``"gem12"``, ``"glow"``, ``"glow12"``, ``"sail"``, ``"reef"``, ``"meadow"``, ``"dye"``, ``"earth"``.

    Returns
    -------
    numpy.ndarray
        n x 3 float64 RGB values in [0, 1].

    Raises
    ------
    ValueError
        If ``palettename`` is not a MATLAB color order.
    """
    if palettename not in _PALETTES:
        raise ValueError(
            f"Invalid palette name {palettename!r}; expected one of {', '.join(_PALETTES)}"
        )
    return _PALETTES[palettename].copy()


def lines(m: float) -> NDArray[np.float64]:
    """
    MATLAB's lines colormap with m colors: the default color order, repeated.

    source: ``lines(m)`` (MATLAB builtin); the default axes color order is ``gem``
    """
    gem = orderedcolors("gem")
    return gem[np.arange(int(m)) % gem.shape[0]]
