"""
Timothy E.

Holy, 2010-2011.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from imageanalysis.general.shared import linspace

# number of grid divisions along each axis in RGB space
_N_GRID = 30
# MATLAB ColorSpec letters
_COLOR_SPEC = {
    "r": (1.0, 0.0, 0.0),
    "g": (0.0, 1.0, 0.0),
    "b": (0.0, 0.0, 1.0),
    "w": (1.0, 1.0, 1.0),
    "c": (0.0, 1.0, 1.0),
    "m": (1.0, 0.0, 1.0),
    "y": (1.0, 1.0, 0.0),
    "k": (0.0, 0.0, 0.0),
}
# sRGB.icm colorants (rows red, green, blue; s15Fixed16 numbers) and tone curve length
_SRGB_COLORANTS = (
    np.array(
        [[28578, 14581, 912], [25241, 46981, 6362], [9376, 3972, 46799]],
        dtype=np.float64,
    )
    / 65536
)
_SRGB_TRC_POINTS = 1024
# whitepoint('ICC') and whitepoint('D50')
_WP_ICC = np.array([0x7B6B / 0x8000, 1.0, 0x6996 / 0x8000])
_WP_D50 = np.array([0.96419865576090, 1.0, 0.82511648322104])
_BRADFORD = np.array(
    [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
)


def srgb2lab(rgb: NDArray[Any]) -> NDArray[np.float64]:
    """
    Convert sRGB rows to L*a*b* as MATLAB's ``applycform(rgb, makecform('srgb2lab'))``.

    source: makecform.m 'srgb2lab' (Image Processing Toolbox), with the private
    functions applymattrc_fwd.m, applycurve.m, applychad.m and xyz2lab.m

    MATLAB reads the sRGB.icm profile: a 1024-point tone curve (the sRGB formula
    quantized to uint16, so it is rebuilt here) interpolated with a not-a-knot
    spline, the profile's colorant matrix, a Bradford adaptation from D50 to the ICC
    white point, and Lab relative to the ICC white point. Matches MATLAB within
    2e-13 on the 30^3 grid of ``distinguishable_colors``.
    """
    x = linspace(0.0, 1.0, _SRGB_TRC_POINTS)
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    trc = np.floor(linear * 65535 + 0.5) / 65535.0
    rgb = np.clip(np.asarray(rgb, dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
    xyz = CubicSpline(x, trc, bc_type="not-a-knot")(rgb) @ _SRGB_COLORANTS
    rgbs = _WP_D50 @ _BRADFORD.T
    rgbe = _WP_ICC @ _BRADFORD.T
    adapter = np.linalg.solve(_BRADFORD, np.diag(rgbe / rgbs)) @ _BRADFORD
    t = (xyz @ adapter.T) / _WP_ICC
    # MATLAB's xyz .^ (1/3); cbrt rounds differently and changes near-ties
    f = t ** (1 / 3)
    small = t <= 216 / 24389
    f[small] = 841 / 108 * t[small] + 16 / 116
    return np.column_stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])]
    )


def _parsecolor(s: Any) -> NDArray[np.float64]:
    """Convert a ColorSpec letter (or 'black'/'blue') or RGB rows to RGB rows."""
    if isinstance(s, str):
        if s[:3].lower() == "bla":
            return np.zeros((1, 3))
        if s[:3].lower() == "blu":
            return np.array([[0.0, 0.0, 1.0]])
        return np.array([_COLOR_SPEC[s[0]]])
    return np.asarray(s, dtype=np.float64).reshape(-1, 3)


def distinguishable_colors(n_colors: int, bg: Any = "w") -> NDArray[np.float64]:
    """
    Pick colors that are maximally perceptually distinct.

    source: distinguishable_colors.m

    Of a 30^3 grid of RGB colors, take each time the one farthest in Lab space from
    the background and all colors picked before. The sequence is the same however
    many colors are requested. MATLAB's optional conversion function argument is
    not ported.

    Parameters
    ----------
    n_colors : int
        number of colors
    bg : str or array_like or list
        background color(s) to stay away from: a ColorSpec letter, RGB rows, or a
        list of either; white by default

    Returns
    -------
    numpy.ndarray
        n_colors x 3 RGB values
    """
    if isinstance(bg, list):
        bg = np.vstack([_parsecolor(c) for c in bg])
    else:
        bg = _parsecolor(bg)
    x = linspace(0.0, 1.0, _N_GRID)
    # ndgrid order: the first coordinate varies fastest
    R, G, B = np.meshgrid(x, x, x, indexing="ij")
    rgb = np.column_stack([R.ravel(order="F"), G.ravel(order="F"), B.ravel(order="F")])
    if n_colors > rgb.shape[0] / 3:
        raise ValueError("You can't readily distinguish that many colors")
    lab = srgb2lab(rgb)
    bglab = srgb2lab(bg)
    # distances from the candidate colors to all but the last background color
    mindist2 = np.full(rgb.shape[0], np.inf)
    for b in bglab[:-1]:
        mindist2 = np.minimum(((lab - b) ** 2).sum(axis=1), mindist2)
    colors = np.zeros((n_colors, 3))
    # initialize by making the "previous" color equal to background
    lastlab = bglab[-1]
    for i in range(n_colors):
        dist2 = ((lab - lastlab) ** 2).sum(axis=1)
        mindist2 = np.minimum(dist2, mindist2)
        index = int(np.argmax(mindist2))  # farthest from all previously-chosen colors
        colors[i] = rgb[index]
        lastlab = lab[index]
    return colors
