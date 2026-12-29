from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import (
    imadjust,
    imopen,
    imresize,
    imwrite,
    matlabCast,
    matlabRound,
    num2str,
    strel,
)
from imageanalysis.preprocessing.stitchedlim import stitchedlim

if TYPE_CHECKING:
    from collections.abc import Mapping

    from imageanalysis.general.Metadata import Metadata

_UINT16_MAX = 2**16 - 1
# disk radius of the background opening in the cross sections
_BG_DISK = 50
# scalebar: length in micron, margins from the bottom and right edge, thickness
_SCALEBAR_MICRON = 50
_ZMARG, _XMARG, _SCALEBAR_W = 40, 40, 12


def _add(a: NDArray[Any], b: NDArray[Any]) -> NDArray[np.uint16]:
    """Uint16 sum saturating at the maximum, as MATLAB integer arithmetic."""
    return matlabCast(
        a.astype(np.float64) + b.astype(np.float64), np.dtype(np.uint16)
    ).astype(np.uint16)


def makeXsection(
    im: NDArray[Any],
    fname_prefix: str | Path,
    meta: Metadata,
    options: Mapping[str, Any],
) -> list[NDArray[np.float64]]:
    """
    Save z cross sections of a stack per channel, as RGB and with the nuclei added.

    The cross section is the maximum over the rows (``direction`` 'y') or columns
    ('x') in ``index``, resized along z to ``round(zres / xres * nz)`` slices (bicubic),
    flipped so the top slice is up, background-subtracted with an opening by a
    disk of 50 pixels and contrast-adjusted with ``Ilim``. Writes, with ``N`` =
    ``num2str`` of the first and last index (0-based) and ``d`` the direction:

    - ``<prefix>_<channelLabel>_<N>_<d>z.png`` per channel (16-bit)
    - ``<prefix>_<RGBset labels>_<N>_<color>_<d>z.png``: the RGBset channels as RGB
      ('RGB'), CMY or GM, with a 50 micron scalebar unless ``scalebar`` is false
    - ``<prefix>_<RGBset labels>DAPI_<N>_<color>_<d>z.png``: the same plus the
      nuclear channel in every color
    - ``<prefix>_<d>sect_<N>.png``: a matplotlib figure of the channels and the
      combined image (MATLAB: subplot_tight figure saved with saveas)

    Deviations: MATLAB reads ``options.direction`` after defaulting the variable
    ``direction``, so it errors without the field; the port uses the default. The
    scalebar sizes are defined only when ``options.scalebar`` is missing, so
    passing it errors in MATLAB; the port always defines them. MATLAB also draws
    the cross-section line on contrast-adjusted MIPs it never writes or shows; the
    port leaves that out.

    Parameters
    ----------
    im : numpy.ndarray
        rows x columns x channels x z (x 1 time point), uint16
    fname_prefix : str or pathlib.Path
        start of the file names
    meta : Metadata
        nChannels, nucChannel, channelLabel, xres and zres
    options : mapping
        index (0-based row or column, or a sequence of them), RGBset (0-based
        channels, up to 3), tol (nChannels x 2 saturation fractions); optional Ilim
        (limits per channel, as returned), direction ('y' or 'x', default 'y'),
        color ('RGB', 'CMY' or 'GM', default 'RGB'), scalebar (default True)

    Returns
    -------
    list of numpy.ndarray
        the contrast limits per channel: options['Ilim'] if given, otherwise
        ``stitchedlim`` of each channel's MIP with its tol
    """
    import matplotlib.pyplot as plt

    index = np.atleast_1d(np.asarray(options["index"], dtype=np.int64))
    RGBset = [int(c) for c in np.atleast_1d(options["RGBset"])]
    tol = np.asarray(options["tol"], dtype=np.float64)
    Ilim: list[NDArray[np.float64]] = list(options.get("Ilim") or [])
    fillIlim = not Ilim
    direction = options.get("direction", "y")
    color = options.get("color", "RGB")
    scalebar = options.get("scalebar", True)
    if direction not in ("y", "x"):
        raise ValueError("unknown direction")

    if im.ndim == 5:
        if im.shape[4] != 1:
            raise ValueError("im has more than one time point")
        im = im[..., 0]
    nChannels = meta.nChannels or 0
    labels = list(meta.channelLabel or [])
    nucChannel = meta.nucChannel or 0
    xres, zres = float(meta.xres or 0), float(meta.zres or 0)

    MIP = im.max(axis=3)
    if fillIlim:
        Ilim = [stitchedlim(MIP[:, :, ci], tol=tol[ci]) for ci in range(nChannels)]

    newnslices = int(matlabRound(np.array(zres / xres * im.shape[3])))
    if newnslices == 0:
        raise ValueError(
            "newnslices is empty or zero, resolution is probably set incorrectly"
        )
    crosssize = im.shape[1] if direction == "y" else im.shape[0]
    N = num2str(index[[0, -1]])
    prefix = str(fname_prefix)

    scaled = np.zeros((newnslices, crosssize, nChannels), dtype=np.uint16)
    for ci in range(nChannels):
        if direction == "y":
            imxsect = im[index, :, ci, :].max(axis=0)
        else:
            imxsect = im[:, index, ci, :].max(axis=1)
        plane = np.flipud(imresize(imxsect, [crosssize, newnslices]).T)
        # background subtraction in the cross section
        plane = plane - imopen(plane, strel("disk", _BG_DISK))
        scaled[:, :, ci] = imadjust(plane, Ilim[ci])
        imwrite(
            np.ascontiguousarray(scaled[:, :, ci]),
            Path(f"{prefix}_{labels[ci]}_{N}_{direction}z.png"),
        )
    C1 = scaled[:, :, RGBset[0]]
    C2 = scaled[:, :, RGBset[1]] if len(RGBset) >= 2 else np.zeros_like(C1)
    C3 = scaled[:, :, RGBset[2]] if len(RGBset) == 3 else np.zeros_like(C1)
    match color:
        case "RGB":
            combined = np.stack([C1, C2, C3], axis=2)
        case "CMY":
            combined = np.stack([_add(C3, C2), _add(C1, C3), _add(C1, C2)], axis=2)
        case "GM":
            combined = np.stack([C2, _add(C1, C3), C2], axis=2)
        case _:
            raise ValueError("invalid color option")

    # scalebar, 50 micron, in the bottom right corner
    if scalebar:
        nPixels = int(matlabRound(np.array(_SCALEBAR_MICRON / xres)))
        rows, cols = combined.shape[:2]
        top = rows - _ZMARG - _SCALEBAR_W - 1
        left = cols - _XMARG - nPixels - 1
        if top < 0 or left < 0:
            # MATLAB indexes below 1 and errors
            raise ValueError("cross section too small for the scalebar")
        combined[top : rows - _ZMARG, left : cols - _XMARG, :] = _UINT16_MAX

    RGBlabels = "".join(labels[c] for c in RGBset)
    imwrite(combined, Path(f"{prefix}_{RGBlabels}_{N}_{color}_{direction}z.png"))

    fig, axes = plt.subplots(nChannels + 1, 1, squeeze=False)
    for ci in range(nChannels):
        ax = axes[ci, 0]
        ax.imshow(scaled[:, :, ci], cmap="gray")
        ax.set_title(labels[ci])
        ax.axis("off")
    # the combined image with the nuclear channel added to every color
    xzim = combined.copy()
    for i in range(3):
        xzim[:, :, i] = _add(xzim[:, :, i], scaled[:, :, nucChannel])
    imwrite(xzim, Path(f"{prefix}_{RGBlabels}DAPI_{N}_{color}_{direction}z.png"))
    ax = axes[nChannels, 0]
    # imshow(xzim, []) of an RGB image shows it as is
    ax.imshow(xzim.astype(np.float64) / _UINT16_MAX)
    ax.set_title("".join(f"{labels[c]}; " for c in RGBset))
    ax.axis("off")
    fig.savefig(f"{prefix}_{direction}sect_{N}.png")
    return Ilim
