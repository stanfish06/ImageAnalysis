from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from imageanalysis.general.shared import imdilate, matlabCast, sprintf, strel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from imageanalysis.general.Position import Position
    from imageanalysis.micropattern.Colony import Colony

# MIP channels read; MATLAB reads 4
N_CHANNELS = 4
# zero margin added around each image before centering, in pixels
MARGIN = 300
# 50 micron scale bar: distance from the bottom-left corner and thickness, pixels
SCALEBAR_MICRON = 50
SCALEBAR_MARGIN = 50
SCALEBAR_WIDTH = 8
# lines between pie slices: dilation radius of the slice masks
LINE_RADIUS = 10
PI = np.arctan(1) * 4


def mipFiles(dataDir: Path, position: Position) -> tuple[str, str, str]:
    """
    Prefix, MIP folder and MIP file name format of a position.

    Self-stitched files (``stitched...``, ``FFstitched...``), Nikon ``.nd2`` and Andor
    ``.ims`` files; the filtered MIPs when ``filtered/`` holds them.
    """
    fmt = position.filenameFormat or ""
    filename = position.filename
    if fmt.startswith(("stitched", "FFstitched")):
        # self-stitched files start with stitched; one version of the code (not
        # current) used FF as a prefix for flatfield corrected
        print("self-stitched files")
        s = filename.split("_")
        if any((dataDir / "filtered").glob(f"{s[0]}_filtered_MIP_{s[1]}*")):
            print("using filtered MIP")
            prefix = f"{s[0]}_filtered_MIP_{s[1]}"
            subDir = "filtered"
        else:
            prefix = f"{s[0]}_MIP_{s[1]}"
            subDir = "MIP"
        return prefix, subDir, prefix + "_w%.4d_t0000.tif"
    if fmt.endswith("nd2"):
        # Nikon stitched file
        prefix = filename[:-4]
        if any((dataDir / "filtered").glob(f"{prefix}_filtered_MIP*")):
            print("using filtered MIP")
            return prefix, "filtered", prefix + "_filtered_MIP_w%.4d.tif"
        return prefix, "MIP", prefix + "_MIP_w%.4d.tif"
    if fmt.endswith("ims"):
        # Andor stitched file
        prefix = filename.replace("_FusionStitcher", "").replace(".ims", "")
        if any((dataDir / "filtered").glob(f"{prefix}_filtered_MIP*")):
            print("using filtered MIP")
            return prefix, "filtered", prefix + "_filtered_MIP_w%.4d.tif"
        return prefix, f"{prefix}_zslices", prefix + "_MIP_w%.4d.tif"
    raise ValueError("unknown case")


def readMIP(
    folder: Path, fnameFormat: str, ci: int, position: Position | None = None
) -> NDArray[Any]:
    """MIP of channel ci: the TIFF, else the JPEG of that name, else from the stack."""
    import tifffile
    from PIL import Image

    fname = folder / sprintf(fnameFormat, ci)
    try:
        return tifffile.imread(fname)
    except FileNotFoundError:
        try:
            return np.asarray(Image.open(fname.with_suffix(".jpg")))
        except FileNotFoundError:
            if position is None:
                raise
            warnings.warn(
                "problems with filename, default to positions.loadImage",
                UserWarning,
                stacklevel=3,
            )
            return np.max(position.loadImage(folder.parent, ci, 0), axis=2)


def scale(img: NDArray[Any], intensityScale: float) -> NDArray[Any]:
    """MATLAB's ``intensityScale * img``: rounded and saturated to the image class."""
    if intensityScale == 1:
        return img
    return matlabCast(intensityScale * img.astype(np.float64), img.dtype)


def pad(img: NDArray[Any]) -> NDArray[np.float64]:
    """Place the image, as double, inside a zero margin of MARGIN pixels."""
    X = np.zeros((img.shape[0] + 2 * MARGIN, img.shape[1] + 2 * MARGIN))
    X[MARGIN : MARGIN + img.shape[0], MARGIN : MARGIN + img.shape[1]] = img
    return X


def geometry(
    colony: Colony, shape: tuple[int, ...], radialMargin: float
) -> tuple[NDArray[np.float64], NDArray[np.bool_], float, NDArray[np.float64], int]:
    """
    Polar angle, outside-disk mask, xres, center (1-based) and disk radius.

    The angle runs from -pi to pi clockwise from the top, as MATLAB's
    ``atan2(X - cx, -(Y - cy))`` on 1-based pixel coordinates.
    """
    assert colony.radiusMicron is not None and colony.radiusPixel is not None
    assert colony.center is not None
    xres = colony.radiusMicron / colony.radiusPixel
    # 1-based [x y], as MATLAB's center
    center = np.atleast_2d(colony.center)[0] + 1 + MARGIN
    # micron margin
    Rmax = int(
        matlabCast(
            np.array(colony.radiusPixel + radialMargin / xres), np.dtype(np.uint16)
        )
    )
    X, Y = np.meshgrid(
        np.arange(1, shape[1] + 1, dtype=np.float64),
        np.arange(1, shape[0] + 1, dtype=np.float64),
    )
    R = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    F = np.arctan2(X - center[0], -(Y - center[1]))
    disk = np.asarray(Rmax < R, dtype=np.bool_)
    return F, disk, xres, center, Rmax


def cropRange(c: float, Rcrop: int) -> slice:
    """0-based slice of MATLAB's uint16 range ``c - Rcrop : c + Rcrop``."""
    lo = int(matlabCast(np.array(c - Rcrop), np.dtype(np.uint16)))
    hi = int(matlabCast(np.array(c + Rcrop), np.dtype(np.uint16)))
    return slice(lo - 1, hi)


def scalebar(img: NDArray[np.float64], npixels: int) -> None:
    """Black 50 micron bar near the bottom-left corner, in place."""
    n = img.shape[0]
    rows = slice(n - 1 - SCALEBAR_MARGIN, n - SCALEBAR_MARGIN + SCALEBAR_WIDTH)
    img[rows, SCALEBAR_MARGIN - 1 : SCALEBAR_MARGIN + npixels] = 0


def overlay(imgs: Sequence[NDArray[Any]], color: str) -> NDArray[np.float64]:
    """RGB overlay of three images: CMY, RGB or GM (green/magenta)."""
    i0, i1, i2 = (np.asarray(im, dtype=np.float64) for im in imgs[:3])
    match color:
        case "CMY":
            return np.stack([i1 + i2, i0 + i2, i0 + i1], axis=2)
        case "RGB":
            return np.stack([np.asarray(im, dtype=np.float64) for im in imgs], axis=2)
        case "GM":
            return np.stack([i1, i0, i1], axis=2)
        case _:
            raise ValueError("invalid color option")


def sliceMasks(
    F: NDArray[np.float64], N: int
) -> tuple[list[NDArray[np.bool_]], NDArray[np.bool_]]:
    """
    Pie slice masks and the lines between slices.

    Mask i is everything outside slice i (angle between -pi + i * 2pi/N and
    -pi + (i + 1) * 2pi/N), dilated by a disk of radius 10; the lines are where all
    masks overlap.
    """
    se = strel("disk", LINE_RADIUS)
    mask = []
    for i in range(1, N + 1):
        m = (-PI + (i - 1) * 2 * PI / N > F) | (-PI + i * 2 * PI / N < F)
        mask.append(imdilate(m, se))
    lines = mask[0].copy()
    for m in mask[1:]:
        lines &= m
    return mask, lines
