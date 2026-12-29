"""Python port of imageanalysis/approximateconvexdecomposition/visualize_nuclei_v2.m."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.distinguishable_colors import distinguishable_colors
from imageanalysis.general.shared import bwconncomp, regionprops

# distinguishable_colors picks colors in batches of this many
_COLOR_BATCH = 9000


def _im2double(img: NDArray[Any]) -> NDArray[np.float64]:
    """MATLAB ``im2double``: integers scaled to [0, 1], floats kept."""
    img = np.asarray(img)
    if img.dtype == np.bool_:
        return img.astype(np.float64)
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        return (img.astype(np.float64) - info.min) / (float(info.max) - info.min)
    return img.astype(np.float64)


def visualize_nuclei_v2(
    seg: NDArray[Any], img: NDArray[Any] | None = None, s: float = 0.5
) -> tuple[NDArray[np.float64], int]:
    """
    Overlay each object of a segmentation in its own color on an image.

    source: visualize_nuclei_v2.m

    Objects are the 8-connected components of a binary segmentation, or the labels
    of a label matrix. Colors come from ``distinguishable_colors`` against black,
    9000 at a time.

    Parameters
    ----------
    seg : numpy.ndarray
        segmentation; only the first plane of a stack is used
    img : numpy.ndarray, optional
        grayscale image under the overlay, black by default
    s : float
        opacity of the colors

    Returns
    -------
    im : numpy.ndarray
        rows x columns x 3 RGB image in [0, 1]
    ncomps : int
        number of objects
    """
    seg = np.asarray(seg)
    if seg.ndim > 2:
        seg = seg[:, :, 0]
    image = np.zeros(seg.shape) if img is None else _im2double(img)
    # regionprops of a logical image takes its connected components
    labels = bwconncomp(seg)[0] if seg.dtype == np.bool_ else seg.astype(np.int64)
    idxlists = regionprops(labels, ["PixelIdxList"])["PixelIdxList"]
    ncomps = len(idxlists)
    colors = np.zeros((ncomps, 3))
    for ci in range(0, ncomps, _COLOR_BATCH):
        count = min(ncomps, ci + _COLOR_BATCH) - ci
        colors[ci : ci + count] = distinguishable_colors(count, "k")
    channels = np.zeros((3, seg.size))
    for li, idx in enumerate(idxlists):
        channels[:, idx] = colors[li][:, None]
    overlay = np.stack([c.reshape(seg.shape, order="F") for c in channels], axis=2)
    im = s * overlay + (1 - s) * np.repeat(image[:, :, None], 3, axis=2)
    return im, ncomps
