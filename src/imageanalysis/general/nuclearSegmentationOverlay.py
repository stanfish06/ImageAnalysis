from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .colormaps import jet
from .shared import bwconncomp, imadjust, label2rgb, mat2gray, matlabCast, stretchlim


def nuclearSegmentationOverlay(
    im: NDArray[Any] | None,
    seg: NDArray[Any],
    fgseg: NDArray[Any] | None = None,
    rng: np.random.Generator | None = None,
    order: NDArray[Any] | None = None,
) -> NDArray[np.uint8]:
    """
    Overlay of an image and its nuclear segmentation, one jet color per nucleus.

    The nuclei are labeled (8-connected, column-major order as ``bwlabel``) and
    colored with ``jet(N)`` in a random order. MATLAB draws the order with
    ``randperm``, which numpy cannot reproduce; rng sets it here.

    Parameters
    ----------
    im : numpy.ndarray or None
        2-D image under the segmentation, contrast-stretched to 0.5 % saturation;
        None or empty for the segmentation alone
    seg : numpy.ndarray
        2-D nuclear mask
    fgseg : numpy.ndarray, optional
        foreground mask; foreground outside the nuclei is added in white. MATLAB
        tests ``isempty('fgseg')`` (the name, never empty), so an empty fgseg
        errors there; here it counts as absent.
    rng : numpy.random.Generator, optional
        generator for the color order, default a fresh one
    order : numpy.ndarray, optional
        0-based jet(N) row of each label (MATLAB's ``randperm(N)`` minus 1), in
        place of a random order

    Returns
    -------
    numpy.ndarray
        rows x columns x 3 uint8 overlay
    """
    seg = np.asarray(seg)
    if fgseg is None or np.size(fgseg) == 0:
        fg = np.zeros((*seg.shape, 3), dtype=np.float64)
    else:
        fg = 255 * (np.asarray(fgseg, dtype=np.float64) - seg)
        if fg.ndim == 2:
            fg = fg[:, :, None]

    L, N = bwconncomp(BW=seg)
    if order is not None:
        p = np.asarray(order, dtype=np.int64)
    else:
        p = (rng if rng is not None else np.random.default_rng()).permutation(N)
    cmap = jet(N)[p]

    Lrgb = label2rgb(L=L, cmap=cmap, zerocolor="k").astype(np.float64)

    if im is not None and np.size(im) > 0:
        gray = mat2gray(np.asarray(im))
        I = imadjust(gray, stretchlim(gray, 0.005))
        out = np.asarray(I, dtype=np.float64)[:, :, None] * 255 * 0.5 + 0.4 * fg
        out = out + 0.7 * Lrgb
    else:
        out = 0.8 * fg + Lrgb
    return matlabCast(out, np.dtype(np.uint8))
