from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.approximateconvexdecomposition.visualize_nuclei_v2 import (
    visualize_nuclei_v2,
)
from imageanalysis.general.shared import imadjust, imresize, matlabRound

if TYPE_CHECKING:
    from collections.abc import Sequence

    from imageanalysis.general.Metadata import Metadata


def makeSegmentationCrossSection(
    img: NDArray[Any],
    LM: NDArray[Any],
    meta: Metadata,
    yinds: Sequence[int] | NDArray[np.int64],
    xinds: Sequence[int] | NDArray[np.int64],
) -> dict[str, NDArray[Any]]:
    """
    Show a z cross section of a nuclear stack and of its 3-D labels.

    source: makeSegmentationCrossSection.m

    With fewer x than y indices the section runs along y (the maximum over the
    columns xinds), otherwise along x (the maximum over the rows yinds). The
    section is contrast-stretched (``imadjust``), overlaid with its labels
    (``visualize_nuclei_v2``), stretched along z by ``zres`` over the in-plane
    resolution (bicubic ``imresize``) and flipped so the top slice is up. The two
    are drawn in a matplotlib figure (MATLAB: subplot_tight).

    Parameters
    ----------
    img : numpy.ndarray
        rows x columns x z nuclear channel stack
    LM : numpy.ndarray
        rows x columns x z label matrix
    meta : Metadata
        xres, yres and zres
    yinds, xinds : sequence of int
        0-based rows and columns

    Returns
    -------
    dict
        'xsection': the stretched section, 'segoverlay': the stretched overlay
        (rows x columns x 3)
    """
    import matplotlib.pyplot as plt

    rows = np.atleast_1d(np.asarray(yinds, dtype=np.int64))
    cols = np.atleast_1d(np.asarray(xinds, dtype=np.int64))
    region = np.ix_(rows, cols, np.arange(img.shape[2]))
    if cols.size < rows.size:
        print("x section")
        res = float(meta.yres or 0)
        im = img[region].max(axis=1).T
        L = LM[region].max(axis=1).T
    else:
        print("y section")
        res = float(meta.xres or 0)
        im = img[region].max(axis=0).T
        L = LM[region].max(axis=0).T

    im = imadjust(im)
    segoverlay, _ = visualize_nuclei_v2(L, im)

    ratio = float(meta.zres or 0) / res
    newsize = [
        int(v) for v in matlabRound(np.array([im.shape[0] * ratio, im.shape[1]]))
    ]
    im = np.flipud(imresize(im, newsize))
    segoverlay = np.flipud(imresize(segoverlay, newsize))

    _, axes = plt.subplots(2, 1, squeeze=False)
    axes[0, 0].imshow(im, cmap="gray")
    axes[0, 0].set_title("Image")
    axes[1, 0].imshow(np.clip(segoverlay, 0, 1))
    axes[1, 0].set_title("With Labels")
    for ax in axes.ravel():
        ax.axis("off")
    return {"xsection": im, "segoverlay": segoverlay}
