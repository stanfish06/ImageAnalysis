from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import stretchlim

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def mipOf(img: NDArray[Any]) -> NDArray[Any]:
    """
    Maximum over z of a readStack image, rows x columns x channels.

    MATLAB's ``max(img,[],4)`` of a single time point; the trailing singleton time
    dimension MATLAB drops is removed.
    """
    mip = np.asarray(img).max(axis=3)
    if mip.ndim == 4 and mip.shape[3] == 1:
        mip = mip[:, :, :, 0]
    return mip


def getIntensityLimits(
    images: Sequence[Sequence[Sequence[NDArray[Any] | None] | None]],
    experimentMeta: Mapping[str, Any],
    tol: float | Sequence[float] | NDArray[Any],
) -> list[NDArray[np.float64]]:
    """
    Contrast limits per channel label set, the largest over all images that use it.

    source: getIntensityLimits.m

    Parameters
    ----------
    images : grid of lists of numpy.ndarray
        images[i][j][k]: the k-th readStack image (rows x columns x channels x z) of
        well (i, j); None or an empty list for no image
    experimentMeta : mapping
        'channelLabels' (one list of labels per label set) and 'channelLabelIdx'
        (grid of 0-based label set indices, None for no channels)
    tol : float, sequence of float or numpy.ndarray
        saturated fraction for ``stretchlim``: one for all channels, one per
        channel (1 x C), or low and high per channel (2 x C)

    Returns
    -------
    list of numpy.ndarray
        2 x channels limits (low; high) per label set
    """
    P = experimentMeta
    IlimAll = [
        np.zeros((2, len(labels)), dtype=np.float64) for labels in P["channelLabels"]
    ]
    # MATLAB uses the channel count of the last label set below
    Nchannels = len(P["channelLabels"][-1])
    tolArr = np.atleast_2d(np.asarray(tol, dtype=np.float64))

    for i, row in enumerate(images):
        for j, stacks in enumerate(row):
            for img in stacks or []:
                if img is None or np.size(img) == 0:
                    continue
                li = P["channelLabelIdx"][i][j]
                if li is None:
                    continue
                MIP = mipOf(img)
                if tolArr.size == 1:
                    # limits per channel
                    Ilim = stretchlim(MIP, tolArr.item())
                # specify separate limits for each channel
                elif tolArr.shape[0] == 2 and (tolArr.shape[1] > 1 or Nchannels == 1):
                    # specify upper and lower limits for each channel
                    Ilim = np.stack(
                        [
                            stretchlim(MIP[:, :, ci], tuple(tolArr[:, ci]))
                            for ci in range(tolArr.shape[1])
                        ],
                        axis=1,
                    )
                else:
                    # specify a single limit percentage for each channel
                    flat = tolArr.ravel(order="F")
                    Ilim = np.stack(
                        [
                            stretchlim(MIP[:, :, ci], float(flat[ci]))
                            for ci in range(flat.size)
                        ],
                        axis=1,
                    )
                IlimAll[li] = np.maximum(IlimAll[li], Ilim)
    return IlimAll
