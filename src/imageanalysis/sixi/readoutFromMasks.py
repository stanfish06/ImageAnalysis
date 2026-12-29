from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabRound, median, nanmean

if TYPE_CHECKING:
    from collections.abc import Sequence

    from imageanalysis.sixi.makeNucCytMasks import NucCytMasks

_NUCSTAT_FIELDS = ("nucOrientation", "nucMajorAxis", "nucMinorAxis", "nucCircularity")
# a background mask smaller than this fraction of the image leaves the background NaN
_MIN_BG_FRACTION = 1 / 100


def readoutFromMasks(
    imgs: Sequence[NDArray[Any]],
    masks: NucCytMasks,
    opts: dict[str, Any] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """
    Read out nuclear and cytoplasmic levels of every channel from 2-D masks.

    Each nucleus is read in the slice where most of its pixels are brightest in
    the nuclear channel (median or mode of the maximum projection index). The
    background of a channel is the mean in the background mask, averaged over the
    slices of the nuclei weighted by their pixel counts; without a background
    mask it is the minimum nonzero value of the median slice.

    Deviations from MATLAB:

    - the junk mask sets junk pixels to NaN in a double copy of the images, as
      MATLAB's comment intends; MATLAB assigns NaN into integer images, which
      stores 0 (docs/issues.md)
    - with useMIP, a junk mask of several slices is reduced to its maximum
      projection; MATLAB indexes the 2-D projection with the 3-D mask and errors
      (docs/issues.md)
    - the cytoplasmic masks MATLAB builds for useMIP are never used, so they are
      not built

    Parameters
    ----------
    imgs : sequence of numpy.ndarray
        one rows x columns x z stack per channel
    masks : NucCytMasks
        masks of the 2-D segmentation (``makeNucCytMasks``)
    opts : dict, optional
        'nucChannel' (0): 0-based channel that sets the slice of each nucleus;
        'cytoplasmicLevels' (False): read cytoplasmic levels and N:C ratios;
        'zmethod' ('median'): 'median' or 'mode' of the slice index;
        'readoutmethod' ('mean'): 'mean' or 'median' of the pixel values;
        'useMIP' (False): read from the maximum projections;
        'junkmask': 2-D or per-slice mask, or a list with one per channel

    Returns
    -------
    dict
        cellData fields: 'cytLevel', 'NCratio', 'nucLevel' (ncells x nchannels,
        0 where not read), 'nucZ' (0-based slice), 'background' (nchannels),
        'XY', 'nucArea' and the nuclear shape fields of masks.nucstats
    """
    opts = dict(opts or {})
    nucChannel = int(opts.get("nucChannel", 0))
    cytoplasmicLevels = bool(opts.get("cytoplasmicLevels", False))
    zmethod = opts.get("zmethod", "median")
    readoutmethod = opts.get("readoutmethod", "mean")
    useMIP = bool(opts.get("useMIP", False))

    stacks = [np.asarray(img) for img in imgs]
    stacks = [img[:, :, None] if img.ndim == 2 else img for img in stacks]
    m, n = stacks[0].shape[:2]
    nchannels = len(stacks)
    ncells = len(masks.nucmask)
    nz = stacks[0].shape[2]

    if useMIP:
        stacks = [img.max(axis=2, keepdims=True) for img in stacks]

    # optionally pass segmentation of junk in one or more channels
    # incorporate this into masks in the future?
    junkmask = opts.get("junkmask")
    if junkmask is not None and (
        len(junkmask) > 0 if isinstance(junkmask, list) else np.size(junkmask) > 0
    ):
        # if there is only one junk mask for all channels instead of a separate
        # one in each entry of a list, apply that mask to all channels
        jms = list(junkmask) if isinstance(junkmask, list) else [junkmask] * nchannels
        # for each channel, replace image values with NaN inside the junk mask,
        # and ignore NaN values when extracting image data later
        for ii in range(nchannels):
            if jms[ii] is None or np.size(jms[ii]) == 0:
                continue
            jm = np.asarray(jms[ii]) == 1
            if jm.ndim == 2:
                jm = jm[:, :, None]
            if useMIP:
                # fix: MATLAB indexes the projection with the per-slice mask
                jm = jm.any(axis=2, keepdims=True)
            elif jm.shape[2] == 1 and nz > 1:
                # if mip was segmented for junk, apply the same mask to all
                # slices, otherwise could segment junk across z and keep that info
                jm = np.repeat(jm, nz, axis=2)
            # fix: NaN needs a floating image; MATLAB stores 0 in integer images
            stacks[ii] = stacks[ii].astype(np.float64)
            stacks[ii][jm] = np.nan

    nucim = stacks[nucChannel]
    # calculate MIPidx, 1-based as MATLAB's so medians round the same; max skips
    # NaN and takes the first slice when all are NaN
    MIPidx = np.argmax(np.where(np.isnan(nucim), -np.inf, nucim), axis=2) + 1
    MIPflat = MIPidx.ravel(order="F")

    cellData: dict[str, Any] = {
        "cytLevel": np.zeros((ncells, nchannels), dtype=np.float64),
        "NCratio": np.zeros((ncells, nchannels), dtype=np.float64),
        "nucLevel": np.zeros((ncells, nchannels), dtype=np.float64),
        "nucZ": np.zeros(ncells, dtype=np.float64),
        "background": np.zeros(nchannels, dtype=np.float64),
    }

    # nuclear geometry
    cellData["XY"] = np.asarray(masks.XY, dtype=np.float64).reshape(-1, 2)
    cellData["nucArea"] = np.array(
        [idx.size for idx in masks.nucmask], dtype=np.float64
    )
    for name in _NUCSTAT_FIELDS:
        cellData[name] = np.array(
            [stats[name] for stats in masks.nucstats], dtype=np.float64
        )

    nucmask = np.zeros(m * n, dtype=np.bool_)
    if ncells > 0:
        nucmask[np.concatenate(masks.nucmask)] = True
    bgmask = np.asarray(masks.bgmask) != 0 if np.size(masks.bgmask) > 0 else None

    # for background subtraction, median/mode z-plane
    vals = MIPflat[nucmask]
    zmed = _zindex(vals, zmethod)

    # read out nuclear and cytoplasmic levels
    if ncells > 0:
        for cii in range(nchannels):
            imc = stacks[cii]
            imcflat = imc.ravel(order="F")

            # current low-tech background subtraction:
            # mean value of segmented empty space in the image
            # or otherwise just min of image
            if bgmask is not None:
                # if the background area is too small to be
                # reliable (< ~1% of total area), then leave as NaN
                imcZmed = imc[:, :, zmed - 1]
                # dont use black buffer regions around the image for
                # background estimation; as in MATLAB the mask stays restricted
                # for the next channels
                bgmask = bgmask & (imcZmed > 0)
                if np.sum(bgmask) > bgmask.size * _MIN_BG_FRACTION:
                    # use weighted average over z slices for background estimation
                    indices = np.unique(vals)
                    npoints = vals.size
                    bg_est = 0.0
                    for ind in indices:
                        imcZ = imc[:, :, ind - 1]
                        weight = np.sum(vals == ind) / npoints
                        bg_est = bg_est + weight * nanmean(
                            imcZ.ravel(order="F")[bgmask.ravel(order="F")]
                        )
                    cellData["background"][cii] = bg_est
                else:
                    # not a good solution -> better to use previous info
                    # could handle that but it is easier to do outside of this
                    # function
                    cellData["background"][cii] = np.nan
            else:
                imcZmed = imc[:, :, zmed - 1]
                cellData["background"][cii] = np.min(imcZmed[imcZmed > 0])

            for cellidx in range(ncells):
                nucPixIdx = masks.nucmask[cellidx]
                zi = _zindex(MIPflat[nucPixIdx], zmethod)

                nucPixIdx = (zi - 1) * m * n + nucPixIdx
                cellData["nucLevel"][cellidx, cii] = _readout(
                    imcflat[nucPixIdx], readoutmethod
                )
                cellData["nucZ"][cellidx] = zi - 1

                if cytoplasmicLevels:
                    if len(masks.cytmask) == nz:
                        cytPixIdx = masks.cytmask[zi - 1][cellidx]
                    elif len(masks.cytmask) == 1:
                        cytPixIdx = masks.cytmask[0][cellidx]
                    else:
                        raise ValueError(
                            "cytmask z size does not match number of z slices"
                        )
                    cytPixIdx = (zi - 1) * m * n + cytPixIdx

                    cellData["cytLevel"][cellidx, cii] = _readout(
                        imcflat[cytPixIdx], readoutmethod
                    )

                    C = cellData["cytLevel"][cellidx, cii]
                    N = cellData["nucLevel"][cellidx, cii]
                    bg = cellData["background"][cii]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        cellData["NCratio"][cellidx, cii] = (N - bg) / (C - bg)
    else:
        warnings.warn("------------ NO CELLS ------------", UserWarning, stacklevel=2)

    return cellData


def _zindex(vals: NDArray[np.int64], zmethod: str) -> int:
    """1-based slice of a nucleus: rounded median or mode of its MIP indices."""
    if vals.size == 0:
        # MATLAB's median of no pixels is NaN; only reached without cells
        return 1
    match zmethod:
        case "median":
            return int(matlabRound(np.array(median(vals.astype(np.float64)))))
        case "mode":
            # smallest of the most frequent values, as MATLAB's mode
            values, counts = np.unique(vals, return_counts=True)
            return int(values[np.argmax(counts)])
        case _:
            raise ValueError(f"unknown zmethod {zmethod!r}")


def _readout(values: NDArray[Any], readoutmethod: str) -> float:
    """Mean or median of pixel values, ignoring NaN; integers keep MATLAB's median."""
    match readoutmethod:
        case "mean":
            return nanmean(values)
        case "median":
            return float(median(values, omitnan=True))
        case _:
            raise ValueError(f"unknown readoutmethod {readoutmethod!r}")
