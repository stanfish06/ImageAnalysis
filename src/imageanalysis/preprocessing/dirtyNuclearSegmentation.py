from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.measure import label

from ..general.shared import (
    bwareaopen,
    bwdist,
    fspecial,
    imfilter,
    imimposemin,
    imregionalmax,
    mat2gray,
    matlabRound,
    strel,
    watershed,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


def dirtyNuclearSegmentation(
    im: NDArray[Any], opts: Mapping[str, Any]
) -> NDArray[np.bool_]:
    """
    Split a nuclear mask into nuclei by a seeded watershed.

    Seeds are the regional maxima of the Gaussian-blurred image. The watershed runs
    on the sum of the normalized distance to the seeds and the complemented,
    normalized distance to the mask background, then holes are filled, small and
    unusually large objects removed, and the result opened with a radius-2 disk.

    Parameters
    ----------
    im : numpy.ndarray
        2-D nuclear image
    opts : mapping
        fields:

        - mask: binary nuclear mask, required
        - s: Gaussian filter scale in pixels, default 5 (kernel size 10*s)
        - areacutoff: remove objects smaller than this (pixels), default s^2
        - toobigNstd: remove objects larger than mean + toobigNstd * std of the
          areas, default 2; None, empty or NaN skips the step
        - normalizedthresh, absolutethresh: unused; MATLAB only reads them for
          its commented-out thresholding branch

    Returns
    -------
    numpy.ndarray
        binary nuclear segmentation
    """
    if "s" in opts:
        s = opts["s"]
    else:
        s = 5
        warnings.warn("filter scale was not provided, using default", stacklevel=2)
    if "normalizedthresh" not in opts:
        warnings.warn(
            "normalized threshold was not provided, using default", stacklevel=2
        )
    # MATLAB computes a graythresh default here but never uses it, so the port
    # only warns
    if "absolutethresh" not in opts:
        warnings.warn(
            "absolute threshold was not provided, using default", stacklevel=2
        )
    if "areacutoff" in opts:
        areacutoff = opts["areacutoff"]
    else:
        areacutoff = s**2
        warnings.warn("area cutoff was not provided, using default", stacklevel=2)
    toobigNstd = opts.get("toobigNstd", 2)
    if "mask" not in opts:
        raise ValueError("please provide opts.mask")
    mask = np.asarray(opts["mask"]) != 0

    # produce seeds
    imblurry = imfilter(A=im, h=fspecial(type="gaussian", hsize=10 * s, sigma=s))
    seeds = imregionalmax(I=imblurry)

    # watershed
    D = bwdist(BW=~mask)
    # imcomplement of a double image is 1 - x
    Dc = 1 - mat2gray(A=D)
    Ds = mat2gray(A=bwdist(BW=seeds))
    V = imimposemin(I=Ds + Dc, BW=seeds)
    L = watershed(A=V)
    L[~mask] = 0

    # fill holes in nuclei: background not 4-connected to the border, as
    # imfill(BW, 'holes')
    nucseg = cast("NDArray[np.bool_]", ndi.binary_fill_holes(L > 0))
    # remove smallest nuclei (probably junk)
    nucseg = bwareaopen(BW=nucseg, P=areacutoff)

    # remove largest nuclei (probably segmentation error)
    if toobigNstd is not None and np.size(toobigNstd) > 0 and not np.isnan(toobigNstd):
        labels = cast("NDArray[np.int64]", label(nucseg, connectivity=2))
        area = np.bincount(labels.ravel())[1:].astype(np.float64)
        # MATLAB std of a single value is 0; an empty mask gives NaN and bwareaopen
        # raises, as MATLAB errors
        std = float(np.std(area, ddof=1)) if area.size > 1 else 0.0
        Acutoff = float(matlabRound(np.array(np.mean(area) + toobigNstd * std)))
        print(f"A cutoff: {Acutoff:.0f}")
        nucseg[bwareaopen(BW=nucseg, P=Acutoff)] = False

    # imopen: erosion then dilation, each padded as MATLAB pads it (D7)
    se = strel(shape="disk", r=2)
    return cast(
        "NDArray[np.bool_]",
        ndi.binary_dilation(
            ndi.binary_erosion(nucseg, structure=se, border_value=1),
            structure=se,
            border_value=0,
        ),
    )
