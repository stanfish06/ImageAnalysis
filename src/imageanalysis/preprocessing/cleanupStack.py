"""Python port of imageanalysis/preprocessing/cleanupStack.m."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tifffile

from imageanalysis.general.readStack import readStack
from imageanalysis.general.shared import imopen, matlabCast, medfilt2, strel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

# radius of the disk whose opening is the background of a slice
_BGDISK = 50
# channels MATLAB loops over
_NCHANNELS = 4


def _squeezeZ(img: NDArray[np.uint16]) -> NDArray[np.uint16]:
    """Y x X x Z x T as the Y x X x slices MATLAB's squeeze gives: T if Z is 1."""
    return img[:, :, 0, :] if img.shape[2] == 1 else img[:, :, :, 0]


def cleanupStack(
    dataDir: str | Path,
    filename: str,
    zcorrection: bool = False,
    zcorrfactor: Sequence[float] | None = None,
    mediansize: Sequence[int] = (5, 5),
) -> None:
    """
    Background subtraction, intensity correction and median filter per z-slice.

    Reads channels 0-3 of a stack and writes to ``dataDir/filtered`` the filtered
    slices (multipage TIFF) and their MIP. Each slice loses its background, the
    opening with a disk of radius 50; with ``zcorrection`` slice z (0-based) is
    multiplied by ``zcorrfactor[channel] ** z``; then a median filter of size
    ``mediansize``.

    File routes, by name:

    - ``stitched_<p>_...`` or ``FFstitched_<p>_...``: one self-stitched file per
      channel, ``<prefix>_<p>_w%.4d_t0000.tif``; output
      ``<prefix>_filtered_<p>_w%.4d_t0000.tif`` and
      ``<prefix>_filtered_MIP_<p>_w%.4d_t0000.tif``
    - ``.nd2`` and ``.ims`` (without ``_FusionStitcher``): one Bio-Formats file
      with all channels; output ``<prefix>_filtered_w%.4d_t0000.tif`` and
      ``<prefix>_filtered_MIP_w%.4d.tif``

    Missing files and, for Bio-Formats files, channels past the file's last warn and
    are skipped. Bio-Formats reads the pages of a plain multipage TIFF as time
    points; MATLAB's ``squeeze`` makes them the slices, and so does this port. Of a
    stack with several slices and time points, the first time point is filtered.

    Deviations from MATLAB: names shorter than 10 characters work (MATLAB indexes
    ``filename(1:10)``) and a Bio-Formats file with fewer than 4 channels is filtered
    (MATLAB errors); see docs/issues.md. Other names raise ``ValueError`` (MATLAB
    errors on the undefined file format).

    Parameters
    ----------
    dataDir : str or pathlib.Path
        folder of the stack; output goes to its subfolder ``filtered``
    filename : str
        file name, of channel 0 for self-stitched files
    zcorrection : bool
        scale slice intensities along z
    zcorrfactor : sequence of float, optional
        factor per channel, default 1.05 for each
    mediansize : sequence of int
        median filter size [m n], default [5 5]
    """
    dataDir = Path(dataDir)
    # piece for filenames from micropatternPieVis
    path = Path(filename)
    barename, ext = path.stem, path.suffix

    # self stitched files start with stitched
    if filename.startswith(("stitched", "FFstitched")):
        s = filename.split("_")
        prefix = s[0]
        postfix = s[1] + "_w{:04d}_t0000.tif"
        fnameFormat = prefix + "_" + postfix
        cleanfnameFormat = prefix + "_filtered_" + postfix
        cleanMIPfnameFormat = prefix + "_filtered_MIP_" + postfix
        bioformats_flag = False
    elif ext == ".nd2":
        prefix = barename
        cleanfnameFormat = prefix + "_filtered_w{:04d}_t0000.tif"
        cleanMIPfnameFormat = prefix + "_filtered_MIP_w{:04d}.tif"
        bioformats_flag = True
        fnameFormat = ""
    elif ext == ".ims":
        prefix = "".join(re.split(r"_FusionStitcher|\.ims", filename))
        cleanfnameFormat = prefix + "_filtered_w{:04d}_t0000.tif"
        cleanMIPfnameFormat = prefix + "_filtered_MIP_w{:04d}.tif"
        bioformats_flag = True
        fnameFormat = ""
    else:
        raise ValueError(f"{filename}: not a self-stitched, .nd2 or .ims file")

    # make directory for output
    (dataDir / "filtered").mkdir(parents=True, exist_ok=True)

    if zcorrfactor is None:
        zcorrfactor = [1.05] * _NCHANNELS
    se = strel("disk", _BGDISK)

    stack: NDArray[np.uint16] | None = None
    for channelIdx in range(_NCHANNELS):
        fullfname = dataDir / (
            filename if bioformats_flag else fnameFormat.format(channelIdx)
        )
        if not fullfname.exists():
            warnings.warn(f"{fullfname} does not exist", UserWarning, stacklevel=2)
            continue

        if bioformats_flag:
            # MATLAB reads the file again per channel; it is read once here
            stack = readStack(fullfname=fullfname) if stack is None else stack
            if channelIdx >= stack.shape[2]:
                # MATLAB: index error
                warnings.warn(
                    f"{fullfname} has no channel {channelIdx}",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            img = _squeezeZ(stack[:, :, channelIdx])
        else:
            img = _squeezeZ(readStack(fullfname=fullfname)[:, :, 0])

        medstack = np.zeros_like(img)
        for zidx in range(img.shape[2]):
            # bg subtraction; the opening is at most the slice, so no saturation
            slice_ = img[:, :, zidx]
            slicebg = imopen(slice_, se)
            slicebgsub = slice_ - slicebg

            # correct intensity
            if zcorrection:
                factor = zcorrfactor[channelIdx] ** zidx
                slicebgsub = matlabCast(
                    x=slicebgsub.astype(np.float64) * factor, dtype=slicebgsub.dtype
                )

            medstack[:, :, zidx] = medfilt2(slicebgsub, mediansize)

        # one page per slice, as MATLAB's imwrite with WriteMode append
        tifffile.imwrite(
            dataDir / "filtered" / cleanfnameFormat.format(channelIdx),
            np.moveaxis(medstack, 2, 0),
            photometric="minisblack",
            metadata=None,
        )
        medMIP = medstack.max(axis=2)
        tifffile.imwrite(
            dataDir / "filtered" / cleanMIPfnameFormat.format(channelIdx),
            medMIP,
            photometric="minisblack",
            metadata=None,
        )
