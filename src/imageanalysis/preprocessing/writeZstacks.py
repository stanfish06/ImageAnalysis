from __future__ import annotations

import fnmatch
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from imageanalysis.general.Metadata import Metadata
from imageanalysis.preprocessing.parseFilename import parseFilename

# microscope file patterns tried in order when opts has no filepattern
_FILEPATTERNS = ("*FusionStitcher*.ims", "*.ims", "*.nd2", "*.lif", "*.vsi")
# extensions whose series are fields of view; .ims series are downsampled copies
_SERIES_EXTENSIONS = (".nd2", ".lif")


def _listing(dataDir: Path, filepattern: str) -> list[str]:
    """Names of the files in dataDir matching the pattern, sorted as MATLAB's dir."""
    return sorted(
        p.name
        for p in dataDir.iterdir()
        if p.is_file() and fnmatch.fnmatchcase(p.name, filepattern)
    )


def writeZstacks(dataDir: str | Path, opts: Mapping[str, Any]) -> None:
    """
    Write TIFF stacks of the z slices of each file, for segmentation.

    For each file matching the pattern, writes per series, time point and channel a
    stack ``<barefname>[_p%.4d]_w%.4d_t%.4d.tif`` (one uint16 page per z slice);
    the channel and time point in the name are 0-based. The position is the index
    ``parseFilename`` reads from the file name; for .nd2 and .lif files with several
    series and no index in the name it is the 1-based series number, as MATLAB
    writes it. Then sets ``meta.fileNames`` to the files and ``meta.nPositions``
    to the number of series of all of them in ``meta.mat``.

    Parameters
    ----------
    dataDir : str or pathlib.Path
        folder with the raw files and ``meta.mat``
    opts : mapping
        'writeDir' (folder for the stacks, default dataDir), 'filepattern' (glob,
        default the first of ``*FusionStitcher*.ims``, ``*.ims``, ``*.nd2``,
        ``*.lif``, ``*.vsi`` that matches a file), 'nucChannel' (default 0),
        'writeChannels' (more 0-based channels), 'tmax' (time points to write,
        default all)
    """
    import tifffile
    from bioio import BioImage

    dataDir = Path(dataDir)
    if "writeDir" in opts:
        # can specify a separate folder to which to write the z slices if desired
        writeDir = Path(opts["writeDir"])
        writeDir.mkdir(parents=True, exist_ok=True)
    else:
        # by default write the z stacks in the data directory
        writeDir = dataDir

    filepattern = str(opts.get("filepattern") or "")
    if not filepattern:
        # look for files from a list of microscope image file formats
        for filepattern in _FILEPATTERNS:
            if _listing(dataDir, filepattern):
                break
        print(f"writing stacks for files matching pattern {filepattern}")

    nucChannel = int(opts.get("nucChannel", 0))
    tmax = opts.get("tmax")
    if tmax is None or np.size(tmax) == 0:
        tmax = np.inf
    # additional channels for which to write z slices, indexed from 0; always write
    # z slices for the nuclear channel (union sorts, as MATLAB's)
    extra = opts.get("writeChannels")
    writeChannels = sorted(
        {
            nucChannel,
            *(int(c) for c in np.atleast_1d(extra if extra is not None else [])),
        }
    )

    filelist = _listing(dataDir, filepattern)
    nss = [1] * len(filelist)
    for fi, fname in enumerate(filelist):
        ext = Path(fname).suffix
        barefname, pidx = parseFilename(fname=fname, dataDir=dataDir)

        print(f"writing z slices for {fname}")
        tic = time.perf_counter()
        reader = BioImage(dataDir / fname)
        reader.set_scene(0)
        nZslices = reader.dims.Z
        nt = reader.dims.T
        # nd2 and lif files may have multiple fields of view saved as different
        # series of one file; ims files may have multiple series for the same field
        # of view that are downsampled versions of the same data
        ns = len(reader.scenes) if ext in _SERIES_EXTENSIONS else 1
        nss[fi] = ns

        for si in range(ns):
            # MATLAB numbers the series from 1 here (makeMIP_bioformats from 0)
            pid = si + 1 if pidx is None and ns > 1 else pidx
            reader.set_scene(si)
            prefix = barefname if pid is None else f"{barefname}_p{int(pid):04d}"
            for ti in range(int(min(tmax, nt))):
                for ci in writeChannels:
                    stack = np.asarray(reader.get_image_data("ZYX", C=ci, T=ti))
                    # one page per z slice, as MATLAB's imwrite with 'append'
                    tifffile.imwrite(
                        writeDir / f"{prefix}_w{ci:04d}_t{ti:04d}.tif",
                        stack.reshape(nZslices, *stack.shape[-2:]),
                        photometric="minisblack",
                        metadata=None,
                    )
        print(f"Elapsed time is {time.perf_counter() - tic:.6f} seconds.")

    meta = Metadata.load(filename=dataDir / "meta.mat")
    meta.fileNames = list(filelist)
    # sum of the number of series in each file gives the total positions
    meta.nPositions = sum(nss)
    meta.save(filename=dataDir / "meta.mat")
