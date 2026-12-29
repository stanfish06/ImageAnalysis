"""Python port of imageanalysis/preprocessing/batchMIP.m."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from imageanalysis.general.Metadata import Metadata
from imageanalysis.preprocessing.makeMIP_bioformats import makeMIP_bioformats


def batchMIP(
    inputdir: str | Path, outputdir: str | Path, opts: Mapping[str, Any]
) -> None:
    """
    Maximum intensity projections of every file in a folder.

    Lists the files with the extension of ``meta.filenameFormat``, stores them in
    ``meta.fileNames`` and ``meta.nPositions`` (the series count for a single .nd2 or
    .lif file) and saves ``meta.mat``, then runs ``makeMIP_bioformats`` per file and
    channel. The position index is the number after ``_F`` in the file name.

    Parameters
    ----------
    inputdir : str or pathlib.Path
        folder with the raw files and meta.mat
    outputdir : str or pathlib.Path
        folder for the MIPs
    opts : mapping
        'channels' (0-based), 'saveidx' (per channel), 'tmax' (default
        meta.nTime), 'positions' (position indices to process, default all),
        'zrange' (0-based slices, default all)
    """
    from bioio import BioImage

    inputdir = Path(inputdir)
    # read metadata
    meta = Metadata.load(filename=inputdir / "meta.mat")

    # get file list
    extension = (meta.filenameFormat or "")[-4:]
    files = sorted(p.name for p in inputdir.iterdir() if p.name.endswith(extension))

    meta.fileNames = list(files)
    nfiles = len(files)
    if nfiles == 1 and extension in (".nd2", ".lif"):
        meta.nPositions = len(BioImage(inputdir / files[0]).scenes)
        meta.fileNames = files * meta.nPositions
    else:
        meta.nPositions = nfiles
    meta.save(filename=inputdir / "meta.mat")

    tmax = opts.get("tmax")
    if tmax is None or np.size(tmax) == 0:
        tmax = meta.nTime
    positions = list(np.atleast_1d(opts.get("positions", [])))
    zrange = opts.get("zrange")
    channels = list(np.atleast_1d(opts["channels"]))
    saveidx = list(np.atleast_1d(opts["saveidx"]))

    for filename in files:
        # split on _F<number> and the extension; F for any letter
        delimiter = re.compile(r"_F[0-9][0-9]*|" + re.escape(extension))
        match = delimiter.search(filename)
        barefname = filename[: match.start()] if match else filename
        # the extension as first match has no position (MATLAB's str2num gives [])
        digits = match.group()[2:] if match else ""
        pi = int(digits) if digits.isdigit() else None

        if len(positions) == 0 or pi in positions:
            for ci, channel in enumerate(channels):
                print(f"processing position {pi}, channel {channel}")
                makeMIP_bioformats(
                    filename=inputdir / filename,
                    barefname=barefname,
                    position=pi,
                    channel=int(channel),
                    outputdir=outputdir,
                    saveidx=bool(saveidx[ci]),
                    tmax=None if tmax is None else int(tmax),
                    zrange=None
                    if zrange is None or np.size(zrange) == 0
                    else list(zrange),
                )
