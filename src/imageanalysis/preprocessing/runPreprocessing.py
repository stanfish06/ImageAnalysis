from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from imageanalysis.general.Metadata import Metadata
from imageanalysis.preprocessing.batchMIP import batchMIP
from imageanalysis.preprocessing.stitchImageMontages import stitchImageMontages
from imageanalysis.preprocessing.writeZstacks import writeZstacks


def runPreprocessing(
    dataDir: str | Path,
    stitchOptions: Mapping[str, Any],
    MIPoptions: Mapping[str, Any],
    zSliceOptions: Mapping[str, Any],
    makeStitchedImages: bool,
    makeMIPs: bool,
    writeZslices: bool,
    rng: np.random.RandomState | None = None,
) -> None:
    """
    Call the preprocessing steps a user selected and fix posPerCondition in meta.mat.

    Parameters
    ----------
    dataDir : str or pathlib.Path
        folder with the raw files and ``meta.mat``
    stitchOptions : mapping
        options of ``stitchImageMontages``
    MIPoptions, zSliceOptions : mapping
        options of ``batchMIP`` and ``writeZstacks``
    makeStitchedImages, makeMIPs, writeZslices : bool
        steps to run; stitching excludes the other two
    rng : numpy.random.RandomState or None
        passed to ``stitchImageMontages``
    """
    dataDir = Path(dataDir)
    if makeStitchedImages and (writeZslices or makeMIPs):
        raise ValueError("if doing stitching, set writeZslices and makeMIPs to false")

    if makeMIPs:
        outputdir = dataDir / "MIP"
        outputdir.mkdir(exist_ok=True)
        batchMIP(inputdir=dataDir, outputdir=outputdir, opts=MIPoptions)

    if makeStitchedImages:
        stitchImageMontages(dataDir=dataDir, opts=stitchOptions, rng=rng)

    if writeZslices:
        writeZstacks(dataDir=dataDir, opts=zSliceOptions)

    # handle positions per condition based on meta.nPositions set in the above blocks
    # and meta.nWells determined from the condition list
    meta = Metadata.load(filename=dataDir / "meta.mat")
    nPositions = meta.nPositions or 0
    if meta.posPerCondition is None or np.size(meta.posPerCondition) == 0:
        # automatically determine the number of positions per condition assuming it
        # is the same for each condition
        meta.posPerCondition = np.full(meta.nWells, nPositions / meta.nWells)
    elif np.size(meta.posPerCondition) == 1:
        meta.posPerCondition = np.full(
            meta.nWells, np.asarray(meta.posPerCondition).ravel()[0]
        )
    # if manually set as an array of length > 1, don't modify

    posPerCondition = np.asarray(meta.posPerCondition, dtype=np.float64).ravel()
    if (
        np.any(np.floor(posPerCondition) != posPerCondition)
        or posPerCondition.sum() != nPositions
        or posPerCondition.size != meta.nWells
    ):
        raise ValueError("posPerCondition is not set correctly")
    meta.posPerCondition = posPerCondition.astype(np.int64)
    meta.save(filename=dataDir / "meta.mat")
