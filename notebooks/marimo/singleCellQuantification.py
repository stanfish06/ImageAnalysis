import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Single-cell quantification (micropatterns)

    Python version of `template scripts/singleCellQuantification.m`: read out the nuclear and cytoplasmic levels of every cell in every channel of each imaging round of micropatterned colonies, with the chromatic aberration correction of the Dragonfly 40x objective, then export all cells to a CSV file.

    Input in `baseDir` (each round folder in `dirs`): `meta.mat`, the image stacks, and per position `<prefix>_masks.mat` from the `combineSegmentations` notebook.

    Output: `positions.mat` (Colony objects), `meta_combined.mat` and `<name>datamatrix.csv`. `stats.pkl` holds the `cellStats` object (MATLAB writes `stats.mat`; the port has no `.mat` writer for it). Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    import pickle
    from copy import copy
    from pathlib import Path

    import numpy as np

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general import Position
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.templatescripts import (
        colonyCenter,
        dataMatrix,
        dataMatrixName,
        loadMasks,
        maskPrefix,
        quantifyPosition,
    )

    # experiment folder
    baseDir = Path("/path/to/experiment")
    # folders of the imaging rounds in baseDir, "" for baseDir itself
    dirs = [""]
    dataDirs = [baseDir / d for d in dirs]
    nrounds = len(dataDirs)
    r1 = 0  # first round; should be 0 in general

    # load metadata from each round
    metas = [Metadata.load(filename=d / "meta.mat") for d in dataDirs]
    channelLabel = [m.channelLabel for m in metas]
    npos = metas[r1].nPositions
    return (
        Metadata,
        Position,
        baseDir,
        cellStats,
        channelLabel,
        colonyCenter,
        copy,
        dataDirs,
        dataMatrix,
        dataMatrixName,
        dirs,
        loadMasks,
        maskPrefix,
        metas,
        np,
        npos,
        nrounds,
        pickle,
        quantifyPosition,
        r1,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)


@app.cell
def _(dataDirs, metas, np, nrounds, r1):
    # define imageType as micropatterned "MP" or "disordered"
    imageType = "MP"
    # radii of micropatterns in micron for each condition (ignored if not "MP")
    radii = [700 / 2] * metas[r1].nWells
    # alignment of each round to the first (None for the first round), e.g.
    # RoundAlignment(shiftyx=(dy, dx), shiftz=0.0, scalez=1.0, nz1=metas[r1].nZslices)
    alignments = [None] * nrounds
    # segment images in the first directory
    segDir = dataDirs[r1]

    # workaround to fix positions per condition to format for multiple different counts
    if np.size(metas[r1].posPerCondition) == 1:
        metas[r1].posPerCondition = np.repeat(
            np.atleast_1d(metas[r1].posPerCondition), metas[r1].nWells
        )
    return alignments, imageType, radii, segDir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load masks
    """)


@app.cell
def _(loadMasks, maskPrefix, metas, npos, r1, segDir):
    print("loading nuclear and cytoplasmic masks")
    masks = []
    for _pidx in range(npos):
        _prefix = maskPrefix(meta=metas[r1], pidx=_pidx, segDir=segDir)
        masks.append(loadMasks(filename=segDir / f"{_prefix}_masks.mat"))
    return (masks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read out intensities per colony, round and channel
    """)


@app.cell
def _(
    Position,
    alignments,
    baseDir,
    cellStats,
    channelLabel,
    copy,
    dataDirs,
    imageType,
    masks,
    metas,
    npos,
    pickle,
    quantifyPosition,
    r1,
    radii,
    segDir,
):
    positions = []
    for _pidx in range(npos):
        print(f"colony {_pidx + 1} of {npos}")
        positions.append(
            quantifyPosition(
                metas=metas,
                pidx=_pidx,
                dataDirs=dataDirs,
                segDir=segDir,
                timeMasks=[masks[_pidx]],
                imageType=imageType,
                radii=radii,
                alignments=alignments,
                chromaticAberration=True,
            )
        )

    meta = copy(metas[r1])
    meta.channelLabel = [label for labels in channelLabel for label in labels]

    Position.save(filename=baseDir / "positions.mat", positions=positions)
    meta.save(filename=baseDir / "meta_combined.mat")

    # make cellStats; markerChannels are 0-based nucLevel columns
    stats = cellStats.from_positions(
        allPositions=positions,
        meta=meta,
        markerChannels=positions[0].dataChannels.tolist(),
    )
    # MATLAB saves stats.mat; the cellStats port has no .mat writer
    with open(baseDir / "stats.pkl", "wb") as _f:
        pickle.dump(stats, _f)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Collect colony data and export it to a CSV file

    Reads the saved positions, so this part also runs on its own once the readout is done.
    """)


@app.cell
def _(
    Metadata,
    Position,
    baseDir,
    colonyCenter,
    dataMatrix,
    dataMatrixName,
    dirs,
    np,
    npos,
):
    savedPositions = Position.load(filename=baseDir / "positions.mat")
    savedMeta = Metadata.load(filename=baseDir / "meta_combined.mat")

    # radius of the colony in microns
    radiusMicron = 350

    # 0-based colony indices for which to save data
    pidxs = list(range(npos))

    # all channel names; choose 0-based channels for which to save data
    channelLabels = savedMeta.channelLabel
    chans = list(range(len(channelLabels)))

    # find colony centers
    cms = np.vstack(
        [
            colonyCenter(
                position=savedPositions[_pidx],
                radiusMicron=radiusMicron,
                xres=savedMeta.xres,
            )
            for _pidx in range(npos)
        ]
    )

    # filename to which to save the csv
    savename = dataMatrixName(dirs)

    A = dataMatrix(
        positions=savedPositions, meta=savedMeta, pidxs=pidxs, chans=chans, centers=cms
    )
    A.to_csv(baseDir / savename, index=False, na_rep="NaN", float_format="%.15g")


if __name__ == "__main__":
    app.run()
