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
    # Single-cell quantification (2-D segmentation)

    Python version of `template scripts/singleCellQuantification2D.m`: make nuclear and cytoplasmic masks from 2-D (MIP) segmentations, read out the levels of every cell in every channel of each imaging round with `readoutFromMasks`, then link the fixed cells to a live experiment and give the live histories the fixed levels as fate markers.

    Input in `baseDir` (each round folder in `dirs`): `meta.mat`, the image stacks, and per position `MIP/<prefix>_FinalSegmentation.tif` (nuclei labeled 1). Live data in `../live/` as for the fixed notebook.

    Output: `positions.mat` and `meta_combined.mat`. Rounds after the first need a `RoundAlignment` to the first round.

    Not ported: `histories2mats` and the correlation plot after it (they need `cleanHistory_v2.m`, which is not in the MATLAB repository). Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    import pickle
    from copy import copy
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile
    from scipy.io import loadmat

    from imageanalysis.general import LineageTrace, Position
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.sixi import makeNucCytMasks
    from imageanalysis.templatescripts import (
        fateHistories,
        maskPrefix,
        quantifyPosition2D,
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
    nucChannel = metas[r1].nucChannel
    return (
        LineageTrace,
        Metadata,
        Position,
        baseDir,
        channelLabel,
        copy,
        dataDirs,
        fateHistories,
        loadmat,
        makeNucCytMasks,
        maskPrefix,
        metas,
        np,
        npos,
        nrounds,
        nucChannel,
        pickle,
        plt,
        quantifyPosition2D,
        r1,
        tifffile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)


@app.cell
def _(dataDirs, metas, nrounds, nucChannel, r1):
    # define imageType as micropatterned "MP" or "disordered"
    imageType = "disordered"
    # radii of micropatterns in micron for each condition (ignored if not "MP")
    radii = [700 / 2] * metas[r1].nWells
    # alignment of each round to the first (None for the first round), e.g.
    # RoundAlignment(shiftyx=(dy, dx), shiftz=0.0, scalez=1.0, nz1=metas[r1].nZslices)
    alignments = [None] * nrounds
    # segment images in the first directory
    segDir = dataDirs[r1] / "MIP"

    # options for the nuclear and cytoplasmic masks and the readout
    opts = {
        "cytoplasmicLevels": False,
        "cytoSize": 6,
        "cytoMargin": 6,
        "nucShrinkage": 1,
        "bgMargin": 0,
        "nucChannel": nucChannel,
        "junkmask": None,
    }
    return alignments, imageType, opts, radii, segDir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Make masks from the 2-D segmentations
    """)


@app.cell
def _(makeNucCytMasks, maskPrefix, metas, npos, opts, r1, segDir, tifffile):
    print("loading nuclear and cytoplasmic masks")
    masks = []
    for _pidx in range(npos):
        _prefix = maskPrefix(meta=metas[r1], pidx=_pidx, segDir=segDir)
        _seg = tifffile.imread(segDir / f"{_prefix}_FinalSegmentation.tif") == 1
        masks.append(makeNucCytMasks(_seg, None, opts))
    return (masks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read out intensities per position, round and channel
    """)


@app.cell
def _(
    Position,
    alignments,
    baseDir,
    channelLabel,
    copy,
    dataDirs,
    imageType,
    masks,
    metas,
    npos,
    opts,
    quantifyPosition2D,
    r1,
    radii,
    segDir,
):
    positions = []
    for _pidx in range(npos):
        print(f"colony {_pidx + 1} of {npos}")
        positions.append(
            quantifyPosition2D(
                metas=metas,
                pidx=_pidx,
                dataDirs=dataDirs,
                segDir=segDir,
                masks=masks[_pidx],
                opts=opts,
                imageType=imageType,
                radii=radii,
                alignments=alignments,
            )
        )

    meta = copy(metas[r1])
    meta.channelLabel = [label for labels in channelLabel for label in labels]

    Position.save(filename=baseDir / "positions.mat", positions=positions)
    meta.save(filename=baseDir / "meta_combined.mat")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load live and fixed data
    """)


@app.cell
def _(Metadata, Position, baseDir):
    # path to the live data folder: here the fixed data and live data are in the same
    # parent directory and the folder containing live data is named "live"
    liveDir = baseDir.parent / "live"
    fixedDir = baseDir

    liveMeta = Metadata.load(filename=liveDir / "meta.mat")
    livePos = Position.load(filename=liveDir / "positions.mat")

    fixedMeta = Metadata.load(filename=fixedDir / "meta_combined.mat")
    fixedPos = Position.load(filename=fixedDir / "positions.mat")
    return fixedDir, fixedMeta, fixedPos, liveDir, liveMeta, livePos


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Map live to fixed

    Links each fixed cell to a cell in the last live frame. MATLAB saves the LineageTrace to `lt.mat`; this notebook saves the histories it builds to `histories.pkl`.
    """)


@app.cell
def _(
    LineageTrace,
    fixedDir,
    fixedMeta,
    fixedPos,
    liveDir,
    liveMeta,
    livePos,
    npos,
):
    lt = LineageTrace.from_positions(
        live_position=livePos,
        fixed_position=fixedPos,
        liveDir=liveDir,
        fixedDir=fixedDir,
        liveMeta=liveMeta,
        fixedMeta=fixedMeta,
    )

    # 0-based position indices for which to link live to fixed data
    positionIdx = list(range(npos))
    # maximum distance to link a nucleus in the live data to one in the fixed data, pixels
    maxDist = 18
    lt.mapPoints(
        max_distance=maxDist, positionIdx=positionIdx, alignmentMethod="automatic"
    )
    return lt, positionIdx


@app.cell
def _(lt, plt, positionIdx):
    # for each position for which linking was done, check the links by eye
    for _pidx in positionIdx:
        plt.figure(figsize=(6, 6))
        lt.checkAlignment(pidx=_pidx)
        plt.title(f"Position {_pidx}")
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Assign fate markers to the tracked histories
    """)


@app.cell
def _(fateHistories, fixedDir, liveDir, loadmat, lt, np, npos, pickle):
    # verified tracks per position; read without simplify_cells, which unwraps one position
    verified = loadmat(liveDir / "validatedTracking.mat")["verified"].ravel()

    # fields of cellData for which to build histories of live cell data
    fields = [
        "XY",
        "NCratio",
        "nucLevel",
        "cytLevel",
        "nucArea",
        "nucZ",
        "nucMajorAxis",
        "nucMinorAxis",
    ]
    # only keep histories of cells tracked all the way back to the first time point
    fromStart = True

    hists = []
    for _pidx in range(npos):
        hists.append(
            fateHistories(
                lt=lt,
                pidx=_pidx,
                fields=fields,
                verified=np.asarray(verified[_pidx], dtype=np.bool_).ravel(),
                fromStart=fromStart,
            )
        )

    with open(fixedDir / "histories.pkl", "wb") as _f:
        pickle.dump(hists, _f)


if __name__ == "__main__":
    app.run()
