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
    # Single-cell quantification (live)

    Python version of `template scripts/singleCellQuantificationLive.m`: read out the nuclear and cytoplasmic levels of every cell in every channel at every time point of a live experiment.

    Input in `dataDir`: `meta.mat`, the images, and per position and time point `<prefix>_masks.mat` from the `combineSegmentations` notebook.

    Output: `positions.mat`. Not ported: the trackmate CSV export and import (`cellDataToTable` and `parseTrackmateEdges` are not in the MATLAB repository) and tracking with `create_tracks`. Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    from imageanalysis.general import Position
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.templatescripts import loadMasks, maskPrefix, quantifyPosition

    # experiment folder
    dataDir = Path("/path/to/experiment")

    meta = Metadata.load(filename=dataDir / "meta.mat")
    npos = meta.nPositions
    ntime = meta.nTime
    return (
        Position,
        dataDir,
        loadMasks,
        maskPrefix,
        meta,
        npos,
        ntime,
        quantifyPosition,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)


@app.cell
def _(dataDir, meta):
    # define imageType as micropatterned "MP" or "disordered"
    imageType = "disordered"
    # radii of micropatterns in micron for each condition (ignored if not "MP")
    radii = [700 / 2] * meta.nWells

    segDir = dataDir
    return imageType, radii, segDir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read out intensities per position, time point and channel
    """)


@app.cell
def _(
    Position,
    dataDir,
    imageType,
    loadMasks,
    maskPrefix,
    meta,
    npos,
    ntime,
    quantifyPosition,
    radii,
    segDir,
):
    positions = []
    for _pidx in range(npos):
        print(f"position {_pidx + 1} of {npos}")
        _timeMasks = []
        for _ti in range(ntime):
            _prefix = maskPrefix(meta=meta, pidx=_pidx, segDir=segDir, time=_ti)
            _timeMasks.append(loadMasks(filename=segDir / f"{_prefix}_masks.mat"))
        positions.append(
            quantifyPosition(
                metas=[meta],
                pidx=_pidx,
                dataDirs=[dataDir],
                segDir=segDir,
                timeMasks=_timeMasks,
                imageType=imageType,
                radii=radii,
            )
        )

    Position.save(filename=dataDir / "positions.mat", positions=positions)


if __name__ == "__main__":
    app.run()
