import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(r"""
    # Make MIPs

    Python version of `template scripts/makeMIP.m`: maximum intensity projections of every raw file in `dataDir`, then stitched previews of each montage.

    Input in `dataDir`: one raw file per position (`<name>_F00.ims`, ...), or a single `.nd2`/`.lif` file with one scene per position.

    Output:
    - `meta.mat`
    - `MIP/<name>_MIP_p%.4d_w%.4d.tif` per position and channel, one page per time point, and `MIP/<name>_MIPidx_...` (1-based z index of the maximum) for the channels in `saveidx`
    - with `makeStitchedPreviews`: stitched MIPs in `MIP/`, stitched z-stacks `stitched_p%.4d_w%.4d_t%.4d.tif`, previews `stichedPreview_*_initial.jpg`/`_final.jpg` with a video, `filenames.txt` and `upperleft.mat`

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)
    return (mo,)


@app.cell
def _():
    from pathlib import Path

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.preprocessing import batchMIP, stitchedPreviews

    # raw data location
    dataDir = Path("/path/to/experiment")
    return Metadata, batchMIP, dataDir, stitchedPreviews


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metadata
    """)
    return


@app.cell
def _(Metadata, dataDir):
    # if actual stitching, posPerCondition should be the number of positions per
    # montage, and conditions one entry per montage / colony
    conditions = [f"well{i}" for i in range(1, 19)]
    posPerCondition = 11
    # specify if actual stitching: [3, 3] for 40x micropattern, [2, 2] for 20x
    montageGridSize = [3, 3]
    montageOverlap = 20  # percentage

    manualMeta = {
        "conditions": conditions,
        "posPerCondition": posPerCondition,
        "montageGridSize": montageGridSize,
        "montageOverlap": montageOverlap,
    }
    meta = Metadata.from_dataDir(dataDir=dataDir, manualMeta=manualMeta)
    meta.save(filename=dataDir / "meta.mat")
    return (meta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stitch and MIP options
    """)
    return


@app.cell
def _():
    stitchOptions = {
        "saveStitchFullSize": True,
        "FusionMontage": False,
        "dichroicCorrectionChannels": [],
        "stitchStacks": True,
        # 'maximum' or 'weightedAvg' (distance-weighted average over the overlaps)
        "stitchMethod": "maximum",
    }
    # empty stitch options if not stitching
    # stitchOptions = {}

    # channels: channels to process, counting from 0
    # saveidx: for channels containing nuclear marker if multiple z-slices
    # tmax: cutoff on time points to process (e.g. when it went out of focus), None for all
    MIPoptions = {
        "channels": [0, 1],
        "saveidx": [True, False],
        "tmax": None,
    }
    # stitchOptions["videoOptions"] = {"format": "mp4", "FrameRate": 5}

    makeStitchedPreviews = True
    return MIPoptions, makeStitchedPreviews, stitchOptions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Make MIPs and stitched previews
    """)
    return


@app.cell
def _(
    MIPoptions,
    batchMIP,
    dataDir,
    makeStitchedPreviews,
    meta,
    stitchOptions,
    stitchedPreviews,
):
    inputdir = dataDir
    outputdir = dataDir / "MIP"
    outputdir.mkdir(exist_ok=True)

    batchMIP(inputdir=inputdir, outputdir=outputdir, opts=MIPoptions)

    if makeStitchedPreviews:
        stitchedPreviews(
            dataDir=dataDir, meta=meta, options=stitchOptions, MIPoptions=MIPoptions
        )
    return


if __name__ == "__main__":
    app.run()
