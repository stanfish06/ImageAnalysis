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
    # Make overview

    Python version of `template scripts/makeOverview.m`: an RGB preview of every image on a plate, labeled with its channels and condition.

    Input in `dataDir`: `.ims` files whose names start with (or contain `_`/space and) the well, e.g. `A1`, `B3`. If there are multiple files for one well, each gets a preview.

    Output: `<file name>_preview.jpg` per file, drawn with matplotlib (MATLAB saves its figure with `export_fig`, so fonts and label placement differ; the image is the same).

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    from imageanalysis.fixed import getIntensityLimits, getPlateFileNames, savePreviews
    from imageanalysis.general.readStack import readStack

    # raw data location
    dataDir = Path("/path/to/experiment")
    return (
        dataDir,
        getIntensityLimits,
        getPlateFileNames,
        readStack,
        savePreviews,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)


@app.cell
def _(dataDir, getPlateFileNames):
    # conditions table, follow layout of the plate: conditions[0][0] is the condition
    # for filenames starting with A1, conditions[0][1] for A2, conditions[1][0] for B1
    conditions = [["IGF 17nM", "LY 10uM", "RTKi 10uM", "Pi103 50nM", "SM"]]

    # make an array of all the filenames
    listing = sorted(p.name for p in dataDir.glob("*.ims"))
    fileNames, _wellNames = getPlateFileNames(listing=listing, conditions=conditions)

    # channel labels are given in the order that they were imaged, one list per set
    channelLabels = [["DAPI", "pAKT"]]

    # channel color picks which channels get which colors, per label set: 1 red,
    # 2 green, 3 blue, 0 gray; with labels ["CDX2", "DAPI", "PDX1"], [3, 1, 2] makes
    # PDX1 red, CDX2 green and DAPI blue
    channelColor = [[0, 2]]

    # which label set each well was imaged with (0-based), following the plate layout
    channelLabelIdx = [[0, 0, 0, 0, 0]]

    # channels to show, counting from 0
    channelsUsed = [0, 1]

    # saturated fraction for the contrast limits
    tol = 0.01

    meta = {
        "dataDir": dataDir,
        "channels": channelsUsed,
        "channelColor": channelColor,
        "fileNames": fileNames,
        "conditions": conditions,
        "channelLabels": channelLabels,
        "channelLabelIdx": channelLabelIdx,
    }
    return fileNames, meta, tol


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read the images
    """)


@app.cell
def _(dataDir, fileNames, readStack):
    # read all the images
    images = [
        [[readStack(dataDir / name) for name in names] for names in row]
        for row in fileNames
    ]
    return (images,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Intensity limits and previews
    """)


@app.cell
def _(getIntensityLimits, images, meta, savePreviews, tol):
    # determine intensity limits
    IlimAll = getIntensityLimits(images, meta, tol)

    # save previews
    savePreviews(images, meta, IlimAll)


if __name__ == "__main__":
    app.run()
