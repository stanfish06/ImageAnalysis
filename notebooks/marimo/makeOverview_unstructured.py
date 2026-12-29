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
    # Make overview (unstructured)

    Python version of `template scripts/makeOverview_unstructured.m`: previews of every file matching `pattern`, for files not named by well. One grayscale preview per channel and an overlay of `channelsUsed`.

    Output: `<file name>_preview_<label>.jpg` per file and channel, and `<file name>_preview_<labels>.jpg` for the overlay, drawn with matplotlib (MATLAB saves its figure with `export_fig`, so fonts and label placement differ; the image is the same).

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    from imageanalysis.fixed import getIntensityLimits, savePreviews
    from imageanalysis.general.readStack import readStack

    # raw data location
    dataDir = Path("/path/to/experiment")
    return dataDir, getIntensityLimits, readStack, savePreviews


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)


@app.cell
def _(dataDir):
    # files to show; remove FusionStitcher to get all images
    pattern = "*FusionStitcher.ims"
    listing = sorted(p.name for p in dataDir.glob(pattern))

    # one file per position in one row, the same structure as the plate layout
    fileNames = [[[name] for name in listing]]

    # channel labels are given in the order that they were imaged
    channelLabels = [["DAPI", "AP2y", "SOX17", "FOXA2"]]

    # channel color: 1 red, 2 green, 3 blue, 0 gray
    channelColor = [[0, 0, 0, 0]]

    # which label set each file was imaged with (0-based)
    channelLabelIdx = [[0] * len(listing)]

    # channels to show, counting from 0
    channelsUsed = [0, 1, 2, 3]

    # saturated fraction for the contrast limits, per channel
    tol = [0.03, 0.03, 0.03, 0.03]

    meta = {
        "dataDir": dataDir,
        "channels": channelsUsed,
        "channelColor": channelColor,
        "conditions": fileNames,  # for this unstructured case
        "fileNames": fileNames,
        "channelLabels": channelLabels,
        "channelLabelIdx": channelLabelIdx,
    }
    return channelLabels, channelsUsed, fileNames, meta, tol


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read the images and set the intensity limits
    """)


@app.cell
def _(dataDir, fileNames, getIntensityLimits, meta, readStack, tol):
    # read all the images
    images = [[[readStack(dataDir / name) for name in names] for names in fileNames[0]]]

    # determine intensity limits
    IlimAll = getIntensityLimits(images, meta, tol)
    return IlimAll, images


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Previews
    """)


@app.cell
def _(IlimAll, channelLabels, channelsUsed, images, meta, savePreviews):
    # save previews for each channel separately
    for _ci in channelsUsed:
        savePreviews(
            images, dict(meta, channels=[_ci]), IlimAll, "_" + channelLabels[0][_ci]
        )

    # make overlay of channels specified in channelsUsed
    postfix = "_" + "".join(channelLabels[0][ci] for ci in channelsUsed)
    savePreviews(images, meta, IlimAll, postfix)


if __name__ == "__main__":
    app.run()
