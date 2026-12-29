import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(r"""
    # Preprocess images

    Python version of `template scripts/preprocess_images.m`: set the preprocessing options for microscope image data, write `meta.mat`, and stitch image montages.

    Ways of preprocessing:
    - stitch image grids/montages (`stitchImageMontages`)
    - make MIPs (`batchMIP`)
    - write z stacks (`writeZstacks`)

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)
    return (mo,)


@app.cell
def _():
    from pathlib import Path

    import numpy as np

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.preprocessing import runPreprocessing

    # raw data location
    dataDir = Path("/path/to/experiment")

    makeStitchedImages = True
    makeMIPs = False
    writeZslices = False
    return (
        Metadata,
        Path,
        dataDir,
        makeMIPs,
        makeStitchedImages,
        np,
        runPreprocessing,
        writeZslices,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metadata
    """)
    return


@app.cell
def _(Metadata, dataDir):
    # nuclear marker channel (e.g., DAPI, HOECHST; indexed from 0)
    nucChannel = 0
    # description of conditions in order (should be alphabetical order that the system
    # finds image files but usually that is the same as the order of imaging)
    conditions = ["-DOX", "+DOX"]
    # names of channels, e.g. channelLabel = ["DAPI", "SMAD23", "pAKT", "SOX17"]
    channelLabel = ["DAPI", "SMAD23", "pAKT", "SOX17"]
    # if the number of positions per condition varies between conditions, set it
    # manually; e.g., posPerCondition = [4, 4, 4, 4, 5]. If None, posPerCondition divides
    # the number of positions by the number of conditions
    posPerCondition = None

    manualMeta = {
        "nucChannel": nucChannel,
        "channelLabel": channelLabel,
        "conditions": conditions,
        "posPerCondition": posPerCondition,
    }
    meta = Metadata.from_dataDir(dataDir=dataDir, manualMeta=manualMeta)
    meta.save(filename=dataDir / "meta.mat")
    return (channelLabel, conditions, nucChannel)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stitch options
    """)
    return


@app.cell
def _(channelLabel, conditions, nucChannel):
    # number of colonies/stitched grids; set this manually or leave None to determine
    # automatically; must be manually set if stitching is done at the same time as image
    # acquisition
    ngrids = None

    gridsize = (2, 2)  # size of the stitched image grid (height by width)
    montageOverlap = 15  # percent overlap between adjacent images
    # set to True if the matlab script multiMontageFusion was used to generate positions
    # for the grids
    montageFusionGrid = False

    # stitching method; options: weightedsample, distweight, intensityweight, randomsample
    # default and generally best option is weightedsample
    stitchmode = "weightedsample"
    # file type of MIPs -> if segmenting or quantifying MIPs use .tif, otherwise .jpg
    # results in much smaller files with visually almost indistinguishable images
    mipext = ".jpg"
    # image filename extension (.nd2, .ims, .lif, .tif) or "" to look for files
    ext = ""
    # flat field correction for Nikon (.nd2) images needs correctionMats.mat from
    # preprocessing/ in the MATLAB repository
    doFlatFieldCorrection = False
    correctionMatsFile = None
    # seed for the random choices of weightedsample and randomsample; the same seed as
    # MATLAB's rng(seed, 'twister') gives the same images (MATLAB's seed 0 is 5489)
    seed = None

    stitchOptions = {
        "gridsize": gridsize,
        "montageOverlap": montageOverlap,
        "stitchmode": stitchmode,
        "ext": ext,
        "montageFusionGrid": montageFusionGrid,
        "nucChannel": nucChannel,
        "ngrids": ngrids,
        "tmax": None,  # maximum number of time points to stitch, or None
        "channelLabel": channelLabel,
        "doFlatFieldCorrection": doFlatFieldCorrection,
        "correctionMatsFile": correctionMatsFile,
        "conditions": conditions,
        "mipext": mipext,
        # leftright or bottomtop; sometimes Fusion-generated grids snake left to right,
        # sometimes bottom to top
        "snakeorder": "leftright",
        # use if panels are broken up from a Nikon-stitched large image and have suffixes
        # describing position on the grid
        "orderFromFilename": False,
        # if stitched image exceeds 4GB, set this to True to save as bigtiff
        "bigTIFF": False,
    }
    return (seed, stitchOptions)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## MIP and z-slice options
    """)
    return


@app.cell
def _(channelLabel, nucChannel):
    # channels: channels to process, counting from 0
    # saveidx: for channels containing nuclear marker if multiple z-slices
    # tmax: cutoff on time points to process (e.g. when it went out of focus)
    MIPoptions = {
        "channels": list(range(len(channelLabel))),
        "saveidx": [False] * len(channelLabel),
        "tmax": None,
    }

    zSliceOptions = {
        # look for files automatically if empty, set manually if preferred, e.g. if only
        # running on *FusionStitcher.ims files
        "filepattern": "",
        "nucChannel": nucChannel,
        "writeChannels": [],
        "tmax": None,
    }
    return (MIPoptions, zSliceOptions)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Run
    """)
    return


@app.cell
def _(
    MIPoptions,
    dataDir,
    makeMIPs,
    makeStitchedImages,
    np,
    runPreprocessing,
    seed,
    stitchOptions,
    writeZslices,
    zSliceOptions,
):
    rng = None if seed is None else np.random.RandomState(seed)
    runPreprocessing(
        dataDir,
        stitchOptions,
        MIPoptions,
        zSliceOptions,
        makeStitchedImages,
        makeMIPs,
        writeZslices,
        rng=rng,
    )
    return


if __name__ == "__main__":
    app.run()
