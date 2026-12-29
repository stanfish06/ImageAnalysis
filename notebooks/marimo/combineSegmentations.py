import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(r"""
    # Combine segmentations

    Python version of `template scripts/combineSegmentations.m`: combine ilastik and cellpose nuclear segmentations per z slice, then make nuclear and cytoplasmic masks for each cell and link them across z slices.

    Input per position in `dataDir` (with `meta.mat`):
    - `<name>_w%.4d_t0000.tif`: nuclear z-stack, `%.4d` the nuclear channel
    - `<name>_Simple Segmentation.h5`: ilastik segmentation (segmode `ilastik` or `combined`)
    - `<name>_z%.4d_cp_masks.png`: cellpose masks per slice (segmode `cellpose` or `combined`)

    Output per position: `<name>_FinalSegmentation.tif`, overlays in `SegOverlays/`, and `<name>_masks.mat` (masks, bgmask, cellData, 1-based as MATLAB writes them).

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)
    return (mo,)


@app.cell
def _():
    from pathlib import Path

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.templatescripts import (
        combinePosition,
        consolidate_cp_masks,
        makePositionMasks,
        saveMasks,
    )

    # data folder that was used for segmentation (first round)
    dataDir = Path("/path/to/experiment")
    meta = Metadata.load(filename=dataDir / "meta.mat")

    # type of input segmentation: "ilastik", "cellpose", or "combined"
    segmode = "combined"
    return (
        combinePosition,
        consolidate_cp_masks,
        dataDir,
        makePositionMasks,
        meta,
        saveMasks,
        segmode,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)
    return


@app.cell
def _(meta):
    # size filtering thresholds for nuclear masks during consolidation
    minarea = 22 / meta.xres**2  # area threshold for getting rid of junk
    maxarea = 273 / meta.xres**2  # area threshold for discarding fused clumps of nuclei

    # convex decomposition options
    tau1 = 0.7  # relative concavity threshold (dimensionless)
    tau2 = 0.63 / meta.xres  # absolute concavity threshold (in pixels)
    # larger, overriding absolute concavity threshold
    decompopts = {"tau3": 1.9 / meta.xres}

    # options for nuclear and cytoplasmic masks
    opts = {
        "cytoSize": 5,  # width of the cytoplasmic annulus in pixels
        "cytoMargin": 2,  # margin from the nucleus to the cytoplasmic annulus
        # number of pixels by which to shrink the nuclear mask (2 for 40x, 1 for 20x)
        "nucShrinkage": 2,
        "cytoplasmicLevels": True,  # whether to read out cytoplasmic levels
    }

    # options for linking 2D masks over z slices to make 3D masks
    zopts = {
        "IoU": 0.35,  # intersection over union threshold for linking in z
        "maxZsize": 60,  # maximum height for a nucleus in microns
        "minZsize": 3,  # minimum height for a nucleus in microns
        # max distance between centroids of adjacent nuclei (not used if onlyIoU)
        "maxCentroidDistance": 5,
        "cytoMode": "3D",  # "3D" or "singleSlice"
        # stitch only based on IoU, similar to cellpose's stitching algorithm
        "onlyIoU": False,
        # remove small objects after stitching, useful to remove junk (35 for 20x)
        "min3DPixelsize": 0,
    }

    nucChannel = meta.nucChannel
    return (decompopts, maxarea, minarea, nucChannel, opts, tau1, tau2, zopts)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Combine ilastik and cellpose
    """)
    return


@app.cell
def _(
    combinePosition,
    consolidate_cp_masks,
    dataDir,
    decompopts,
    maxarea,
    minarea,
    nucChannel,
    segmode,
    tau1,
    tau2,
):
    barenames = [
        f.name[:-4] for f in sorted(dataDir.glob(f"*_w{nucChannel:04d}_t0000.tif"))
    ]

    overlaydir = dataDir / "SegOverlays"
    overlaydir.mkdir(exist_ok=True)

    # consolidate cellpose masks from separate PNGs into multipage TIFFs
    if segmode in ("cellpose", "combined"):
        consolidate_cp_masks(dataDir=dataDir, barenames=barenames)

    for _ii, _barename in enumerate(barenames):
        print(f"position {_ii + 1} of {len(barenames)}")
        combinePosition(
            dataDir=dataDir,
            barename=_barename,
            segmode=segmode,
            tau1=tau1,
            tau2=tau2,
            decompopts=decompopts,
            minarea=minarea,
            maxarea=maxarea,
            overlaydir=overlaydir,
        )
    return (barenames,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Nuclear and cytoplasmic masks, linked across z slices
    """)
    return


@app.cell
def _(barenames, dataDir, makePositionMasks, meta, opts, saveMasks, zopts):
    for _prefix in barenames:
        print(_prefix)
        _masks, _cellData, _chain, _bgmask = makePositionMasks(
            segname=dataDir / f"{_prefix}_FinalSegmentation.tif",
            meta=meta,
            opts=opts,
            zopts=zopts,
        )
        saveMasks(
            filename=dataDir / f"{_prefix}_masks.mat",
            masks=_masks,
            bgmask=_bgmask,
            cellData=_cellData,
        )
    return


if __name__ == "__main__":
    app.run()
