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
    # Analyze snapshots with dirty segmentation

    Python version of `template scripts/analyze_snapshots_dirtyseg.m`: the transfection efficiency (fraction of nuclear pixels that are GFP positive) and confluence of each well of a plate, from ilastik segmentations of the nuclear and GFP MIPs.

    Input in `dataDir`: `.ims` snapshots whose names start with the well (`A1`, `B3`, ...), and in `dataDir/MIP` the ilastik exports `<file>_MIP_w0000_Simple Segmentation.h5` (nuclei) and `<file>_MIP_w0001_Simple Segmentation.h5` (GFP), label 2 the foreground.

    Output: `<file>_seg.tif` overlays (nuclei red, GFP green, GFP outlines in both, nuclear mask blue) in `dataDir`, and a summary line per well.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import h5py
    import matplotlib.pyplot as plt
    import numpy as np

    from imageanalysis.fixed.getPlateFileNames import getPlateFileNames
    from imageanalysis.general.readStack import readStack
    from imageanalysis.general.shared import (
        imadjust,
        imclose,
        imerode,
        imwrite,
        mat2gray,
        matlabSum,
        strel,
        stretchlim,
    )

    # raw data location
    dataDir = Path("/path/to/Stitcher")

    # conditions table, follow layout of the plate
    # this script assumes filenames start with the well location, e.g. A1, B3,..
    conditions = [
        ["FW 1ul d1 75k", "FW 1ul d1 125k", "FW 1ul d1 175k"],
        ["FW 1ul d2 50k", "FW 1ul d2 83k", "FW 1ul d2 100k"],
        ["x", "x", "x"],
        ["FW 2ul d2 50k", "FW 2ul d2 83k", "FW 2ul d2 100k"],
        ["RV 1ul d1 75k", "RV 1ul d1 125k", "RV 1ul d1 175k"],
    ]

    # size of the top-left overlay crop that is saved
    cropSize = 1024
    # GFP contrast tolerance of the overlay
    gfpTol = [0.1, 0.95]
    # outline width of the GFP segmentation, and closing radius for confluence (pixels)
    outlineRadius = 2
    closeRadius = 8
    return (
        Path,
        closeRadius,
        conditions,
        cropSize,
        dataDir,
        getPlateFileNames,
        gfpTol,
        h5py,
        imadjust,
        imclose,
        imerode,
        imwrite,
        mat2gray,
        matlabSum,
        np,
        outlineRadius,
        plt,
        readStack,
        strel,
        stretchlim,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Efficiency and confluence per file
    """)


@app.cell
def _(
    Path,
    closeRadius,
    conditions,
    cropSize,
    dataDir,
    getPlateFileNames,
    gfpTol,
    h5py,
    imadjust,
    imclose,
    imerode,
    imwrite,
    mat2gray,
    np,
    outlineRadius,
    plt,
    readStack,
    strel,
    stretchlim,
):
    # make an array of all the filenames
    listing = sorted(dataDir.glob("*.ims"))
    fileNames, wellNames = getPlateFileNames(listing=listing, conditions=conditions)

    def readSegmentation(fname: Path) -> np.ndarray:
        """Foreground (label 2) of an ilastik Simple Segmentation export."""
        with h5py.File(fname, "r") as handle:
            return np.squeeze(np.asarray(handle["/exported_data"])) == 2

    values = {}
    for _i, row in enumerate(fileNames):
        for _j, wellFiles in enumerate(row):
            # values per (row, column, file); arrays grow to the largest index, as in MATLAB
            for k, fileName in enumerate(wellFiles):
                if not (dataDir / fileName).exists():
                    continue
                prefix = fileName[:-4]
                nuclearSegFname = prefix + "_MIP_w0000_Simple Segmentation.h5"
                GFPSegFname = prefix + "_MIP_w0001_Simple Segmentation.h5"
                image = readStack(fullfname=dataDir / fileName)[:, :, :, 0, 0]
                adjustedNuclei = imadjust(mat2gray(image[:, :, 0]))
                nuclearSeg = readSegmentation(dataDir / "MIP" / nuclearSegFname)
                GFPSeg = readSegmentation(dataDir / "MIP" / GFPSegFname)
                GFP = mat2gray(
                    image[:, :, 1]
                )  # first z slice and time point of each channel
                adjustedGFP = imadjust(GFP, stretchlim(GFP, gfpTol))
                GFPSegOutline = GFPSeg.astype(np.float64) - imerode(
                    GFPSeg, strel("disk", outlineRadius)
                )
                overlay = np.stack(
                    [
                        adjustedNuclei + GFPSegOutline,
                        adjustedGFP + GFPSegOutline,
                        nuclearSeg.astype(np.float64),
                    ],
                    axis=2,
                )
                plt.figure()
                plt.imshow(np.clip(overlay, 0, 1))
                plt.axis("off")
                plt.show()
                imwrite(
                    overlay[:cropSize, :cropSize, :], dataDir / (prefix + "_seg.tif")
                )
                values[_i, _j, k] = (
                    np.count_nonzero(GFPSeg & nuclearSeg)
                    / np.count_nonzero(nuclearSeg),
                    np.count_nonzero(imclose(nuclearSeg, strel("disk", closeRadius)))
                    / nuclearSeg.size,
                )
    shape = (
        tuple(max(key[d] for key in values) + 1 for d in range(3))
        if values
        else (0, 0, 0)
    )
    efficiency = np.zeros(shape)
    confluence = np.zeros(shape)
    for key, (eff, conf) in values.items():
        efficiency[key] = eff
        confluence[key] = conf
    return confluence, efficiency, wellNames


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary per well
    """)


@app.cell
def _(conditions, confluence, efficiency, matlabSum, np, wellNames):
    def num2str(x: float) -> str:
        """MATLAB's num2str of a scalar: integers in full, else 4 digits past the leading one."""
        if np.isfinite(x) and x == np.round(x):
            return str(int(x))
        if not np.isfinite(x):
            return "NaN" if np.isnan(x) else "Inf" if x > 0 else "-Inf"
        digits = max(1, int(np.floor(np.log10(abs(x)))) + 1) + 4
        return f"{x:.{digits}g}"

    summaryLines = []
    for _i in range(efficiency.shape[0]):
        for _j in range(efficiency.shape[1]):
            wellName = wellNames[_i][_j] or ""
            meanEfficiency = matlabSum(efficiency[_i, _j, :]) / efficiency.shape[2]
            meanConfluence = matlabSum(confluence[_i, _j, :]) / confluence.shape[2]
            summaryLines.append(
                f"{wellName} {conditions[_i][_j]}  :  {num2str(meanEfficiency)}  :  {num2str(meanConfluence)}"
            )
            print(summaryLines[-1])


if __name__ == "__main__":
    app.run()
