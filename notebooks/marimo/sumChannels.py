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
    # Sum channels

    Python version of `template scripts/sumChannels.m`: per position, the sum of chosen channels of its MIPs, every time point, saturating at the uint16 maximum.

    Input in `dataDir/MIP`: `<name>_MIP_..._w0000.tif` files, one page per time point.

    Output in `dataDir/MIP`: `<name before _w>_SUM.tif` per position. MATLAB's script starts at the second position; this notebook sums every position.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from fnmatch import fnmatchcase
    from pathlib import Path

    import numpy as np
    import tifffile

    # raw data location
    dataDir = Path("/path/to/experiment")
    MIPdir = dataDir / "MIP"

    # which channels to sum
    channels = [0, 1]
    return MIPdir, channels, fnmatchcase, np, tifffile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Files per channel
    """)


@app.cell
def _(MIPdir, channels, fnmatchcase, tifffile):
    # make a list of the file names for each channel, sorted as MATLAB's dir
    names = sorted(p.name for p in MIPdir.iterdir())
    listing = [
        [n for n in names if fnmatchcase(n, f"*_MIP_*w{c:04d}.tif")] for c in channels
    ]

    # number of time points, from the first file
    ntime = len(tifffile.TiffFile(MIPdir / listing[0][0]).pages)
    return listing, ntime


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sum
    """)


@app.cell
def _(MIPdir, listing, np, ntime, tifffile):
    for pidx in range(len(listing[0])):
        # filenames to read
        fname = [MIPdir / names[pidx] for names in listing]
        # filename to write: the name before the first _w
        sumfname = MIPdir / (listing[-1][pidx].split("_w")[0] + "_SUM.tif")

        # read data and sum
        for ti in range(ntime):
            imcat = np.stack([tifffile.imread(f, key=ti) for f in fname], axis=2)
            # sum in double and convert to uint16, saturating as MATLAB's uint16()
            imsum = np.clip(imcat.sum(axis=2, dtype=np.int64), 0, 65535).astype(
                np.uint16
            )
            tifffile.imwrite(
                sumfname, imsum, append=ti > 0, photometric="minisblack", metadata=None
            )
        print(f"{sumfname.name}: {ntime} time points")


if __name__ == "__main__":
    app.run()
