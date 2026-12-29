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
    # Make cross sections

    Python version of `template scripts/makeXsections.m`: for a stitched z-stack, an RGB MIP with the cross-section row marked, and an x-z cross section per channel and as RGB, stretched along z by the z/x resolution ratio.

    Input in `dataDir`: `*_FusionStitcher.ims` files.

    Output in `dataDir`: `<file>_<labels>_MIP.png` (16-bit RGB, as MATLAB writes it) and the figure `<file>_xsect_<row>.png`, drawn with matplotlib; the row is 0-based, so the name is one less than MATLAB's for the same row.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.readStack import readStack
    from imageanalysis.general.shared import (
        imadjust,
        imgaussfilt,
        imopen,
        imresize,
        imwrite,
        matlabCast,
        matlabRound,
        strel,
        stretchlim,
    )

    # raw data location
    dataDir = Path("/path/to/experiment")
    return (
        Metadata,
        dataDir,
        imadjust,
        imgaussfilt,
        imopen,
        imresize,
        imwrite,
        matlabCast,
        matlabRound,
        np,
        plt,
        readStack,
        strel,
        stretchlim,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metadata and files
    """)


@app.cell
def _(Metadata, dataDir):
    manualMeta = {"conditions": ["well1"]}
    meta = Metadata.from_dataDir(dataDir=dataDir, manualMeta=manualMeta)
    meta.channelLabel = ["DAPI", "CDX2", "FOXA2", "EPCAM"]

    # PICK FILES HERE
    filelist = sorted(p.name for p in dataDir.glob("*_FusionStitcher.ims"))
    return filelist, meta


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cross section function
    """)


@app.cell
def _(
    dataDir,
    imadjust,
    imresize,
    imwrite,
    matlabCast,
    matlabRound,
    np,
    plt,
    stretchlim,
):
    def makeXsection(im, fname, meta, index, RGBset, nucChannel, tol):
        """
        MIP and x-z cross section at row index of a rows x columns x channels x z stack.

        RGBset: three channels for red, green, blue; nucChannel: a channel added to all
        three colors, or None; tol: saturation fractions per channel.
        """
        lw = 10

        Ilim = []
        MIP = im.max(axis=3)
        MIPadj = MIP.copy()
        for ci in range(meta.nChannels):
            Ilim.append(stretchlim(MIP[:, :, ci], tol[ci]))
            MIPadj[:, :, ci] = imadjust(MIP[:, :, ci], Ilim[ci])

        # mark the cross-section row with a line lw + 1 rows wide
        t = int(matlabRound(np.array(lw / 2)))
        MIPadj[index - t : index + t + 1, :, :] = MIPadj.max()

        newnslices = int(matlabRound(np.array(meta.zres / meta.xres))) * im.shape[3]
        scaled = np.zeros((newnslices, im.shape[1], meta.nChannels), dtype=np.uint16)
        for ci in range(meta.nChannels):
            section = imresize(im[index, :, ci, :], (im.shape[1], newnslices))
            scaled[:, :, ci] = imadjust(np.flipud(section.T), Ilim[ci])

        def addNuclei(rgb, nuc):
            # uint16 sums saturate, as in MATLAB
            return matlabCast(
                rgb.astype(np.float64) + nuc[:, :, np.newaxis], np.dtype(np.uint16)
            )

        # ----- display
        xyim = MIPadj[:, :, RGBset]
        if nucChannel is not None:
            xyim = addNuclei(xyim, MIPadj[:, :, nucChannel])
        _, ax = plt.subplots()
        ax.imshow(xyim / 65535)
        ax.set_axis_off()
        plt.show()
        labels = "".join(meta.channelLabel[c] for c in RGBset)
        imwrite(xyim, dataDir / f"{fname[:-4]}_{labels}_MIP.png")

        fig, axes = plt.subplots(
            meta.nChannels + 1, 1, figsize=(8, 2 * (meta.nChannels + 1))
        )
        for ci in range(meta.nChannels):
            panel = scaled[:, :, ci]
            axes[ci].imshow(panel, cmap="gray", vmin=panel.min(), vmax=panel.max())
            axes[ci].set_title(meta.channelLabel[ci])
            axes[ci].set_axis_off()

        xzim = scaled[:, :, RGBset]
        if nucChannel is not None:
            xzim = addNuclei(xzim, scaled[:, :, nucChannel])
        axes[-1].imshow(xzim / 65535)
        axes[-1].set_title("".join(f"{meta.channelLabel[c]}; " for c in RGBset))
        axes[-1].set_axis_off()
        fig.tight_layout()
        fig.savefig(dataDir / f"{fname[:-4]}_xsect_{index}.png")
        plt.show()
        return xyim, scaled, xzim

    return (makeXsection,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Go through list at fixed cross section positions

    Just cross sections along x for now. The background subtraction and z intensity correction can be skipped for speed; `makeXsection` below uses the raw stack, and `imcorr` is not used (as in MATLAB).
    """)


@app.cell
def _(
    dataDir,
    filelist,
    imgaussfilt,
    imopen,
    makeXsection,
    matlabCast,
    meta,
    np,
    readStack,
    strel,
):
    # row of the cross section, 0-based
    index = 429
    # channels for red, green, blue
    RGBset = [0, 1, 3]
    # saturation fractions per channel
    tol = [[0.01, 0.99]] * meta.nChannels
    # files to go through, by position in filelist
    fileIdxs = [0]
    # subtract background and correct intensity along z
    correctZ = True
    # Gaussian sigma and background opening radius, intensity factor per z slice
    bgSigma = 2
    bgRadius = 50
    f = [1.1, 1.1, 1.1, 1.1]

    for fi in fileIdxs:
        fname = filelist[fi]
        im = readStack(dataDir / fname)[..., 0]

        if correctZ:
            # sub bg
            imbgsub = im.copy()
            for zi in range(im.shape[3]):
                for ci in range(im.shape[2]):
                    slc = imgaussfilt(imbgsub[:, :, ci, zi], bgSigma)
                    bg = imopen(slc, strel("disk", bgRadius))
                    # the opening is never above the image, so no wrap-around
                    imbgsub[:, :, ci, zi] = slc - bg

            # correct intensity
            imcorr = imbgsub.copy()
            for zi in range(imcorr.shape[3]):
                for ci in range(imcorr.shape[2]):
                    imcorr[:, :, ci, zi] = matlabCast(
                        imcorr[:, :, ci, zi] * f[ci] ** zi, np.dtype(np.uint16)
                    )
        makeXsection(im, fname, meta, index, RGBset, None, tol)
    return imbgsub, tol


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Alternative: read one file, then make multiple cross sections

    Uses the background-subtracted stack of the last file above.
    """)


@app.cell
def _(filelist, imbgsub, makeXsection, meta, tol):
    fiAlt = 0
    fnameAlt = filelist[fiAlt]
    indexAlt = 999
    RGBsetAlt = [1, 2, 3]
    # channel added to every color, e.g. 0 for DAPI; None adds nothing
    nucChannelAlt = None

    makeXsection(imbgsub, fnameAlt, meta, indexAlt, RGBsetAlt, nucChannelAlt, tol)


if __name__ == "__main__":
    app.run()
