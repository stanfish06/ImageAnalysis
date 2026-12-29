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
    # Make previews

    Python version of `template scripts/make_previews.m`: a downsampled, contrast-adjusted preview of every position with one panel per channel and an RGB overlay, plus one image combining the first position of each condition.

    Input in `dataDir`: `meta.mat` and the MIPs in `MIP/` (`<name>_MIP_..._w0000.tif`, as `makeMIP` writes them).

    Output in `previews/common_contrast/`: `<position>_previews.jpg` per position and `combined_positions.jpg`. Labels are drawn with Pillow, so their font and box size differ from MATLAB's `insertText`; the image underneath is the same.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import numpy as np
    import tifffile
    from PIL import Image

    from imageanalysis.general.listConditionLabels import listConditionLabels
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.parse_MIP_names import parse_MIP_names
    from imageanalysis.general.shared import (
        im2uint8,
        imadjust,
        imfilter,
        imwrite,
        insertText,
        matlabRound,
    )
    from imageanalysis.preprocessing.stitchedlim import stitchedlim

    # experiment folder with meta.mat and MIP/
    dataDir = Path("/path/to/experiment")
    return (
        Image,
        Metadata,
        dataDir,
        im2uint8,
        imadjust,
        imfilter,
        imwrite,
        insertText,
        listConditionLabels,
        matlabRound,
        np,
        parse_MIP_names,
        stitchedlim,
        tifffile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Options
    """)


@app.cell
def _(Metadata, dataDir, listConditionLabels, parse_MIP_names):
    mipDir = dataDir / "MIP"

    meta = Metadata.load(filename=dataDir / "meta.mat")
    channelLabel = meta.channelLabel
    nucChannel = meta.nucChannel
    # time point of the MIPs, for MIP files with a time index
    ti = 0

    barenames, suffbare = parse_MIP_names(mipDir, nucChannel, ti)
    condlabels = listConditionLabels(meta)

    # label positions by condition
    poslabels = condlabels

    npos = len(barenames)
    nc = len(channelLabel)

    # conditions for which to make combined previews
    condids = list(range(meta.nWells))
    # this will use the first position from each condition
    posids = [int(meta.conditionStartPos[c]) for c in condids]

    # saturation tolerance for each channel, the same for each by default
    tols = [[0.01, 0.99]] * nc
    # or set it per channel: tols = [[0.01, 0.99], [0.2, 0.99], [0.1, 0.9], [0.05, 0.995]]

    # channels for the color overlay in rgb order: [1, 2, 3] makes channel 1 red,
    # channel 2 green, channel 3 blue; [] skips the overlay
    colorcombo = [1, 2, 3]

    # position to set the contrast of each channel from; None uses the brightest
    # position for that channel, e.g. pidxs = [None, 2, 4, None]
    pidxs = [None] * nc

    # draw channel and condition labels on the previews
    insertLabels = True
    # label offset from the image edge, as a fraction of the image height
    cfs = 0.01
    fontsize = 24

    savedir = dataDir / "previews" / "common_contrast"
    savedir.mkdir(parents=True, exist_ok=True)
    return (
        barenames,
        cfs,
        channelLabel,
        colorcombo,
        fontsize,
        insertLabels,
        mipDir,
        nc,
        npos,
        pidxs,
        posids,
        poslabels,
        savedir,
        suffbare,
        tols,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load images, downsample, adjust contrast
    """)


@app.cell
def _(
    Image,
    barenames,
    channelLabel,
    imadjust,
    imfilter,
    matlabRound,
    mipDir,
    nc,
    np,
    npos,
    pidxs,
    stitchedlim,
    suffbare,
    tifffile,
    tols,
):
    def readMIP(fname):
        """MIP as a double image in [0, 1], as MATLAB's im2double(imread(fname))."""
        im = (
            tifffile.imread(fname)
            if fname.suffix == ".tif"
            else np.asarray(Image.open(fname))
        )
        if np.issubdtype(im.dtype, np.integer):
            return im.astype(np.float64) / np.iinfo(im.dtype).max
        return im.astype(np.float64)

    imgs = [[None] * nc for _ in range(npos)]
    lims = np.full((nc, 2), np.nan)
    for _ci in range(nc):
        print(channelLabel[_ci])
        for _pidx in range(npos):
            _A = readMIP(mipDir / (barenames[_pidx] + suffbare % _ci))
            _m, _n = _A.shape[:2]
            # subsampling factor
            _ss = int(matlabRound(np.array(np.sqrt(_m * _n / 512**2))))
            _A = imfilter(_A, np.ones((_ss, _ss)) / _ss**2, "symmetric")
            _A = _A[::_ss, ::_ss]
            mnew, nnew = _A.shape[:2]
            imgs[_pidx][_ci] = _A

        _I = pidxs[_ci]
        if _I is None:
            _means = [imgs[_p][_ci].mean() for _p in range(npos)]
            _I = int(np.argmax(_means))
        lims[_ci] = stitchedlim(imgs[_I][_ci], tols[_ci])

        for _pidx in range(npos):
            imgs[_pidx][_ci] = imadjust(imgs[_pidx][_ci], lims[_ci])
    return imgs, mnew, nnew


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Make and save previews
    """)


@app.cell
def _(
    barenames,
    cfs,
    channelLabel,
    colorcombo,
    fontsize,
    im2uint8,
    imgs,
    imwrite,
    insertLabels,
    insertText,
    mnew,
    nc,
    nnew,
    np,
    npos,
    posids,
    poslabels,
    savedir,
):
    def label(A, position, text, color, anchor):
        """Draw a label at a 1-based MATLAB position; without labels only convert to RGB."""
        if not insertLabels:
            return A if A.ndim == 3 else np.repeat(A[:, :, np.newaxis], 3, axis=2)
        return insertText(
            A,
            (position[0] - 1, position[1] - 1),
            text,
            FontSize=fontsize,
            TextColor=color,
            BoxColor="black",
            BoxOpacity=0.3,
            AnchorPoint=anchor,
        )

    def pad(A):
        """2-pixel white border."""
        return np.pad(A, ((2, 2), (2, 2), (0, 0)), constant_values=1.0)

    C = [[None] * (nc + 1) for _ in posids]
    for pidx in range(npos):
        pii = posids.index(pidx) if pidx in posids else None
        As = []
        for ci in range(nc):
            # channel label
            A = label(
                imgs[pidx][ci],
                (0.015 * nnew, mnew * (1 - 0.5 * cfs)),
                channelLabel[ci],
                "white",
                "LeftBottom",
            )
            # condition label
            if ci == 0:
                A = label(
                    A,
                    (0.015 * nnew, mnew * 0.5 * cfs),
                    poslabels[pidx],
                    "white",
                    "LeftTop",
                )
            A = pad(A)
            As.append(A)
            if pii is not None:
                C[pii][ci] = A

        if colorcombo:
            A = np.stack([imgs[pidx][c] for c in colorcombo], axis=2)
            textcols = ["red", "green", "blue"]
            anchorpoints = ["LeftBottom", "CenterBottom", "RightBottom"]
            xcoords = [10, nnew / 2, nnew - 10]
            for k in range(3):
                A = label(
                    A,
                    (xcoords[k], mnew * (1 - 0.5 * cfs)),
                    channelLabel[colorcombo[k]],
                    textcols[k],
                    anchorpoints[k],
                )
        A = pad(A)
        As.append(A)
        if pii is not None:
            C[pii][nc] = A

        imwrite(
            im2uint8(np.hstack(As)),
            savedir / f"{barenames[pidx]}_previews.jpg",
            quality=99,
        )

    # save an overview of all the colonies together: positions side by side, channels
    # stacked
    combined = np.vstack([np.hstack([row[ci] for row in C]) for ci in range(nc + 1)])
    imwrite(im2uint8(combined), savedir / "combined_positions.jpg", quality=99)


if __name__ == "__main__":
    app.run()
