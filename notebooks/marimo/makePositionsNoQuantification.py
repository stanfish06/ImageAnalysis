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
    # Make positions without quantification

    Python version of `template scripts/makePositionsNoQuantification.m`: one `Colony` (or `Position`) per position with its radius and data channels, and the center of each micropattern colony found from the nuclear channel, without reading out cells.

    Input in `dataDir`: `meta.mat` and the images `meta.filenameFormat` (stitched data) or `meta.fileNames` name.

    Output: `positions.mat` in `dataDir`, loadable in MATLAB, and a figure per colony with its center and outline.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.Position import Position
    from imageanalysis.general.shared import (
        adaptthresh,
        bwconncomp,
        imadjust,
        imbinarize,
        imclose,
        imopen,
        matlabRound,
        regionprops,
        strel,
    )
    from imageanalysis.micropattern import Colony
    from imageanalysis.preprocessing.stitchedlim import stitchedlim
    from imageanalysis.templatescripts.singleCellQuantification import fileName

    # experiment folder with meta.mat
    dataDir = Path("/path/to/experiment")
    return (
        Colony,
        Metadata,
        Path,
        Position,
        adaptthresh,
        bwconncomp,
        dataDir,
        fileName,
        imadjust,
        imbinarize,
        imclose,
        imopen,
        matlabRound,
        np,
        plt,
        regionprops,
        stitchedlim,
        strel,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup
    """)


@app.cell
def _(Metadata, Path, dataDir, fileName):
    # load metadata
    meta = Metadata.load(filename=dataDir / "meta.mat")

    # imageType: micropatterned "MP" or "disordered"
    imageType = "MP"
    # radii of micropatterns in micron for each condition (ignored if not "MP")
    radii = [700 / 2] * meta.nWells

    # radius in micron of the closing that joins the nuclei of a colony
    closingRadiusMicron = 10

    npos = meta.nPositions
    nucChannel = meta.nucChannel
    # stitched data has no file names, only filenameFormat
    stitchflag = not meta.fileNames

    # one .nd2 or .lif file holds every position
    allNames = (
        [] if stitchflag else [fileName(meta, p) for p in range(len(meta.fileNames))]
    )
    singleFile = (
        len(allNames) == 1 and npos > 1 and Path(allNames[0]).suffix in (".nd2", ".lif")
    )
    return (
        closingRadiusMicron,
        imageType,
        meta,
        npos,
        nucChannel,
        radii,
        singleFile,
        stitchflag,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Initialize positions
    """)


@app.cell
def _(
    Colony,
    Position,
    dataDir,
    fileName,
    imageType,
    meta,
    np,
    npos,
    radii,
    singleFile,
    stitchflag,
):
    positions = []
    for pidx in range(npos):
        # condition index
        condi = int(np.flatnonzero(pidx >= meta.conditionStartPos)[-1])
        print(f"colony {pidx + 1} of {npos}")

        match imageType:
            case "MP":
                position = Colony.from_metadata(meta=meta, ID=pidx)
                position.setRadius(radiusMicron=radii[condi], resolution=meta.xres)
                position.well = condi
            case "disordered":
                position = Position.from_metadata(meta=meta, ID=pidx)
            case _:
                raise ValueError(f"unknown imageType {imageType!r}")

        # shared properties between micropattern and disordered; channels are 0-based
        position.dataChannels = np.arange(position.nChannels)
        if stitchflag:
            position.filenameFormat = meta.filenameFormat
        else:
            position.filenameFormat = fileName(meta, 0 if singleFile else pidx)
        positions.append(position)

    Position.save(filename=dataDir / "positions.mat", positions=positions)
    return (positions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Set centers

    The largest object of the closed, adaptively thresholded nuclear MIP is the colony; its centroid is the center. Only micropattern colonies have a center.
    """)


@app.cell
def _(
    Position,
    adaptthresh,
    bwconncomp,
    closingRadiusMicron,
    dataDir,
    imadjust,
    imageType,
    imbinarize,
    imclose,
    imopen,
    matlabRound,
    meta,
    np,
    nucChannel,
    plt,
    positions,
    radii,
    regionprops,
    stitchedlim,
    strel,
):
    def fillZeros(im):
        """Fill zero padding with the first nonzero values in column-major order."""
        flat = im.flatten(order="F")
        idxs = np.flatnonzero(flat == 0)
        nzidxs = np.flatnonzero(flat > 0)
        flat[idxs] = flat[nzidxs[: idxs.size]]
        return flat.reshape(im.shape, order="F")

    if imageType == "MP":
        SE = strel("disk", int(matlabRound(np.array(closingRadiusMicron / meta.xres))))
        for _pidx, _position in enumerate(positions):
            _condi = int(np.flatnonzero(_pidx >= meta.conditionStartPos)[-1])
            img = _position.loadImage(dataDir, nucChannel, 0)
            im = img.max(axis=2)

            # functions for image binarization don't work well when we have
            # zero-padding so fill in zero regions from non-zero regions before
            # doing adaptive thresholding
            test = fillZeros(im)
            # binarize the image and clean up very small foreground and background
            # islands
            seg = imbinarize(im, adaptthresh(test))
            seg = imopen(imclose(BW=seg, se=strel("disk", 1)), strel("disk", 3))
            # image close with a structure element with a radius of ~10 um
            J = imclose(BW=seg, se=SE)

            # find the centroid of the largest object in the closed segmentation
            L, _ = bwconncomp(BW=J)
            props = regionprops(L=L, properties=["Area", "Centroid"])
            I = int(np.argmax(props["Area"]))
            center = props["Centroid"][I]

            # show the image with the centroid and a circle outlining the colony
            _fig, ax = plt.subplots()
            ax.imshow(imadjust(im, stitchedlim(im)), cmap="gray")
            ax.scatter(center[0], center[1], 100)
            ax.add_patch(
                plt.Circle(center, radii[_condi] / meta.xres, fill=False, color="red")
            )
            # keep the axes on the image, as imshow does
            ax.set_xlim(-0.5, im.shape[1] - 0.5)
            ax.set_ylim(im.shape[0] - 0.5, -0.5)
            ax.set_title(f"colony {_pidx + 1}")
            ax.set_axis_off()
            plt.show()

            # x, y of the center, 0-based, one row per time point as Colony stores it
            _position.center = np.array([center], dtype=np.float64)

        Position.save(filename=dataDir / "positions.mat", positions=positions)


if __name__ == "__main__":
    app.run()
