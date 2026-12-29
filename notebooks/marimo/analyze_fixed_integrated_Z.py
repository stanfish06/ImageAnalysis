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
    # Analyze fixed micropatterned colonies in 3-D

    Python version of `template scripts/analyze_fixed_integrated_Z.m`: clean up self-stitched stacks, make cross sections of the channels and of the segmentation, check the readout, place the cells in radius and height (r, z) with their density and marker levels, clean up cells, then make the population statistics, radial profiles, positive fractions over r and z, cell densities, confluency, scatter plots and pie charts of the colonies.

    Input in `dataDir`: self-stitched stacks `stitched_p%.4d_w%.4d_t0000.tif` (one per position and channel, z slices as pages), their MIPs in `MIP/`, `positions.mat` with the cells of each colony (`Z`, the 1-based slice of each cell, as `linkMasksInZ` writes it), and `stitched_p%.4d_w0000_t0000_masks.mat` (nuclear masks) of the colonies whose segmentation cross section is made. MATLAB's Andor FusionStitcher route is unfinished (`% FINISH`) and is not ported.

    Output in `dataDir`: `meta.mat`, `filtered/` (`cleanupStack`), `positions.mat` (with the thresholds of the subpopulation cell), the figures of every cell, and `stats.pkl` and `counts.pkl` (MATLAB writes `.mat`; the `cellStats` port has no `.mat` writer). File names carry 0-based indices.

    Set the options in the cells below, then run all cells. Indices (positions, conditions, channels) count from 0. The cells after the readout change `positions` and `stats` in place, as the MATLAB sections do, so run them in order.
    """)


@app.cell
def _():
    import pickle
    import warnings
    from copy import copy
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from scipy.io import loadmat

    from imageanalysis.cellpose import cleanSubplot, makeSegmentationCrossSection
    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.colormaps import lines
    from imageanalysis.general.countPopulations import countPopulations
    from imageanalysis.general.makeXsection import makeXsection
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.Position import Position
    from imageanalysis.general.readStack import readStack
    from imageanalysis.general.shared import (
        bwarea,
        bwareaopen,
        imadjust,
        imbinarize,
        imclose,
        imfill,
        imwrite,
        interp2,
        ksdensity,
        mat2gray,
        matlabRound,
        num2str,
        scatteredInterpolant,
        sprintf,
        strel,
        stretchlim,
    )
    from imageanalysis.micropattern import (
        micropatternPieVis,
        micropatternPieVisConditions,
        plotRadialPositive2D,
        plotRadialProfiles,
        radialPositive,
        radialPositive2D,
        radialProfile2D,
        scatterMicropattern,
    )
    from imageanalysis.preprocessing.cleanupStack import cleanupStack
    from imageanalysis.preprocessing.stitchedlim import stitchedlim

    # raw data location
    dataDir = Path("/path/to/data")

    # define channels and conditions
    nucChannel = 0
    channelLabel = ["DAPI", "ISL1", "SOX2", "TBXT"]
    conditions = ["48h", "72h", "96h"]

    # proper preprocessing should make it unnecessary to define the resolution
    zres = 2
    xres = 0.353
    yres = xres
    nZslices = 17

    # micropatterned colonies "MP" or "Disordered"
    imageType = "MP"
    # radii of micropatterns in micron for each condition (ignored if not 'MP')
    radii = [700 / 2] * 3
    # margin in microns to keep around the nominal radius (for masking cells)
    Rmarg = 55

    # fixed number of positions per condition
    posPerCondition = 4
    return (
        Image,
        Metadata,
        Position,
        Rmarg,
        bwarea,
        bwareaopen,
        cellStats,
        channelLabel,
        cleanSubplot,
        cleanupStack,
        conditions,
        copy,
        countPopulations,
        dataDir,
        imadjust,
        imageType,
        imbinarize,
        imclose,
        imfill,
        imwrite,
        interp2,
        ksdensity,
        lines,
        loadmat,
        makeSegmentationCrossSection,
        makeXsection,
        mat2gray,
        matlabRound,
        micropatternPieVis,
        micropatternPieVisConditions,
        nZslices,
        np,
        nucChannel,
        num2str,
        pickle,
        plotRadialPositive2D,
        plotRadialProfiles,
        plt,
        posPerCondition,
        radialPositive,
        radialPositive2D,
        radialProfile2D,
        radii,
        readStack,
        scatterMicropattern,
        scatteredInterpolant,
        sprintf,
        stitchedlim,
        strel,
        stretchlim,
        warnings,
        xres,
        yres,
        zres,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Files and metadata

    Loads `meta.mat` if it exists, else reads the metadata of the first file, and loads `positions.mat`.
    """)


@app.cell
def _(
    Metadata,
    Position,
    channelLabel,
    conditions,
    dataDir,
    nZslices,
    np,
    nucChannel,
    num2str,
    posPerCondition,
    readStack,
    sprintf,
    warnings,
    xres,
    yres,
    zres,
):
    # self-stitched: channels are split, one file per position and channel
    if sorted(dataDir.glob("stitched*.tif")):
        filenameFormat = "stitched_p%.4d_w%.4d_t%.4d.tif"
        xsectfname_prefix_format = "stitched_p%.4d"
    else:
        # MATLAB leaves the Dragonfly FusionStitcher route unfinished ('% FINISH')
        raise NotImplementedError(
            "only self-stitched files (stitched*.tif) are supported"
        )

    manMeta = {
        "nucChannel": nucChannel,
        "channelLabel": channelLabel,
        "conditions": conditions,
        "nChannels": len(channelLabel),
        "zres": zres,
        "xres": xres,
        "yres": yres,
        "nTime": 1,
        "nZslices": nZslices,
        "posPerCondition": np.full(len(conditions), posPerCondition, dtype=np.int64),
        "nPositions": posPerCondition * len(conditions),
    }

    # reload previous metadata or create new
    metafile = dataDir / "meta.mat"
    if metafile.exists():
        meta = Metadata.load(filename=metafile)
        print(f"loading meta file {metafile}")
    else:
        meta = Metadata.from_dataDir(dataDir=dataDir, manualMeta=manMeta)
        meta.save(filename=metafile)
        print(f"created meta file {metafile}")

    # the cells of each colony, from the quantification
    posfile = dataDir / "positions.mat"
    positions = Position.load(filename=posfile)
    print(f"loading positions file {posfile}")
    statsfile = dataDir / "stats.pkl"
    countfile = dataDir / "counts.pkl"

    # ratio between z and xy resolution
    scalefactor = meta.zres / meta.xres

    def conditionOf(_pi):
        """Condition (0-based) of position pi (0-based)."""
        return int(np.flatnonzero(_pi >= meta.conditionStartPos)[-1])

    def conditionPositions(_condi):
        """Positions (0-based) of condition condi (0-based)."""
        start = int(meta.conditionStartPos[_condi])
        return range(start, start + int(meta.posPerCondition[_condi]))

    def stackFile(_pi, _ci):
        """Stack of channel ci of position pi (0-based); the filtered one if it exists."""
        fullfname = dataDir / sprintf(filenameFormat, _pi, _ci, 0)
        filteredfname = (
            dataDir / "filtered" / ("stitched_filtered" + fullfname.name[8:])
        )
        if filteredfname.exists():
            print("using filtered stack")
            return filteredfname
        warnings.warn("no filtered stack", UserWarning, stacklevel=2)
        return fullfname

    def readZStack(fname):
        """Y x X x Z of a self-stitched stack: Bio-Formats reads its pages as time points."""
        stack = readStack(fullfname=fname)[:, :, 0]
        return stack[:, :, 0, :] if stack.shape[2] == 1 else stack[:, :, :, 0]

    def xsectName(_pi, _ci, index, direction):
        """Cross section of makeXsection: channel ci (0-based), first and last row or column."""
        span = num2str([index[0], index[-1]])
        _prefix = sprintf(xsectfname_prefix_format, _pi)
        return dataDir / f"{_prefix}_{meta.channelLabel[_ci]}_{span}_{direction}z.png"

    def saturate(values, tol):
        """Clip values to their sorted values at ranks ceil(n*tol) and floor(n*(1-tol))."""
        values = np.array(values, dtype=np.float64)
        n = len(values)
        s = np.sort(values)
        lo, hi = (
            s[max(int(np.ceil(n * tol)), 1) - 1],
            s[int(np.floor(n * (1 - tol))) - 1],
        )
        # comparisons with NaN are false, as in MATLAB
        values[values < lo] = lo
        values[values > hi] = hi
        return values

    def centerOf(_position):
        """Colony center (x, y), 0-based pixels."""
        return np.asarray(_position.center, dtype=np.float64).reshape(-1, 2)[0]

    def radialDistance(_position):
        """Distance of each cell to the colony center, pixels."""
        return np.sqrt(
            np.sum((_position.cellData[0].XY - centerOf(_position)) ** 2, axis=1)
        )

    def cellZ(_position):
        """Z slice of each cell, 1-based as linkMasksInZ writes it."""
        return np.ravel(_position.cellData[0].extra["Z"]).astype(np.float64)

    return (
        cellZ,
        centerOf,
        conditionOf,
        conditionPositions,
        countfile,
        filenameFormat,
        manMeta,
        meta,
        posfile,
        positions,
        radialDistance,
        readZStack,
        saturate,
        scalefactor,
        stackFile,
        statsfile,
        xsectName,
        xsectfname_prefix_format,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clean up stacks of specific positions

    Background subtraction, intensity correction along z and a median filter per slice, written to `filtered/`. The cells below use the filtered stacks where they exist.
    """)


@app.cell
def _(cleanupStack, dataDir, filenameFormat, sprintf):
    zcorrection = True
    zcorrfactor = [1.02, 1.02, 1, 1]
    mediansize = [5, 5]
    # 0-based positions to clean up (MATLAB runs them with parfor)
    cleanupPositions = [2, 5, 10]

    for _pi in cleanupPositions:
        cleanupStack(
            dataDir,
            sprintf(filenameFormat, _pi, 0, 0),
            zcorrection,
            zcorrfactor,
            mediansize,
        )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cross sections of the channels
    """)


@app.cell
def _(
    dataDir,
    makeXsection,
    meta,
    np,
    plt,
    readZStack,
    sprintf,
    stackFile,
    xsectfname_prefix_format,
):
    # 0-based positions to make cross sections of; the first sets the contrast limits
    pList = [8]
    # rows (and columns) of the cross sections (0-based), change if preferred
    yinds = [range(1349, 1360)]
    # channels (0-based) of the color image
    RGBset = [2]
    tol = np.tile([0.01, 0.995], (meta.nChannels, 1))

    IlimX = None
    for count, _pi in enumerate(pList):
        # self-stitched (channels split)
        _img = np.stack(
            [readZStack(stackFile(_pi, _ci)) for _ci in range(meta.nChannels)], axis=2
        )
        _xsectfname_prefix = dataDir / sprintf(xsectfname_prefix_format, _pi)
        for direction in ("x", "y"):
            for index in yinds:
                xoptions = {
                    "tol": tol,
                    "index": list(index),
                    "RGBset": RGBset,
                    "color": "GM",
                    "direction": direction,
                }
                if count == 0:
                    print("setting Ilim")
                    IlimX = makeXsection(_img, _xsectfname_prefix, meta, xoptions)
                else:
                    makeXsection(
                        _img, _xsectfname_prefix, meta, {**xoptions, "Ilim": IlimX}
                    )
                plt.close()
    return pList, yinds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Initial QC

    ### Cross sections of the segmentation
    """)


@app.cell
def _(
    dataDir,
    filenameFormat,
    imadjust,
    imwrite,
    loadmat,
    makeSegmentationCrossSection,
    meta,
    np,
    pList,
    plt,
    readZStack,
    sprintf,
    stackFile,
    stitchedlim,
    xsectfname_prefix_format,
    yinds,
):
    # the positions and rows of the cross sections above
    # margin (rows) around the cross section that holds all of its cells
    ymarg = 13

    for _pi in pList:
        _ci = meta.nucChannel
        # load image data
        nucimg = readZStack(stackFile(_pi, _ci))

        # load segmentation: masks(i).nucmask are 1-based column-major pixel indices
        _prefix = sprintf(filenameFormat, _pi, _ci, 0)[:-4]
        masks = loadmat(dataDir / f"{_prefix}_masks.mat", simplify_cells=True)
        nucmasks = (
            masks["masks"] if isinstance(masks["masks"], list) else [masks["masks"]]
        )
        flat = np.zeros(masks["bgmask"].size, dtype=np.uint16)
        for _i, nucmask in enumerate(nucmasks):
            flat[np.atleast_1d(nucmask["nucmask"]).astype(np.int64) - 1] = _i + 1
        _label = flat.reshape(masks["bgmask"].shape, order="F")

        # change yinds and xinds if preferred
        _i = 0
        xinds = np.arange(nucimg.shape[1])
        _yind = np.arange(yinds[_i][0] - ymarg, yinds[_i][-1] + ymarg + 1)
        segRes = makeSegmentationCrossSection(nucimg, _label, meta, _yind, xinds)
        plt.close()
        _xsectfname_prefix = sprintf(xsectfname_prefix_format, _pi)
        span = f"{_yind[0]} {_yind[-1]}"
        imwrite(
            segRes["segoverlay"],
            dataDir / f"{_xsectfname_prefix}_segmentation_{span}_yz.png",
        )

        plt.figure()
        MIP = nucimg.max(axis=2)
        plt.imshow(imadjust(MIP, stitchedlim(MIP)), cmap="gray")
        y = [min(yinds[_i]), max(yinds[_i])]
        plt.plot([xinds.min(), xinds.max()], y, color="r", linewidth=2)
        plt.axis("off")
        plt.savefig(
            dataDir / f"{_xsectfname_prefix}segmentationXsection_overview_{span}_yz.png"
        )
        plt.show()
    return (ymarg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cell centers on the segmentation cross section
    """)


@app.cell
def _(
    Image,
    cellZ,
    dataDir,
    np,
    plt,
    positions,
    scalefactor,
    sprintf,
    xsectfname_prefix_format,
    yinds,
    ymarg,
):
    # 0-based position with a segmentation cross section, and the cross section
    xsectPosition = 8
    _i = 0

    _yind = range(yinds[_i][0] - ymarg, yinds[_i][-1] + ymarg + 1)
    _prefix = sprintf(xsectfname_prefix_format, xsectPosition)
    _xsect = np.asarray(
        Image.open(dataDir / f"{_prefix}_segmentation_{_yind[0]} {_yind[-1]}_yz.png")
    )

    # in y range
    _XY = positions[xsectPosition].cellData[0].XY
    _inyrange = (_XY[:, 1] < yinds[_i][-1] + ymarg) & (_XY[:, 1] > yinds[_i][0] - ymarg)
    # z is flipped in the cross section image so we have to flip the coordinate too
    _Z = _xsect.shape[0] - cellZ(positions[xsectPosition])[_inyrange] * scalefactor
    _X = _XY[_inyrange, 0]

    plt.figure()
    plt.imshow(_xsect)
    plt.scatter(_X, _Z, s=100, c="r", marker=".")
    plt.axis("off")
    plt.show()
    return (xsectPosition,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Quantification on a channel cross section
    """)


@app.cell
def _(
    Image,
    cellZ,
    mat2gray,
    np,
    plt,
    positions,
    saturate,
    scalefactor,
    xsectName,
    xsectPosition,
    yinds,
    ymarg,
):
    # channel (0-based) to overlay on the cross section of xsectPosition
    overlayChannel = 2
    # fraction of cells to saturate at each end
    overlayTol = 0.01

    _i = 0
    _xsect = np.asarray(
        Image.open(xsectName(xsectPosition, overlayChannel, yinds[_i], "y"))
    )
    _XY = positions[xsectPosition].cellData[0].XY
    _inyrange = (_XY[:, 1] < yinds[_i][-1] + ymarg) & (_XY[:, 1] > yinds[_i][0] - ymarg)
    _Z = _xsect.shape[0] - cellZ(positions[xsectPosition])[_inyrange] * scalefactor
    _X = _XY[_inyrange, 0]

    _C = mat2gray(
        saturate(
            positions[xsectPosition].cellData[0].nucLevel[:, overlayChannel], overlayTol
        )
    )

    plt.figure()
    plt.imshow(mat2gray(_xsect), cmap="gray")
    plt.scatter(_X, _Z, s=300, c=_C[_inyrange], marker=".")
    plt.axis("off")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Quantification on the MIP
    """)


@app.cell
def _(
    conditionOf,
    conditions,
    dataDir,
    imadjust,
    meta,
    np,
    plt,
    positions,
    saturate,
    stretchlim,
):
    # 0-based positions to check
    piSerious = [0]
    # channel (0-based) to check
    checkChannel = 3
    # 'nuc', 'cyto' or 'NCratio'
    checkOPT = "nuc"
    # fraction of pixels and cells to saturate at each end
    checkTol = 0.01

    for _pi in piSerious:
        _condi = conditionOf(_pi)
        _img = positions[_pi].loadImage(dataDir, checkChannel, 0).max(axis=2)
        # saturate all pixels according to tol
        imgGREY = imadjust(_img, stretchlim(_img, [checkTol, 1 - checkTol]))

        _cellData = positions[_pi].cellData[0]
        cNuc = _cellData.nucLevel[:, checkChannel] - _cellData.background[checkChannel]
        cCyt = _cellData.cytLevel[:, checkChannel] - _cellData.background[checkChannel]
        z = {"nuc": cNuc, "cyto": cCyt, "NCratio": cNuc / cCyt}[checkOPT]

        # saturate all cells according to tol
        z = saturate(z, checkTol)
        z = (z - z.min()) / (z.max() - z.min())

        plt.figure()
        plt.imshow(imgGREY, cmap="gray")
        _XY = _cellData.XY
        plt.scatter(_XY[:, 0], _XY[:, 1], s=50, c=np.repeat(z[:, None], 3, axis=1))
        plt.axis("off")
        plt.title(f"Intensity in {meta.channelLabel[checkChannel]}")
        plt.savefig(
            dataDir
            / f"Intensity_check_{meta.channelLabel[checkChannel]}_{conditions[_condi]}_Pos{_pi}.jpg"
        )
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Markers and density in 3-D (MP only)

    ### Cell centers in polar coordinates on a cross section
    """)


@app.cell
def _(
    Image,
    cellZ,
    centerOf,
    np,
    plt,
    positions,
    radialDistance,
    scalefactor,
    xsectName,
    yinds,
):
    # 0-based position, channel of its cross section, and the cross section
    polarPosition = 4
    polarChannel = 0
    _i = 0

    xsectPolar = np.asarray(
        Image.open(xsectName(polarPosition, polarChannel, yinds[_i], "y"))
    )
    # height of the cross section, for the plots below
    polarHeight = xsectPolar.shape[0]

    # z is flipped in the cross section image so we have to flip the coordinate too
    _Z = polarHeight - cellZ(positions[polarPosition]) * scalefactor
    _R = radialDistance(positions[polarPosition])

    plt.figure()
    plt.imshow(xsectPolar, cmap="gray")
    _center = centerOf(positions[polarPosition])
    plt.scatter(_center[0] + _R, _Z, s=10, c="r", marker=".")
    plt.scatter(_center[0] - _R, _Z, s=10, c="r", marker=".")
    plt.axis("off")
    plt.show()
    return (polarHeight,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cells in (r, z), colored by colony
    """)


@app.cell
def _(
    Rmarg,
    cellZ,
    cleanSubplot,
    conditionPositions,
    dataDir,
    lines,
    meta,
    np,
    plt,
    polarHeight,
    positions,
    radialDistance,
    scalefactor,
):
    # condition (0-based) to show
    colonyCondition = 2

    colonyColors = lines(6)
    plt.figure()
    for _i, _pi in enumerate(conditionPositions(colonyCondition)):
        _Z = polarHeight - cellZ(positions[_pi]) * scalefactor
        _R = radialDistance(positions[_pi])
        plt.scatter(_R, polarHeight - _Z, s=10, color=colonyColors[_i], marker=".")
        plt.scatter(-_R, polarHeight - _Z, s=10, color=colonyColors[_i], marker=".")
        print(f"{_pi} ncells: {len(_R)}")
    plt.legend(["1", "2", "3", "4"])
    plt.gca().set_aspect("equal")
    plt.ylim(0, 240)
    plt.xlim(-np.max(_R + Rmarg), np.max(_R + Rmarg))
    cleanSubplot()
    plt.savefig(
        dataDir / f"radialScatter_colonies_{meta.conditions[colonyCondition]}.png"
    )
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cells in (r, z), colored by marker
    """)


@app.cell
def _(
    Rmarg,
    cellZ,
    cleanSubplot,
    conditionPositions,
    dataDir,
    meta,
    np,
    plt,
    polarHeight,
    positions,
    radialDistance,
    saturate,
    scalefactor,
):
    # condition and channels (0-based) to show
    markerCondition = 1
    markerChannelsRZ = [1, 2, 3]
    # fraction of cells to saturate at each end
    markerTol = 0.01

    for _ci in markerChannelsRZ:
        plt.figure()
        for _pi in conditionPositions(markerCondition):
            _Z = polarHeight - cellZ(positions[_pi]) * scalefactor
            _R = radialDistance(positions[_pi])
            _C = saturate(positions[_pi].cellData[0].nucLevel[:, _ci], markerTol)
            plt.scatter(_R, polarHeight - _Z, s=10, c=_C, marker=".")
            plt.scatter(-_R, polarHeight - _Z, s=10, c=_C, marker=".")
        plt.gca().set_aspect("equal")
        plt.ylim(0, 200)
        plt.xlim(-np.max(_R + Rmarg), np.max(_R + Rmarg))
        cleanSubplot()
        plt.savefig(
            dataDir
            / f"radialScatter_{meta.channelLabel[_ci]}_{meta.conditions[markerCondition]}.png"
        )
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cells in (r, z), colored by cell density
    """)


@app.cell
def _(
    Rmarg,
    cellZ,
    cleanSubplot,
    interp2,
    ksdensity,
    np,
    plt,
    positions,
    radialDistance,
    saturate,
    scalefactor,
):
    # 0-based position
    densityPosition = 9
    # fraction of cells to saturate at each end
    densityTol = 0.01

    _Z = cellZ(positions[densityPosition]) * scalefactor
    _R = radialDistance(positions[densityPosition])

    # kernel density over (r, z) on its default 30 x 30 grid, interpolated at the cells
    _f, _xi, __ = ksdensity(
        np.column_stack([_R, _Z]), Support="positive", Bandwidth=0.15
    )
    _npts = round(np.sqrt(_xi.shape[0]))
    Xi = _xi[:, 0].reshape((_npts, _npts), order="F")
    _Zi = _xi[:, 1].reshape((_npts, _npts), order="F")
    _F = _f.reshape((_npts, _npts), order="F")
    densityCells = saturate(interp2(Xi, _Zi, _F, _R, _Z), densityTol)

    plt.figure()
    plt.scatter(_R, _Z, s=15, c=densityCells)
    cleanSubplot()
    plt.gca().set_aspect("equal")
    plt.ylim(_Z.min(), _Z.max())
    plt.xlim(0, np.max(_R + Rmarg))
    plt.yticks([0, _Z.max()])
    plt.show()
    return (densityPosition,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cell density over the cross section
    """)


@app.cell
def _(
    cellZ,
    densityPosition,
    interp2,
    ksdensity,
    matlabRound,
    np,
    plt,
    positions,
    radialDistance,
    scalefactor,
):
    Zdens = cellZ(positions[densityPosition]) * scalefactor
    Rdens = radialDistance(positions[densityPosition])

    _f, _xi, __ = ksdensity(
        np.column_stack([Rdens, Zdens]), Support="positive", Bandwidth=0.15
    )
    _npts = round(np.sqrt(_xi.shape[0]))
    Ri = _xi[:, 0].reshape((_npts, _npts), order="F")
    _Zi = _xi[:, 1].reshape((_npts, _npts), order="F")
    _F = _f.reshape((_npts, _npts), order="F")

    # 1-based pixel grid of the cross section, as MATLAB's meshgrid(1:round(max(R)), ...)
    nR = int(matlabRound(np.asarray(Rdens.max())))
    nZ = int(matlabRound(np.asarray(Zdens.max())))
    Rg, Zg = np.meshgrid(np.arange(1, nR + 1), np.arange(1, nZ + 1))
    densityGrid = interp2(Ri, _Zi, _F, Rg, Zg)

    plt.figure()
    plt.imshow(
        np.flipud(densityGrid), cmap="turbo", extent=(0.5, nR + 0.5, nZ + 0.5, 0.5)
    )
    plt.scatter(Rdens, nZ - Zdens, s=20, c="k", marker=".")
    plt.axis("off")
    plt.show()
    return Rdens, Rg, Zdens, Zg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Marker level over the cross section
    """)


@app.cell
def _(
    Rdens,
    Rg,
    Zdens,
    Zg,
    densityPosition,
    plt,
    positions,
    scatteredInterpolant,
):
    # channel (0-based) to interpolate over the grid above
    expressionChannel = 2

    _C = positions[densityPosition].cellData[0].nucLevel[:, expressionChannel]
    # linear inside the cells' convex hull, extended linearly outside it (MATLAB's default)
    expression = scatteredInterpolant(Rdens, Zdens, _C, Rg, Zg)

    plt.figure()
    plt.imshow(expression, cmap="gray")
    plt.axis("off")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clean up positions and show the cells
    """)


@app.cell
def _(
    conditionOf,
    conditions,
    dataDir,
    imageType,
    mat2gray,
    meta,
    np,
    plt,
    positions,
    radialDistance,
):
    # show the cells marked bad on each position
    checkPos = True
    # remove the bad cells from positions
    posCLEANUP = False
    # channel (0-based) to clean up by
    cleanupChannel = 0
    stdFOLD = 2

    badidxPos = []
    badidxCon = [np.zeros(0, dtype=bool) for __ in conditions]
    for _pos, _position in enumerate(positions):
        _condi = conditionOf(_pos)
        _cellData = _position.cellData[0]
        background = _cellData.background
        nucLevel = _cellData.nucLevel[:, cleanupChannel] - background[cleanupChannel]
        nucArea = np.asarray(_cellData.nucArea).reshape(len(nucLevel), -1)[:, 0]

        mean, sd = nucLevel.mean(), nucLevel.std(ddof=1)
        # throw out brightest DAPI (dying/dead cells)
        bad = nucLevel > mean + stdFOLD * sd
        # throw out darkest DAPI (usually segmentation error)
        bad |= nucLevel < mean - stdFOLD * sd
        # throw out cells with too small nucArea, also can use nucAxis, nucCircularity etc
        bad |= nucArea < nucArea.mean() - stdFOLD * nucArea.std(ddof=1)
        if imageType == "MP":
            # throw out cells outside the colony edges
            bad |= radialDistance(_position) * meta.xres > _position.radiusMicron
        badidxPos.append(bad)
        if not posCLEANUP:
            badidxCon[_condi] = np.concatenate([badidxCon[_condi], bad])

        if checkPos:  # check how clean up works
            plt.figure()
            _img = _position.loadImage(dataDir, cleanupChannel, 0).max(axis=2)
            plt.imshow(mat2gray(_img, (150, 4000)), cmap="gray")
            _XY = _cellData.XY
            plt.scatter(_XY[:, 0], _XY[:, 1], s=7, c="c")
            plt.scatter(_XY[bad, 0], _XY[bad, 1], s=7, c="m")
            plt.axis("off")
            plt.savefig(dataDir / f"CLEAN UP position{_pos}.png")
            plt.show()

        if posCLEANUP:  # throw out bad cells
            _position.ncells = _position.ncells - bad.sum()
            for field in (
                "cytMaskArea",
                "cytLevel",
                "NCratio",
                "XY",
                "nucArea",
                "nucOrientation",
                "nucMajorAxis",
                "nucMinorAxis",
                "nucCircularity",
                "nucZ",
                "nucLevel",
            ):
                value = getattr(_cellData, field)
                if value is not None:
                    setattr(_cellData, field, value[~bad])
            badidxCon[_condi] = np.concatenate([badidxCon[_condi], bad[~bad]])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Population statistics, thresholds and histograms
    """)


@app.cell
def _(
    cellStats,
    channelLabel,
    dataDir,
    meta,
    pickle,
    plt,
    positions,
    statsfile,
):
    stats = cellStats.from_positions(
        allPositions=positions,
        meta=meta,
        markerChannels=positions[0].dataChannels.tolist(),
    )
    # automatically get thresholds (sklearn mixtures, see D22 in docs/design.md)
    confidence = 0.95
    thresholdConditions = list(range(len(meta.conditions)))
    whichthreshold = None
    stats.getThresholds(
        confidence=confidence,
        conditions=thresholdConditions,
        whichthreshold=whichthreshold,
    )

    # make the nuclear level histograms channel by channel
    histConditions = list(range(len(meta.conditions)))
    tolerance = 0.01
    nbins = 50
    stats.makeHistograms(nbins, tolerance)
    for channelIdx in range(len(channelLabel)):
        plt.figure()
        stats.plotDistributionComparison(
            {
                "channelIndex": channelIdx,
                "cytoplasmic": False,
                "cumulative": False,
                "time": 0,
                "conditionIdx": histConditions,
                "titlestr": meta.channelLabel[channelIdx],
            }
        )
        plt.savefig(dataDir / f"{meta.channelLabel[channelIdx]}_dist.png")
        plt.show()

    with open(statsfile, "wb") as _f:
        pickle.dump(stats, _f)
    return (stats,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Combined histograms channel by channel

    If thresholding manually, use these as a reference.
    """)


@app.cell
def _(channelLabel, conditions, dataDir, meta, np, plt, stats):
    nucLevelCombined = np.vstack(
        [stats.nucLevel[_i][0] for _i in range(len(conditions))]
    )
    for _i, _label in enumerate(channelLabel):
        plt.figure()
        plt.hist(nucLevelCombined[:, _i], bins="auto")
        plt.xlabel("Intensity")
        plt.ylabel("Population")
        plt.title(f"{_label} All")
        plt.savefig(dataDir / f"{meta.channelLabel[_i]}_tot_dist.jpg")
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sample QC plot

    Scatter plots of different samples in the same condition should look similar.
    """)


@app.cell
def _(np, plt, stats):
    # condition and two channels to compare (0-based)
    qcCondition = 0
    qcChannels = (1, 2)

    _X = stats.nucLevel[qcCondition][0][:, qcChannels[0]]
    _Y = stats.nucLevel[qcCondition][0][:, qcChannels[1]]
    _X = np.log(1 + _X / _X.mean())
    _Y = np.log(1 + _Y / _Y.mean())
    plt.figure()
    plt.scatter(_X, _Y, s=10, c=stats.sample[qcCondition][0])
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial intensity profiles (MP only)
    """)


@app.cell
def _(dataDir, meta, np, plotRadialProfiles, plt, radii, stats):
    # 1. set 'nucChannels' 'cytChannels' 'ratioChannels' (0-based) to plot different values
    # 2. default interpmethod is 'linear', method 'nearest' is for sparse colony center
    # 3. stdMethod: 'perColony' 'neighborCells', usually perColony gives less STD
    radialOptions = {
        "nucChannels": [1, 2, 3],
        "normalize": True,
        "std": True,
        "FontSize": 15,
        "legend": True,
        "pointsPerBin": 200,
        "interpmethod": "nearest",
        "stdMethod": "perColony",
        "log1p": False,
    }
    # conditions (0-based) to plot
    conditionindices = [2]

    def columnRange(profile, previous):
        """Column minima and maxima of a profile, ignoring NaN, combined with previous."""
        profile = np.asarray(profile, dtype=np.float64)
        if profile.size == 0:
            return previous
        lo, hi = np.fmin.reduce(profile, axis=0), np.fmax.reduce(profile, axis=0)
        if previous is None:
            return lo, hi
        return np.fmin(lo, previous[0]), np.fmax(hi, previous[1])

    # first round without normalization, to collect the overall min and max
    res = {}
    ranges = {"nuc": None, "cyt": None, "ratio": None}
    for _condi in conditionindices:
        plt.figure()
        res[_condi] = plotRadialProfiles(
            stats,
            meta,
            {
                **radialOptions,
                "normalize": False,
                "conditionIdx": _condi,
                "colonyRadius": radii[_condi],
            },
        )
        for _kind in ranges:
            ranges[_kind] = columnRange(res[_condi][f"{_kind}_profile"], ranges[_kind])
    plt.close("all")

    # second round with normalization
    for _kind in ranges:
        if ranges[_kind] is not None:
            radialOptions[f"{_kind}limits"] = np.column_stack(ranges[_kind])
    labels = "".join(meta.channelLabel)
    for _condi in conditionindices:
        plt.figure()
        res[_condi] = plotRadialProfiles(
            stats,
            meta,
            {**radialOptions, "conditionIdx": _condi, "colonyRadius": radii[_condi]},
        )
        plt.xlim(0, radii[_condi])
        plt.gca().set_box_aspect(1)
        plt.title(meta.conditions[_condi])
        plt.savefig(dataDir / f"radialProfile_{labels}_{meta.conditions[_condi]}.png")
        res[_condi]["datatable"].to_csv(
            dataDir / f"radialProfile_{labels}_{meta.conditions[_condi]}.csv",
            index=False,
        )
        plt.close()
    return columnRange, conditionindices, radialOptions, res


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial intensity, conditions combined
    """)


@app.cell
def _(
    cleanSubplot,
    conditionindices,
    dataDir,
    lines,
    meta,
    np,
    plt,
    radialOptions,
    res,
):
    combinedColors = lines(len(conditionindices))

    def plotCombined(_kind, errField, _channel, ylim, ylabel):
        """Profiles of one channel of all conditionindices, with their std bands."""
        plt.figure()
        _legendstr = []
        for _i, _condi in enumerate(conditionindices):
            plt.plot(
                res[_condi]["r"],
                res[_condi][f"{_kind}_profile"][:, _channel],
                linewidth=2,
                color=combinedColors[_i],
            )
            _legendstr.append(
                f"{meta.conditions[_condi]} {meta.channelLabel[_channel]}"
            )
        for _i, _condi in enumerate(conditionindices):
            profile = res[_condi][f"{_kind}_profile"][:, _channel]
            err = res[_condi][errField][:, _channel]
            r = np.asarray(res[_condi]["r"])
            good = ~np.isnan(profile + err)
            plt.fill(
                np.concatenate([r[good], r[good][::-1]]),
                np.concatenate([(profile + err)[good], (profile - err)[good][::-1]]),
                color=combinedColors[_i],
                alpha=0.2,
                edgecolor="none",
            )
        plt.xlim(0, 350)
        plt.ylim(*ylim)
        plt.xlabel("edge distance ( um )")
        plt.ylabel(ylabel)
        cleanSubplot(26, 2)
        plt.gca().set_box_aspect(1)
        return _legendstr

    intensityLabel = "log( intensity )" if radialOptions["log1p"] else "intensity"
    for _channel in radialOptions["nucChannels"]:
        plotCombined("nuc", "nuc_profile_colstd", _channel, (0, 1.25), intensityLabel)
        plt.savefig(
            dataDir / f"radialintensity_combine_{meta.channelLabel[_channel]}.png"
        )
        plt.show()

    # cytoplasmic channels, if plotted
    for _channel in radialOptions.get("cytChannels", []):
        plotCombined("cyt", "cyt_profile_colstd", _channel, (0, 1.25), intensityLabel)
        plt.savefig(
            dataDir / f"radialintensity_combine_{meta.channelLabel[_channel]}.png"
        )
        plt.show()

    # ratio channels, if plotted
    for _channel in radialOptions.get("ratioChannels", []):
        _legendstr = plotCombined(
            "ratio",
            "ratio_profile_std",
            _channel,
            (-0.1, 1.5),
            "log( intensity )" if radialOptions["log1p"] else "N:C intensity",
        )
        plt.legend(_legendstr, fontsize=15, loc="best")
        plt.savefig(
            dataDir / f"radialintensity_combine_{meta.channelLabel[_channel]}.png"
        )
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial profiles of single colonies (MP only)
    """)


@app.cell
def _(
    cellStats,
    columnRange,
    copy,
    dataDir,
    manMeta,
    meta,
    np,
    plotRadialProfiles,
    plt,
    positions,
    radii,
):
    # 1. set 'nucChannels' 'cytChannels' 'ratioChannels' (0-based) to plot different values
    # 2. default interpmethod is 'linear', 'nearest' is for sparse colony center
    # 3. stdMethod: 'perColony' 'neighborCells', usually perColony gives less STD
    # 4. decrease pointsPerBin when you analyze a single colony
    posList = [0, 4, 8]
    # 1 - normalize individually; 2 - normalize according to all positions
    norMethodPos = 1
    opOptions = {
        "nucChannels": [1, 2, 3],
        "ratioMode": "C:N",
        "normalize": False,
        "std": True,
        "FontSize": 15,
        "legend": True,
        "pointsPerBin": 100,
        "interpmethod": "nearest",
        "stdMethod": "perColony",
    }

    def colonyStats(_posidx):
        """Condition, metadata and cellStats of one colony as its own condition."""
        # the condition assuming posPerCondition colonies in each, as MATLAB
        _condi = _posidx // int(manMeta["posPerCondition"][0])
        metaOP = copy(meta)
        metaOP.conditions = [meta.conditions[_condi]]
        metaOP.posPerCondition = np.array([1], dtype=np.int64)
        statsOP = cellStats.from_positions(
            allPositions=[positions[_posidx]],
            meta=metaOP,
            markerChannels=positions[0].dataChannels.tolist(),
        )
        return _condi, metaOP, statsOP

    # first round without normalization, to collect the overall min and max
    opRanges = {"nuc": None, "cyt": None, "ratio": None}
    for _posidx in posList:
        _condi, metaOP, statsOP = colonyStats(_posidx)
        plt.figure()
        resOP = plotRadialProfiles(
            statsOP,
            metaOP,
            {**opOptions, "conditionIdx": 0, "colonyRadius": radii[_condi]},
        )
        for _kind in opRanges:
            opRanges[_kind] = columnRange(resOP[f"{_kind}_profile"], opRanges[_kind])
    plt.close("all")

    if norMethodPos == 2:
        for _kind in opRanges:
            if opRanges[_kind] is not None:
                opOptions[f"{_kind}limits"] = np.column_stack(opRanges[_kind])

    opOptions["normalize"] = True  # set normalization here

    resOPall = []
    for _posidx in posList:
        _condi, metaOP, statsOP = colonyStats(_posidx)
        plt.figure()
        resOP = plotRadialProfiles(
            statsOP,
            metaOP,
            {**opOptions, "conditionIdx": 0, "colonyRadius": radii[_condi]},
        )
        resOPall.append(resOP)
        plt.ylim(0, 1.1)
        plt.xlim(0, radii[_condi])
        plt.gca().set_box_aspect(1)
        plt.title(f"{meta.conditions[_condi]} Pos{_posidx}")
        plt.savefig(
            dataDir
            / f"radialProfileOP_{''.join(meta.channelLabel)}_{meta.conditions[_condi]}_Pos{_posidx}.png"
        )
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Subpopulation on the MIP, and thresholds

    Saves the thresholds in `positions.mat` and `stats.pkl`.
    """)


@app.cell
def _(
    Position,
    Rmarg,
    centerOf,
    dataDir,
    imadjust,
    imageType,
    meta,
    np,
    pickle,
    plt,
    posfile,
    positions,
    stats,
    statsfile,
    stitchedlim,
):
    # condition and colony in it (0-based)
    subCondition = 0
    subColony = 3
    # channels (0-based) to show
    subChannels = [1]
    s = 30

    _pi = int(meta.conditionStartPos[subCondition]) + subColony
    # use automatic thresholds; or set them manually, e.g. [0, 500, 500, 400]
    channelThresholds = np.array([0, *stats.thresholds[1:4]], dtype=np.float64)

    _cellData = positions[_pi].cellData[0]
    _positive = [
        _cellData.nucLevel[:, _i] - _cellData.background[_i] > channelThresholds[_i]
        for _i in range(meta.nChannels)
    ]
    for _ci in subChannels:
        _img = positions[_pi].loadImage(dataDir, _ci, 0).max(axis=2)
        _img = imadjust(_img, stitchedlim(_img))
        _center = centerOf(positions[_pi])
        if imageType == "MP":
            _Y, _X = np.mgrid[: _img.shape[0], : _img.shape[1]]
            _R = np.sqrt((_X - _center[0]) ** 2 + (_Y - _center[1]) ** 2)
            mask = positions[_pi].radiusPixel + Rmarg / meta.xres < _R
            _img[mask] = _img.max()

        plt.figure()
        plt.imshow(_img, cmap="gray")
        _XY = _cellData.XY[_positive[_ci]]
        plt.scatter(_XY[:, 0], _XY[:, 1], s=s, c="r")
        if imageType == "MP":
            plt.scatter(*_center, s=500, c="g", marker=".")
        plt.axis("off")
        plt.title(meta.channelLabel[_ci])
        plt.savefig(dataDir / f"subpopulation_{meta.channelLabel[_ci]}_Pos{_pi}.jpg")
        plt.show()

    # save new manually adjusted thresholds
    for _position in positions:
        _position.cellData[0].extra["channelThresholds"] = channelThresholds.copy()
    Position.save(filename=posfile, positions=positions)
    stats.thresholds = channelThresholds.copy()
    with open(statsfile, "wb") as _f:
        pickle.dump(stats, _f)
    return (channelThresholds,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Subpopulation on an x cross section
    """)


@app.cell
def _(
    Image,
    cellZ,
    channelThresholds,
    mat2gray,
    meta,
    np,
    plt,
    positions,
    scalefactor,
    xsectName,
    yinds,
    ymarg,
):
    # 0-based position with an x cross section, and the channel to check
    subXZPosition = 0
    subXZChannel = 2

    _i = 0
    _xsect = np.asarray(
        Image.open(xsectName(subXZPosition, subXZChannel, yinds[_i], "x"))
    )
    _cellData = positions[subXZPosition].cellData[0]
    _XY = _cellData.XY
    _inyrange = (_XY[:, 1] < yinds[_i][-1] + ymarg) & (_XY[:, 1] > yinds[_i][0] - ymarg)
    _Z = _xsect.shape[0] - cellZ(positions[subXZPosition])[_inyrange] * scalefactor
    _X = _XY[_inyrange, 0]

    _positive = [
        _cellData.nucLevel[:, _i] - _cellData.background[_i] > channelThresholds[_i]
        for _i in range(meta.nChannels)
    ]
    idx = _positive[subXZChannel][_inyrange]

    plt.figure()
    plt.imshow(mat2gray(_xsect), cmap="gray")
    plt.scatter(_X[idx], _Z[idx], s=300, c="r", marker=".")
    plt.axis("off")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Probability of being positive over r and z (MP only)
    """)


@app.cell
def _(
    conditionPositions,
    dataDir,
    meta,
    plotRadialPositive2D,
    plt,
    positions,
    stats,
):
    # condition (0-based)
    radpos2DCondition = 2
    # channels (0-based) in the colors of 'color'
    radpos2DOptions = {
        "half": True,
        "color": "CMY",
        "channels": [1, 2, 3],
        "flip": False,
    }

    _pos = [positions[_pi] for _pi in conditionPositions(radpos2DCondition)]
    radpos2Dplot = plotRadialPositive2D(_pos, meta, stats.thresholds, radpos2DOptions)
    name = f"radialpositive2D_{meta.conditions[radpos2DCondition]}"
    plt.savefig(dataDir / f"{name}_{radpos2DOptions['color']}.png")
    radpos2Dplot["dataTable"].to_csv(dataDir / f"{name}.csv", index=False)
    # MATLAB: export_fig
    plt.savefig(dataDir / f"{name}_{radpos2DOptions['color']}.pdf")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Colony shape of each condition
    """)


@app.cell
def _(
    cleanSubplot,
    conditionPositions,
    meta,
    np,
    plt,
    positions,
    radialPositive2D,
    stats,
):
    overlayOptions = {"half": True}

    radpos2Dall = []
    for _condi in range(len(meta.conditions)):
        _pos = [positions[_pi] for _pi in conditionPositions(_condi)]
        radpos2Dall.append(
            radialPositive2D(_pos, meta, stats.thresholds, overlayOptions)
        )

    plt.figure()
    fs = 14
    lw = 2
    # gray levels from dark to light gray, darkest last
    grayColors = np.linspace(0, 1, len(meta.conditions) + 1)[-2::-1]
    for _condi in range(len(meta.conditions)):
        # MATLAB's 1-based pixel coordinates
        _B = radpos2Dall[_condi]["boundaries"][0] + 1.0
        if not overlayOptions["half"]:
            _B[:, 1] = _B[:, 1] - radpos2Dall[_condi]["Rmax"]
        else:
            _B = _B[(_B[:, 0] > 1) & (_B[:, 1] > 1)]
        plt.plot(
            np.concatenate([_B[:, 1], -_B[::-1, 1], _B[:1, 1]]) * meta.xres,
            np.concatenate([_B[:, 0], _B[::-1, 0], _B[:1, 0]]) * meta.xres,
            "-",
            linewidth=lw,
            color=[grayColors[_condi]] * 3,
        )
    cleanSubplot(fs, lw)
    plt.gca().set_aspect("equal")
    plt.axis("off")
    plt.ylim(0, 1.1 * radpos2Dall[-1]["Zmax"] * meta.xres)
    plt.xlim(-radpos2Dall[-1]["Rmax"] * meta.xres, radpos2Dall[-1]["Rmax"] * meta.xres)
    plt.legend(
        meta.conditions, loc="upper center", ncol=len(meta.conditions), frameon=False
    )
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Intensity over r and z
    """)


@app.cell
def _(
    conditionPositions,
    dataDir,
    mat2gray,
    meta,
    np,
    plt,
    positions,
    radialPositive2D,
    radialProfile2D,
    stats,
):
    # condition (0-based)
    radprof2DCondition = 2
    radprof2DOptions = {"half": True}

    _pos = [positions[_pi] for _pi in conditionPositions(radprof2DCondition)]
    radpos2Dcomb = radialPositive2D(_pos, meta, stats.thresholds, radprof2DOptions)
    radprof2Dcomb = radialProfile2D(stats, meta, radprof2DCondition, radprof2DOptions)

    profile = radprof2Dcomb["nuc_profile"]
    DAPI = mat2gray(profile[:, :, 0])
    _R = mat2gray(profile[:, :, 1])
    G = mat2gray(profile[:, :, 2])
    _B = mat2gray(profile[:, :, 3])
    RGB = 1 - np.stack([DAPI + _R, DAPI + G, DAPI + _B], axis=2) / 2

    h, w = RGB.shape[:2]
    # one image pixel per screen pixel, as MATLAB's figure('Position', [0 0 w h])
    plt.figure(figsize=(w / 72, h / 72), dpi=72)
    plt.imshow(np.clip(RGB, 0, 1), origin="lower")
    boundary = radpos2Dcomb["boundaries"][0]
    if not radprof2DOptions["half"]:
        boundary[:, 1] = boundary[:, 1] - radpos2Dcomb["Rmax"]
    else:
        boundary = boundary[(boundary[:, 0] > 0) & (boundary[:, 1] > 0)]
    plt.plot(boundary[:, 1], boundary[:, 0], "-", linewidth=3, color="k")
    plt.axis("off")
    plt.savefig(
        dataDir / f"radialintensity2D_{meta.conditions[radprof2DCondition]}.png"
    )
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial probability of being positive, condition by condition (MP only)
    """)


@app.cell
def _(dataDir, meta, np, plt, radialPositive, stats):
    # marker channels (0-based) of the profiles
    stats.markerChannels = np.array([1, 2, 3], dtype=np.int64)
    # channel pairs (0-based) positive for both, e.g. [[1, 3], [1, 2], [2, 3]]
    combos = []
    radialPositiveOptions = {"edgeDistance": False}

    Pall, Pstdall, xall = [], [], []
    for _condi in range(len(meta.conditions)):
        plt.figure()
        P, x, Pstd = radialPositive(stats, _condi, meta, combos, radialPositiveOptions)
        Pall.append(P)
        Pstdall.append(Pstd)
        xall.append(x)
        plt.ylim(0, 1)
        plt.savefig(
            dataDir
            / f"radialpositive_{meta.conditions[_condi]}_{''.join(meta.channelLabel[1:])}.png"
        )
        plt.close()
    return Pall, Pstdall, xall


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial probability of being positive, channel by channel (MP only)
    """)


@app.cell
def _(
    Pall,
    Pstdall,
    cleanSubplot,
    conditions,
    dataDir,
    lines,
    meta,
    np,
    plt,
    xall,
):
    # channels (0-based) to plot
    positiveChannels = [1, 2, 3]

    positiveColors = lines(len(conditions))
    for _channel in positiveChannels:
        plt.figure()
        _handles, _legendstr = [], []
        for _condi in range(len(meta.conditions)):
            Pspe = Pall[_condi][_channel]
            Pstd_spe = Pstdall[_condi][_channel]
            xspe = np.asarray(xall[_condi])
            (_line,) = plt.plot(xspe, Pspe, linewidth=2, color=positiveColors[_condi])
            _handles.append(_line)
            _legendstr.append(
                f"{meta.conditions[_condi]} {meta.channelLabel[_channel]}"
            )
            good = ~np.isnan(Pspe)
            plt.fill(
                np.concatenate([xspe[good], xspe[good][::-1]]),
                np.concatenate(
                    [(Pspe + Pstd_spe)[good], (Pspe - Pstd_spe)[good][::-1]]
                ),
                color=positiveColors[_condi],
                alpha=0.2,
                edgecolor="none",
            )
        plt.xlim(0, np.max(xall[-1]))
        plt.xlabel("edge distance ( um )")
        plt.ylabel("positive fraction ")
        plt.legend(_handles, _legendstr, fontsize=15, loc="best")
        cleanSubplot(20, 2)
        plt.savefig(
            dataDir / f"radialpositive_combine_{meta.channelLabel[_channel]}.png"
        )
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Count populations
    """)


@app.cell
def _(
    conditions,
    countPopulations,
    countfile,
    dataDir,
    meta,
    pickle,
    positions,
    stats,
):
    # channels (0-based) of the combinations
    combo = [3, 2, 1]
    conditionsidx = list(range(len(conditions)))
    counts = countPopulations(positions, meta, stats, dataDir, combo, conditionsidx)
    with open(countfile, "wb") as _f:
        pickle.dump(counts, _f)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scatter plots
    """)


@app.cell
def _(dataDir, imageType, meta, np, plt, scatterMicropattern, stats, xall):
    for _condi in range(len(meta.conditions)):
        plt.close("all")
        scatterOptions = {
            # 1 - nuc, 2 - cyto, 3 - NCratio, 4 - CNratio
            "selectDisType": [1, 1, 1, 1],
            # re-define channelThresholds when plotting cyto or NCratio
            "channelThresholds": stats.thresholds,
            "showThreshold": [False, False, False, False],
            "minimal": True,
            "edgeDistance": False,
            "imageType": imageType,
            "conditionIdx": [_condi],
            # channel triples (0-based): x, y, color
            "channelCombos": [[3, 1, 2], [3, 2, 1], [2, 1, 3]],
            "axisLabel": meta.channelLabel,
            "channelMax": np.exp([3, 3, 3, 3]) - 1,  # xlim or ylim
            "log1p": [True, True, True, True],
            "conditionsCombined": False,
        }
        if imageType == "MP":
            scatterOptions["radiusMicron"] = np.max(xall[_condi])
        scatterMicropattern(stats, meta, dataDir, scatterOptions)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Channel combination pie (MP only)
    """)


@app.cell
def _(dataDir, micropatternPieVis, np, positions):
    pieOptions = {
        # channels (0-based) of the overlay and pie, and their order in the pie
        "channels": [1, 3],
        "pieOrder": [0, 1],
        # tolerances in original order of channels
        "tol": np.tile([0.1, 0.995], (4, 1)),
        "outsideMargin": 50,  # margin outside the disk shaped mask in pixels
        "radialMargin": 50,  # margin in disk shaped mask of colony in micron
        "scalebar": False,
        "color": "CMY",
    }
    # 0-based positions; the first position sets the lookup table
    posidxPie = range(12)

    IlimPie = None
    for _pi in posidxPie:
        if IlimPie is None:
            IlimPie = micropatternPieVis(dataDir, positions[_pi], pieOptions)
        else:
            micropatternPieVis(dataDir, positions[_pi], {**pieOptions, "Ilim": IlimPie})


@app.cell
def _(dataDir, micropatternPieVis, positions):
    # 0-based position
    piePosition = 0
    pie2Options = {
        "outsideMargin": 50,  # margin outside the disk shaped mask in pixels
        "radialMargin": 50,  # margin in disk shaped mask of colony in micron
        "color": "GM",
        "channels": [1, 3],
        "pieOrder": [0, 1],
    }
    micropatternPieVis(dataDir, positions[piePosition], pie2Options)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Multi-condition pie (MP only)
    """)


@app.cell
def _(dataDir, meta, micropatternPieVisConditions, np, positions):
    multiPieOptions = {
        "channels": [3, 1],
        # tolerances in original order of channels
        "tol": np.array([[0.01, 0.995], [0.1, 0.995], [0.01, 0.995], [0.01, 0.995]]),
        "outsideMargin": 50,  # margin outside the disk shaped mask in pixels
        "radialMargin": 50,  # margin in disk shaped mask of colony in micron
        "color": "GM",
        "scalebar": True,
        "overlayweights": [0.9, 0.7],  # weight of colors vs DAPI image
    }
    # 0-based positions, one pie slice each
    multiPiePositions = [2, 4, 8]
    multiPieOptions["positionIdx"] = multiPiePositions
    micropatternPieVisConditions(dataDir, positions, multiPieOptions, meta)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cell density, condition by condition (MP only)
    """)


@app.cell
def _(
    cleanSubplot,
    conditionindices,
    conditions,
    dataDir,
    lines,
    manMeta,
    meta,
    np,
    plt,
    positions,
    res,
):
    rAll = {}
    densityAll = [np.zeros(0) for __ in meta.conditions]
    numberAll = np.zeros((int(np.max(manMeta["posPerCondition"])), len(conditions)))
    for _condi in conditionindices:
        rAll[_condi] = np.asarray(res[_condi]["r"])
        columns = []
        for _pos in range(int(manMeta["posPerCondition"][_condi])):
            _posidx = int(meta.conditionStartPos[_condi]) + _pos
            # celldensity is keyed by the sample, the 0-based position index
            columns.append(np.asarray(res[_condi]["celldensity"][_posidx]))
            numberAll[_pos, _condi] = positions[_posidx].ncells[0]
        densityAll[_condi] = np.column_stack(columns)

    # MATLAB also computes the colony density from numberAll and its mean and std per
    # condition, and never uses them

    densityColors = lines(len(meta.conditions))
    plt.figure()
    _handles = []
    for _condi in conditionindices:
        densityMEAN = (densityAll[_condi] * 10**6).mean(axis=1)  # cells/mm^2
        densitySTD = (densityAll[_condi] * 10**6).std(axis=1, ddof=1)  # cells/mm^2
        plt.errorbar(
            rAll[_condi], densityMEAN, densitySTD, linestyle="--", linewidth=0.5,
            color=densityColors[_condi],
        )  # fmt: skip
        (_line,) = plt.plot(
            rAll[_condi], densityMEAN, "-", linewidth=3, color=densityColors[_condi],
            label=conditions[_condi],
        )  # fmt: skip
        _handles.append(_line)
    plt.xlim(0, 350)
    plt.ylim(0, 30000)
    plt.legend(handles=_handles, loc="best")
    plt.xlabel("edge distance ( um )")
    plt.ylabel("cell density (cells/mm^2)")
    cleanSubplot(20, 2)
    plt.savefig(dataDir / "radialProfile_density.png")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Density and confluency of the colonies that are not confluent
    """)


@app.cell
def _(
    bwarea,
    bwareaopen,
    conditionOf,
    conditions,
    dataDir,
    imadjust,
    imbinarize,
    imclose,
    imfill,
    meta,
    np,
    plt,
    positions,
    stats,
    stitchedlim,
    strel,
):
    # 0-based positions that are not confluent
    posNoConfluent = [0, 4, 8]
    # remove particles smaller than this (pixels)
    minParticleSize = 1000
    # radius (pixels) of the closing that fills the colony, play with disk size
    diskSize = 30

    Area = np.zeros(len(positions))
    Confluency = np.ones(len(positions))
    Density = np.zeros(len(positions))
    for _pi in posNoConfluent:
        _condi = conditionOf(_pi)
        _img = positions[_pi].loadImage(dataDir, 0, 0).max(axis=2)
        _img = imadjust(_img, stitchedlim(_img))
        imgBW = imbinarize(_img)
        imgBWCLEAN = bwareaopen(imgBW, minParticleSize)  # remove small particles
        imgBW2 = imfill(imclose(imgBWCLEAN, strel("disk", diskSize)))
        # MATLAB: imshowpair(imgBWCLEAN, imgBW2, 'montage')
        fig, axes = plt.subplots(1, 2)
        for ax, im in zip(axes, (imgBWCLEAN, imgBW2), strict=True):
            ax.imshow(im, cmap="gray")
            ax.axis("off")
        fig.savefig(dataDir / f"Area_{conditions[_condi]}_Position_{_pi}.jpg")
        plt.show()
        Area[_pi] = bwarea(imgBW2) * meta.xres * meta.yres / 10**6  # mm^2

    # stats.area is the imaged area in cm^2
    for _pi in range(len(positions)):
        if Area[_pi] == 0:
            Area[_pi] = stats.area * 100
        else:
            Confluency[_pi] = Area[_pi] / (stats.area * 100)
        Density[_pi] = positions[_pi].ncells[0] / Area[_pi]  # cells/mm^2

    coloniesPerSize = meta.posPerCondition
    posbins = np.concatenate([[0], np.cumsum(coloniesPerSize)])
    DensityAll = np.zeros(len(conditions))
    DensitySTD = np.zeros(len(conditions))
    for _condi in range(len(conditions)):
        values = Density[posbins[_condi] : posbins[_condi + 1]]
        DensityAll[_condi] = values.mean()
        # MATLAB's std of one value is 0
        DensitySTD[_condi] = values.std(ddof=1) if len(values) > 1 else 0.0


if __name__ == "__main__":
    app.run()
