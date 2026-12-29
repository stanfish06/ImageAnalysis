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
    # Analyze fixed micropattern (or disordered) data

    Python version of `template scripts/analyze_fixed_integrated.m`: read out every cell of 3-D stacks segmented per z slice (`extractDataMultiZ`), check the segmentation and intensities, clean up cells, then make the population statistics, thresholds, radial profiles, cell densities, confluency, positive fractions, scatter plots and pie charts of the colonies.

    Input in `dataDir`: one Andor `<prefix>_FusionStitcher.ims` stack per colony (or a `<prefix>_Stitched.tif` of the same name), found per condition with `filePatterns` (or Nikon `.nd2` / Dragonfly multiposition `.ims` files of `posPerCondition` colonies each), and per colony `<prefix>_zslices/<prefix>_w0000_z%.4d_FinalSegmentation.png` (nuclear labels per z slice) and the MIPs `<prefix>_MIP_w%.4d.tif` for the pie charts.

    Output in `dataDir`: `meta<labels>.mat`, `positions<labels>.mat` (with the manual thresholds of the subpopulation cell), the label matrices and overlays of `extractDataMultiZ`, the figures of every cell, and `stats<labels>.pkl` and `counts<labels>.pkl` (MATLAB writes `.mat`; the `cellStats` port has no `.mat` writer). File names carry 0-based indices.

    Set the options in the cells below, then run all cells. Indices (positions, conditions, channels) count from 0. The cells after the readout change `positions` and `stats` in place, as the MATLAB sections do, so run them in order.
    """)


@app.cell
def _():
    import pickle
    import re
    from copy import copy
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import loadmat

    from imageanalysis.cellpose.extractDataMultiZ import extractDataMultiZ
    from imageanalysis.cellpose.makeSegmentationCrossSection import (
        makeSegmentationCrossSection,
    )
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
        mat2gray,
        strel,
        stretchlim,
    )
    from imageanalysis.micropattern import (
        Colony,
        micropatternPieVis,
        micropatternPieVisConditions,
        plotRadialProfiles,
        radialPositive,
        scatterMicropattern,
    )
    from imageanalysis.preprocessing.stitchedlim import stitchedlim

    # raw data location
    dataDir = Path("/path/to/data")

    # micropatterned colonies "MP" or "Disordered"
    imageType = "MP"

    nucChannel = 0
    channelLabel = ["DAPI", "Smad23", "SOX2", "BRA"]
    conditions = [
        "0 48h mB", "0 48h mB A50", "0 48h mB C3",
        "0 48h mB 2DG", "0 48h mB 2DG A50", "0 48h mB 2DG C3",
        "0 24h mB", "0 24h mB A50", "0 24h mB C3",
        "0 24h mB 2DG", "0 24h mB 2DG A50", "0 24h mB 2DG C3",
        "24 48h mB", "24 48h mB A50", "24 48h mB C3",
        "24 48h mB 2DG", "24 48h mB 2DG A50", "24 48h mB 2DG C3",
    ]  # fmt: skip

    # colony radius in micron per condition (MP only)
    radii = [700 / 2] * len(conditions)

    # Nikon JOB files (*.nd2) or Dragonfly multiposition files (*.ims): all colonies in
    # condition order, posPerCondition per condition
    JOB_Nikon = False
    multiposition_Dragonfly = False
    posPerCondition = 3
    # otherwise the files of each condition, one pattern per condition
    filePatterns = [
        "*C01*Fusion*.ims", "*C02*Fusion*.ims", "*C03*Fusion*.ims",
        "*C04*Fusion*.ims", "*C05*Fusion*.ims", "*C06*Fusion*.ims",
        "*C07*Fusion*.ims", "*C08*Fusion*.ims", "*C09*Fusion*.ims",
        "*C12*Fusion*.ims", "*C11*Fusion*.ims", "*C10*Fusion*.ims",
        "*C13*Fusion*.ims", "*C14*Fusion*.ims", "*C15*Fusion*.ims",
        "*C16*Fusion*.ims", "*C17*Fusion*.ims", "*C18*Fusion*.ims",
    ]  # fmt: skip
    return (
        Colony,
        JOB_Nikon,
        Metadata,
        Position,
        bwarea,
        bwareaopen,
        cellStats,
        channelLabel,
        conditions,
        copy,
        countPopulations,
        dataDir,
        extractDataMultiZ,
        filePatterns,
        imadjust,
        imageType,
        imbinarize,
        imclose,
        imfill,
        lines,
        loadmat,
        makeSegmentationCrossSection,
        makeXsection,
        mat2gray,
        micropatternPieVis,
        micropatternPieVisConditions,
        multiposition_Dragonfly,
        np,
        nucChannel,
        pickle,
        plotRadialProfiles,
        plt,
        posPerCondition,
        radialPositive,
        radii,
        re,
        readStack,
        scatterMicropattern,
        stitchedlim,
        strel,
        stretchlim,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Files and metadata

    Loads `meta<labels>.mat` if it exists, else reads the metadata of the first file.
    """)


@app.cell
def _(
    JOB_Nikon,
    Metadata,
    channelLabel,
    conditions,
    dataDir,
    filePatterns,
    multiposition_Dragonfly,
    np,
    nucChannel,
    posPerCondition,
):
    if JOB_Nikon or multiposition_Dragonfly:
        # read all Nikon JOB files or Dragonfly multiposition files
        filelistAll = sorted(dataDir.glob("*.nd2" if JOB_Nikon else "*.ims"))
        filelist = [
            filelistAll[_i * posPerCondition : (_i + 1) * posPerCondition]
            for _i in range(len(conditions))
        ]
    else:
        # determine filelist condition by condition
        filelist = [sorted(dataDir.glob(pattern)) for pattern in filePatterns]

    manMeta = {
        "nucChannel": nucChannel,
        "channelLabel": channelLabel,
        "conditions": conditions,
        "posPerCondition": np.array([len(files) for files in filelist], dtype=np.int64),
    }
    manMeta["nPositions"] = int(manMeta["posPerCondition"].sum())

    labels = "".join(channelLabel)
    posfile = dataDir / f"positions{labels}.mat"
    statsfile = dataDir / f"stats{labels}.pkl"
    countfile = dataDir / f"counts{labels}.pkl"
    metafile = dataDir / f"meta{labels}.mat"
    if metafile.exists():
        meta = Metadata.load(filename=metafile)
        print(f"loading {metafile}")
    else:
        meta = Metadata.from_dataDir(dataDir=filelist[0][0], manualMeta=manMeta)
        meta.save(filename=metafile)

    def conditionOf(_pi):
        """Condition (0-based) of position pi (0-based)."""
        return int(np.flatnonzero(_pi >= meta.conditionStartPos)[-1])

    return conditionOf, countfile, filelist, manMeta, meta, posfile, statsfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cross sections of the channels
    """)


@app.cell
def _(conditionOf, dataDir, filelist, makeXsection, meta, np, plt, readStack):
    # 0-based positions to make cross sections of; the first sets the contrast limits
    pList = [0, 2, 4, 6, 8, 10, 12]
    # rows of the cross sections (0-based), change if preferred
    yinds = [range(1249, 1260), range(999, 1010)]
    RGBset = [0, 1, 2]
    tol = np.tile([0.01, 0.99], (meta.nChannels, 1))

    IlimX = None
    for count, _pi in enumerate(pList):
        _ci = conditionOf(_pi)
        _fname = filelist[_ci][_pi - meta.conditionStartPos[_ci]]
        _img = readStack(fullfname=_fname)
        for index in yinds:
            xoptions = {"index": list(index), "RGBset": RGBset, "tol": tol}
            if count == 0:
                print("setting Ilim")
                IlimX = makeXsection(_img, dataDir / _fname.name, meta, xoptions)
            else:
                makeXsection(
                    _img, dataDir / _fname.name, meta, {**xoptions, "Ilim": IlimX}
                )
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read out every colony

    MATLAB runs this loop with `parfor`.
    """)


@app.cell
def _(
    Colony,
    Metadata,
    Position,
    conditionOf,
    extractDataMultiZ,
    filelist,
    imageType,
    manMeta,
    meta,
    np,
    posfile,
    radii,
    re,
):
    opts = {"cytoSize": 4, "cytoMargin": 2, "IoU": 0.5, "Zmethod": "new"}

    positions = []
    for _pi in range(manMeta["nPositions"]):
        _ci = conditionOf(_pi)  # condition index
        _cpi = _pi - int(meta.conditionStartPos[_ci])
        _fname = filelist[_ci][_cpi].name
        subdir = filelist[_ci][_cpi].parent

        posMeta = Metadata.from_dataDir(dataDir=subdir / _fname, manualMeta=manMeta)
        # -1 is only because fusion stitcher attaches a black z-slice at the end
        if "FusionStitcher" in _fname:
            posMeta.nZslices = posMeta.nZslices - 1

        # if there is a stitched 4D tiff with a name matching this one, use that
        # instead of the FusionStitcher file
        tifname = _fname.replace("FusionStitcher", "Stitched").replace(".ims", ".tif")
        if (subdir / tifname).is_file():
            from bioio import BioImage

            _fname = tifname
            tif = BioImage(subdir / tifname)
            # update metadata; don't subtract 1 for stitched tiff stacks
            posMeta.nZslices = tif.dims.Z
            posMeta.xSize = tif.dims.X
            posMeta.ySize = tif.dims.Y
            posMeta.filenameFormat = posMeta.filenameFormat.replace(
                "FusionStitcher", "Stitched"
            ).replace(".ims", ".tif")

        # the position ID is the number after _F (0-based), else the position index
        # (MATLAB splits at '_F', which also splits '_FusionStitcher')
        match = re.search(r"_F([0-9]+)", _fname)
        ID = int(match.group(1)) if match else _pi
        print(f"Position {_pi}")
        print(_fname)
        if imageType == "MP":
            _position = Colony.from_metadata(meta=posMeta, ID=ID)
            _position.setRadius(radiusMicron=radii[_ci], resolution=posMeta.xres)
            _position.well = _ci
        else:
            _position = Position.from_metadata(meta=posMeta, ID=ID)
        _position.dataChannels = np.arange(_position.nChannels, dtype=np.int64)
        _position.cellData = [extractDataMultiZ(subdir, _fname, posMeta, opts)]
        if imageType == "MP":
            _position.setCenter()
            _position.makeRadialAvgSeg()
        _position.ncells = np.array([_position.cellData[0].XY.shape[0]], dtype=np.int64)
        positions.append(_position)

    Position.save(filename=posfile, positions=positions)
    return (positions,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cross sections of the segmentation

    One colony per condition.
    """)


@app.cell
def _(
    Metadata,
    conditions,
    dataDir,
    imadjust,
    loadmat,
    makeSegmentationCrossSection,
    meta,
    np,
    plt,
    positions,
    re,
    readStack,
    stitchedlim,
):
    # colony (0-based) of each condition to show
    _cpi = 0
    # row (0-based) of the cross section, change if preferred
    yindsSeg = 1399

    for _ci in range(len(conditions)):
        _pi = int(meta.conditionStartPos[_ci]) + _cpi
        _fname = positions[_pi].filename
        prefix = _fname[:-4]
        extension = _fname[-4:]
        _img = readStack(fullfname=dataDir / _fname)
        LM = loadmat(dataDir / f"{prefix}_LabelMatrix3D.mat")["LM"]
        bare = "".join(
            re.split("_Stitched|_FusionStitcher|" + re.escape(extension), _fname)
        )
        zmeta = Metadata.load(filename=dataDir / f"{bare}_zslices" / "meta.mat")
        nuclearim = _img[:, :, zmeta.nucChannel, : zmeta.nZslices, 0]
        # the section runs along the row yindsSeg, over all columns
        xinds = np.arange(_img.shape[1])
        makeSegmentationCrossSection(nuclearim, LM, zmeta, [yindsSeg], xinds)
        plt.savefig(dataDir / f"{prefix}segmentationXsection_y{yindsSeg}.png")
        plt.show()

        plt.figure()
        MIP = nuclearim.max(axis=2)
        plt.imshow(imadjust(MIP, stitchedlim(MIP)), cmap="gray")
        plt.plot(
            [xinds.min(), xinds.max()], [yindsSeg, yindsSeg], color="r", linewidth=2
        )
        plt.axis("off")
        plt.savefig(dataDir / f"{prefix}segmentationXsection_y_overview{yindsSeg}.png")
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Check the readout intensities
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
    stretchlim,
):
    # 0-based positions to check
    piSerious = [0, 4, 8]
    # channel (0-based) to check
    checkChannel = 2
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
        z = {"nuc": cNuc, "cyto": cCyt, "NCratio": cNuc / cCyt}[checkOPT].copy()

        # saturate all cells according to tol
        n = len(z)
        zs = np.sort(z)
        zmin = zs[max(int(np.ceil(n * checkTol)), 1) - 1]
        zmax = zs[int(np.floor(n * (1 - checkTol))) - 1]
        z = np.clip(z, zmin, zmax)
        z = (z - z.min()) / (z.max() - z.min())

        plt.figure()
        plt.imshow(imgGREY, cmap="gray")
        _XY = _cellData.XY
        plt.scatter(_XY[:, 0], _XY[:, 1], s=20, c=np.repeat(z[:, None], 3, axis=1))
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
):
    # show the cells marked bad on each position
    checkPos = True
    # remove the bad cells from positions
    posCLEANUP = False
    # channel (0-based) to clean up by
    cleanupChannel = 0
    stdFOLD = 2

    badidxPos = []
    badidxCon = [np.zeros(0, dtype=bool) for _ in conditions]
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
            d = (
                _cellData.XY
                - np.asarray(_position.center, dtype=np.float64).reshape(-1, 2)[0]
            )
            bad |= np.sqrt(np.sum(d**2, axis=1)) * meta.xres > _position.radiusMicron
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

    X = stats.nucLevel[qcCondition][0][:, qcChannels[0]]
    Y = stats.nucLevel[qcCondition][0][:, qcChannels[1]]
    X = np.log(1 + X / X.mean())
    Y = np.log(1 + Y / Y.mean())
    plt.figure()
    plt.scatter(X, Y, s=10, c=stats.sample[qcCondition][0])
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
        "nucChannels": [2, 3],
        "normalize": True,
        "std": True,
        "FontSize": 15,
        "legend": True,
        "pointsPerBin": 200,
        "interpmethod": "nearest",
        "stdMethod": "perColony",
        "log1p": True,
    }
    # conditions (0-based) to plot
    conditionindices = [0, 6, 12, 15, 16, 17]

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
        plt.savefig(
            dataDir
            / f"radialProfile3_{''.join(meta.channelLabel)}_{meta.conditions[_condi]}.png"
        )
        plt.show()
    return columnRange, conditionindices, radialOptions, res


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial intensity, conditions combined
    """)


@app.cell
def _(conditionindices, dataDir, lines, meta, np, plt, radialOptions, res):
    combinedColors = lines(len(conditionindices) + 1)
    combinedColors = combinedColors[[0, 1, *range(3, len(conditionindices) + 1)]]

    def plotCombined(_kind, _channel, ylim, ylabel):
        """Profiles of one channel of all conditionindices, with their std bands."""
        plt.figure()
        _handles, _legendstr = [], []
        for _i, _condi in enumerate(conditionindices):
            (_line,) = plt.plot(
                res[_condi]["r"],
                res[_condi][f"{_kind}_profile"][:, _channel],
                linewidth=2,
                color=combinedColors[_i],
            )
            _handles.append(_line)
            _legendstr.append(
                f"{meta.conditions[_condi]} {meta.channelLabel[_channel]}"
            )
        for _i, _condi in enumerate(conditionindices):
            profile = res[_condi][f"{_kind}_profile"][:, _channel]
            std = res[_condi][f"{_kind}_profile_std"][:, _channel]
            r = np.asarray(res[_condi]["r"])
            good = ~np.isnan(profile + std)
            plt.fill(
                np.concatenate([r[good], r[good][::-1]]),
                np.concatenate([(profile + std)[good], (profile - std)[good][::-1]]),
                color=combinedColors[_i],
                alpha=0.2,
                edgecolor="none",
            )
        plt.xlim(0, 350)
        plt.ylim(*ylim)
        plt.xlabel("edge distance ( um )")
        plt.ylabel(ylabel)
        plt.gca().set_box_aspect(1)
        return _handles, _legendstr

    for _channel in radialOptions["nucChannels"]:
        plotCombined(
            "nuc",
            _channel,
            (0, 1.25),
            "log( intensity )" if radialOptions["log1p"] else "intensity",
        )
        plt.savefig(
            dataDir / f"radialintensity_combined3_{meta.channelLabel[_channel]}.png"
        )
        plt.show()

    # ratio channels, if plotted
    for _channel in radialOptions.get("ratioChannels", []):
        _handles, _legendstr = plotCombined(
            "ratio",
            _channel,
            (-0.1, 1.5),
            "log( intensity )" if radialOptions["log1p"] else "N:C intensity",
        )
        plt.legend(_handles, _legendstr, fontsize=24, loc="best")
        plt.savefig(
            dataDir / f"radialintensity_combined3_{meta.channelLabel[_channel]}.png"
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
    conditionOf,
    copy,
    dataDir,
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
        "ratioChannels": [1, 2, 3],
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
        _condi = conditionOf(_posidx)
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
    ## Cell density, condition by condition (MP only)
    """)


@app.cell
def _(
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
    densityAll = {}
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
    filelist,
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

    coloniesPerSize = [len(files) for files in filelist]
    posbins = np.concatenate([[0], np.cumsum(coloniesPerSize)])
    DensityAll = np.zeros(len(conditions))
    DensitySTD = np.zeros(len(conditions))
    for _condi in range(len(conditions)):
        values = Density[posbins[_condi] : posbins[_condi + 1]]
        DensityAll[_condi] = values.mean()
        # MATLAB's std of one value is 0
        DensitySTD[_condi] = values.std(ddof=1) if len(values) > 1 else 0.0


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Subpopulation on the image, and manual thresholds
    """)


@app.cell
def _(
    Position,
    dataDir,
    imageType,
    mat2gray,
    meta,
    np,
    pickle,
    plt,
    posfile,
    positions,
    stats,
    statsfile,
):
    # condition and colony in it (0-based)
    subCondition = 17
    subColony = 1
    # channels (0-based) to show
    subChannels = [3]
    # manually adjusted thresholds (or stats.thresholds for the automatic ones)
    channelThresholds = [0, 650, 220, 85]

    _cpi = int(meta.conditionStartPos[subCondition]) + subColony
    for _ci in subChannels:
        _img = positions[_cpi].loadImage(dataDir, _ci, 0).max(axis=2)
        _img = mat2gray(_img, (150, 4000))
        if imageType == "MP":
            Yg, Xg = np.mgrid[: _img.shape[0], : _img.shape[1]]
            center = np.asarray(positions[_cpi].center, dtype=np.float64).reshape(
                -1, 2
            )[0]
            R = np.sqrt((Xg - center[0]) ** 2 + (Yg - center[1]) ** 2)
            mask = positions[_cpi].radiusPixel * 1.05 < R  # outside the colony
            _img[mask] = _img.max()

        _cellData = positions[_cpi].cellData[0]
        positive = [
            _cellData.nucLevel[:, _i] - _cellData.background[_i] > channelThresholds[_i]
            for _i in range(meta.nChannels)
        ]
        plt.figure()
        plt.imshow(_img, cmap="gray")
        _XY = _cellData.XY[positive[_ci]]
        plt.scatter(_XY[:, 0], _XY[:, 1], s=5, c="r")
        if imageType == "MP":
            plt.scatter(*center, s=500, c="g", marker=".")
        plt.axis("off")
        plt.title(meta.channelLabel[_ci])
        plt.savefig(dataDir / f"subpopulation_{meta.channelLabel[_ci]}_Pos{_cpi}.jpg")
        plt.show()

    # save new manually adjusted thresholds
    for _position in positions:
        _position.cellData[0].extra["channelThresholds"] = np.asarray(
            channelThresholds, dtype=np.float64
        )
    Position.save(filename=posfile, positions=positions)
    stats.thresholds = np.asarray(channelThresholds, dtype=np.float64)
    with open(statsfile, "wb") as _f:
        pickle.dump(stats, _f)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial probability of being positive, condition by condition (MP only)
    """)


@app.cell
def _(dataDir, meta, np, plt, radialPositive, stats):
    # marker channels (0-based) of the profiles
    stats.markerChannels = np.array([3], dtype=np.int64)
    # channel pairs (0-based) positive for both, e.g. [[1, 3], [1, 2], [2, 3]]
    combos = []

    Pall, Pstdall, xall = {}, {}, {}
    for _condi in range(len(meta.conditions)):
        plt.figure()
        P, x, Pstd = radialPositive(stats, _condi, meta, combos)
        Pall[_condi], Pstdall[_condi], xall[_condi] = P, Pstd, x
        plt.ylim(0, 1)
        _label = meta.channelLabel[stats.markerChannels[0]]
        plt.savefig(dataDir / f"radialpositive_{meta.conditions[_condi]}_{_label}.png")
        plt.close()
    return Pall, Pstdall, xall


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Radial probability of being positive, channel by channel (MP only)
    """)


@app.cell
def _(Pall, Pstdall, conditions, dataDir, lines, meta, np, plt, xall):
    # conditions (0-based) to compare
    conditionindicesPositive = [12, 15, 16, 17]
    # channels (0-based) to plot
    positiveChannels = [2]

    positiveColors = lines(len(conditions))
    for _channel in positiveChannels:
        plt.figure()
        _handles, _legendstr = [], []
        for _i in conditionindicesPositive:
            Pspe = Pall[_i][_channel]
            Pstd_spe = Pstdall[_i][_channel]
            xspe = np.asarray(xall[_i])
            (_line,) = plt.plot(xspe, Pspe, linewidth=2, color=positiveColors[_i])
            _handles.append(_line)
            _legendstr.append(f"{meta.conditions[_i]} {meta.channelLabel[_channel]}")
            good = ~np.isnan(Pspe)
            plt.fill(
                np.concatenate([xspe[good], xspe[good][::-1]]),
                np.concatenate(
                    [(Pspe + Pstd_spe)[good], (Pspe - Pstd_spe)[good][::-1]]
                ),
                color=positiveColors[_i],
                alpha=0.2,
                edgecolor="none",
            )
        plt.xlim(0, 350)
        plt.xlabel("edge distance ( um )")
        plt.ylabel("positive fraction ")
        plt.legend(_handles, _legendstr, fontsize=15, loc="best")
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
def _(
    channelLabel,
    dataDir,
    imageType,
    meta,
    np,
    plt,
    scatterMicropattern,
    stats,
):
    # conditions (0-based) to plot
    scatterConditions = range(14, len(meta.conditions))
    # re-define channelThresholds when plotting cyto or NCratio
    scatterThresholds = [0, 1, 220, 85]

    for _condi in scatterConditions:
        plt.close("all")
        scatterOptions = {
            # 1 - nuc, 2 - cyto, 3 - NCratio, 4 - CNratio
            "selectDisType": [1, 3, 1, 1],
            "channelThresholds": scatterThresholds,
            "imageType": imageType,
            "conditionIdx": [_condi],
            # channel triples (0-based): x, y, color
            "channelCombos": [[2, 1, 3], [3, 2, 1], [3, 1, 2]],
            "axisLabel": ["DAPI", "Smad23", "SOX2", "BRA"],
            "channelMax": np.exp([3, 4, 4, 4]) - 1,  # xlim or ylim
            "log1p": [True] * len(channelLabel),
            "conditionsCombined": False,
        }
        if imageType == "MP":
            scatterOptions["radiusMicron"] = 350
        scatterMicropattern(stats, meta, dataDir, scatterOptions)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Channel combination pie (MP only)
    """)


@app.cell
def _(conditionOf, filelist, meta, micropatternPieVis, np, positions):
    pieOptions = {
        # channels (0-based) of the overlay and pie, and their order in the pie
        "channels": [1, 3, 2],
        "pieOrder": [2, 0, 1],
        # tolerances in original order of channels
        "tol": np.array([[0.01, 0.99], [0.02, 0.999], [0.01, 0.99], [0.3, 0.999]]),
        "outsideMargin": 50,  # margin outside the disk shaped mask in pixels
        "radialMargin": 50,  # margin in disk shaped mask of colony in micron
        "scalebar": False,
    }
    # 0-based positions; the first position sets the lookup table
    posidxPie = [53, 47, 0]

    IlimPie = None
    for _pi in posidxPie:
        _ci = conditionOf(_pi)
        subDir = filelist[_ci][_pi - int(meta.conditionStartPos[_ci])].parent
        if IlimPie is None:
            IlimPie = micropatternPieVis(subDir, positions[_pi], pieOptions)
        else:
            micropatternPieVis(subDir, positions[_pi], {**pieOptions, "Ilim": IlimPie})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Multi-condition pie (MP only)
    """)


@app.cell
def _(dataDir, meta, micropatternPieVisConditions, np, positions):
    multiPieOptions = {
        "channels": [1, 2, 3],
        # tolerances in original order of channels
        "tol": np.array([[0.01, 0.99], [0.1, 0.99], [0.01, 0.99], [0.01, 0.99]]),
    }
    # conditions (0-based); the pie shows the first colony of each
    pieConditions = range(12, 18)
    multiPieOptions["positionIdx"] = [
        int(meta.conditionStartPos[c]) for c in pieConditions
    ]
    micropatternPieVisConditions(dataDir, positions, multiPieOptions, meta)


if __name__ == "__main__":
    app.run()
