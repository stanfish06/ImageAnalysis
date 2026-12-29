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
    # Analyze nuclear segmentation

    Python version of `template scripts/analyze_nucseg.m`: quantifies nuclear and cytoplasmic levels of snapshots or time-lapse positions from ilastik nuclear segmentations, saves segmentation and pERK overlays, and plots signaling time traces (time-lapse) or snapshot time series.

    Input in `dataDir`: raw files named with a plate coordinate (`A1_...`, `B3_...`) laid out as `conditions`, and in `dataDir/MIP` the ilastik exports `<file>_MIP_w0000_Simple Segmentation.h5`.

    Output in `dataDir`: `meta.mat`, `positions.mat`, `segOverlay_p<pi>.png`, `perkCytValuesOverlay_p<pi>.png`, and either `timeTrace_well<wellnr>.png` and `timeTrace_multipleConditions.png` (time-lapse) or the `timeTrace_snapshots*.png` figures. Figures are drawn with matplotlib; nuclei in the segmentation overlays get jet colors in a random order, as in MATLAB.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from imageanalysis.fixed.cellStats import cellStats
    from imageanalysis.general.cellDataOverlay import cellDataOverlay
    from imageanalysis.general.colormaps import orderedcolors
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.nuclearSegmentationOverlay import (
        nuclearSegmentationOverlay,
    )
    from imageanalysis.general.Position import Position
    from imageanalysis.general.shared import (
        imadjust,
        imwrite,
        mat2gray,
        nanmean,
        nanstd,
    )
    from imageanalysis.live.makeSignalingGraphs import makeSignalingGraphs
    from imageanalysis.preprocessing.nuclearCleanup import nuclearCleanup

    # raw data location
    dataDir = Path("/path/to/experiment")
    return (
        Metadata,
        Position,
        cellDataOverlay,
        cellStats,
        dataDir,
        imadjust,
        imwrite,
        makeSignalingGraphs,
        mat2gray,
        nanmean,
        nanstd,
        np,
        nuclearCleanup,
        nuclearSegmentationOverlay,
        orderedcolors,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Metadata

    Files are grouped into conditions by the plate coordinate in their names (`A1`, `A2`, ...), starting at `A1` in a contiguous block of wells; the coordinates need not be real wells.
    """)


@app.cell
def _(Metadata, dataDir):
    # conditions as plate layout
    conditions = [
        ["0 min", "10 min", "30 min", "60 min", "120 min", "240 min"],
        [
            "+RI 0 min",
            "+RI 10 min",
            "+RI 30 min",
            "+RI 60 min",
            "+RI 120 min",
            "+RI 240 min",
        ],
        [
            "+MEKi 30min",
            "+MEKi 240min",
            "C10A100RI (bra ctrl)",
            "E6T 0min",
            "E6T 10min",
            "E6T 30min",
        ],
    ]

    manualMeta = {
        # names have A1, A2 etc to encode the plate layout
        "plateLayoutNames": True,
        # True if making an '8-well' loop through a 4-well
        "loop4well": False,
        "conditions": conditions,
        "nucChannel": 0,
        "channelLabel": ["DAPI", "BRA", "pERK"],
        # not in the metadata due to a fusion bug
        "timeInterval": "10 min",
    }

    # complete the rest of the metadata automatically
    meta = Metadata.from_dataDir(dataDir, manualMeta)
    meta.save(filename=dataDir / "meta.mat")
    return (meta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parameters
    """)


@app.cell
def _(dataDir, meta):
    nucChannel = meta.nucChannel
    pERKChannel = 2

    # time-lapse data: plot time traces; otherwise the snapshot time series
    timelapse = False
    # frame of treatment, 0-based
    treatmentTime = 29

    # quantification options; channels count from 0
    opts = {
        "dataChannels": [0, 1, 2],
        "cytoplasmicLevels": True,
        "cytoSize": 4,
        "segmentationDir": dataDir / "MIP",
        "nucShrinkage": 2,
        "bgMargin": 10,
        # ilastik class defining the foreground
        "segFG": 1,
        "cleanupOptions": {
            "separateFused": True,
            "clearBorder": True,
            "minFusedArea": 1500,
            "minSolidity": 0.95,
            "erodeSize": 10,
            "minArea": 150,
        },
    }

    # position and time point to check the options on
    checkPosition = 0
    checkTime = 0

    # fraction of cells saturated at each end of the pERK overlays
    overlayTol = 0.02
    # seed of the random nucleus colors in the segmentation overlays
    overlaySeed = 0
    return (
        checkPosition,
        checkTime,
        nucChannel,
        opts,
        overlaySeed,
        overlayTol,
        pERKChannel,
        timelapse,
        treatmentTime,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Check that the options are set right
    """)


@app.cell
def _(
    Position,
    checkPosition,
    checkTime,
    dataDir,
    imadjust,
    mat2gray,
    meta,
    np,
    opts,
    pERKChannel,
    plt,
):
    P = Position.from_metadata(meta, checkPosition)
    dbInfo = P.extractData(dataDir, {**opts, "tMax": checkTime + 1})

    P.cellDataOverview(checkTime)

    _im = P.loadImage(dataDir, pERKChannel, checkTime)
    checkMIP = _im.max(axis=2) if _im.ndim == 3 else _im

    _A = 0.5 * imadjust(mat2gray(checkMIP))
    _s = 0.3
    plt.figure()
    plt.imshow(
        np.clip(
            np.stack(
                [
                    _A + _s * (dbInfo["nucmaskraw"] != 0),
                    _A + _s * dbInfo["nucmask"],
                    _A + _s * dbInfo["cytmask"],
                ],
                axis=2,
            ),
            0,
            1,
        )
    )
    plt.axis("off")
    plt.show()
    return checkMIP, dbInfo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try the nuclear cleanup settings (optional)
    """)


@app.cell
def _(
    checkMIP,
    checkTime,
    dbInfo,
    np,
    nucChannel,
    nuclearCleanup,
    nuclearSegmentationOverlay,
    opts,
    plt,
):
    _nucseg = np.asarray(dbInfo["segall"][nucChannel])
    _frame = _nucseg[:, :, checkTime] if _nucseg.ndim == 3 else _nucseg
    cleannucseg = nuclearCleanup(_frame, opts["cleanupOptions"])
    plt.figure()
    plt.imshow(nuclearSegmentationOverlay(checkMIP, cleannucseg))
    plt.axis("off")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Run the analysis on all positions and time points
    """)


@app.cell
def _(
    Position,
    cellDataOverlay,
    dataDir,
    imwrite,
    meta,
    np,
    nuclearSegmentationOverlay,
    opts,
    overlaySeed,
    overlayTol,
    pERKChannel,
    plt,
):
    analysisOpts = {**opts, "tMax": meta.nTime}
    # MATLAB uses the first entry of a posPerCondition vector here
    posPerCondition = int(np.atleast_1d(meta.posPerCondition)[0])
    overlayRng = np.random.default_rng(overlaySeed)

    positions = []
    nucmasks = {}
    segMIPs = {}
    colidxAll = {}
    # for all conditions (aka wells)
    for _ci in range(meta.nWells):
        # for all positions belonging to that condition
        for _cpi in range(posPerCondition):
            _pi = posPerCondition * _ci + _cpi
            _position = Position.from_metadata(meta, _pi)
            _info = _position.extractData(dataDir, analysisOpts)
            _position.makeAvgTimeTraces()
            positions.append(_position)
            Position.save(filename=dataDir / "positions.mat", positions=positions)

            # save segmentation overlay, this is just QC
            _im = _position.loadImage(
                dataDir, meta.nucChannel, analysisOpts["tMax"] - 1
            )
            segMIPs[_pi] = _im.max(axis=2) if _im.ndim == 3 else _im
            nucmasks[_pi] = _info["nucmask"]
            _overlay = nuclearSegmentationOverlay(
                segMIPs[_pi], nucmasks[_pi], rng=overlayRng
            )
            imwrite(_overlay, dataDir / f"segOverlay_p{_pi:04d}.png")

            # overlay the cytoplasmic pERK level on the image
            _pERKcyt = _position.cellData[-1].cytLevel[:, pERKChannel]
            _im = _position.loadImage(dataDir, pERKChannel, analysisOpts["tMax"] - 1)
            _fig, _ax = plt.subplots()
            _, colidxAll[_pi] = cellDataOverlay(
                _im.max(axis=2) if _im.ndim == 3 else _im,
                _position.cellData[-1].XY,
                _pERKcyt,
                overlayTol,
                ax=_ax,
            )
            _fig.savefig(dataDir / f"perkCytValuesOverlay_p{_pi:04d}.png")
            plt.close(_fig)

    # results as saved, as MATLAB reloads them
    positions = Position.load(filename=dataDir / "positions.mat")
    return posPerCondition, positions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Time traces (time-lapse data)
    """)


@app.cell
def _(
    dataDir,
    makeSignalingGraphs,
    meta,
    np,
    opts,
    pERKChannel,
    plt,
    positions,
    timelapse,
    treatmentTime,
):
    signalingOptions = {
        "wellnrs": [0, 1, 2, 3],
        "channel": pERKChannel,
        "mode": "N",
        "yLabel": "Bra:H2B::Cer",
        "minNCells": 10,
        "dataChannels": opts["dataChannels"],
        "treatmentTime": treatmentTime,
        "signalingRange": [],
    }

    # plotted traces per graph: each position and the mean (one well), or the means
    sigLines = []
    if timelapse:
        # individual conditions
        for _wellnr in signalingOptions["wellnrs"]:
            _fig, _ax = plt.subplots(figsize=(8, 6))
            _, _F, _FMean = makeSignalingGraphs(
                positions, meta, {**signalingOptions, "wellnrs": [_wellnr]}, ax=_ax
            )
            sigLines.append([*_F.values(), _FMean[0]])
            _fig.savefig(dataDir / f"timeTrace_well{_wellnr}.png", bbox_inches="tight")
            plt.show()

        # multiple conditions
        _fig, _ax = plt.subplots(figsize=(8, 6))
        _, _, _FMean = makeSignalingGraphs(positions, meta, signalingOptions, ax=_ax)
        sigLines.append(list(_FMean))
        _ax.legend(
            list(np.ravel(np.array(meta.conditions, dtype=object), order="F")),
            loc="upper left",
        )
        _fig.savefig(dataDir / "timeTrace_multipleConditions.png", bbox_inches="tight")
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Distributions in different conditions
    """)


@app.cell
def _(cellStats, meta, opts, pERKChannel, plt, positions):
    # make distributions out of processed data
    stats = cellStats.from_positions(positions, meta, opts["dataChannels"])
    stats.makeHistograms(50, 0.03)

    channelIndex = pERKChannel
    # conditions to compare, 0-based
    FGFtimeseriesIdx = [2, 0, 3, 6, 9, 12, 15, 11, 14]

    for _ti in [0]:
        for _cum in [True, False]:
            plt.figure()
            # can leave the time option out for static images
            stats.plotDistributionComparison(
                {
                    "channelIndex": channelIndex,
                    "cytoplasmic": False,
                    "cumulative": _cum,
                    "time": _ti,
                    "conditionIdx": FGFtimeseriesIdx,
                    "titlestr": "24h C3+A100, then FGF2 -> pERK",
                }
            )
            plt.ylim(0, 1 if _cum else 0.3)
            plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Snapshot time series

    Mean and standard deviation of the cytoplasmic levels per condition (all images pooled, then per image), along the condition series below. Condition indices count column-major through the plate layout, as MATLAB's linear indices.
    """)


@app.cell
def _(
    dataDir,
    meta,
    nanmean,
    nanstd,
    np,
    opts,
    pERKChannel,
    plt,
    posPerCondition,
    positions,
    timelapse,
):
    # condition series (0-based, column-major in the plate layout) and their times
    seriesIdx = [[0, 3, 6, 9, 12, 15], [1, 4, 7, 10, 13, 16], [2, 5], [11, 14, 17]]
    seriesTimes = [[0, 10, 30, 60, 120, 240]] * 2 + [[30, 240], [0, 10, 30]]
    pooledLegend = ["C+A 24h; FGF2", "C+A 24h; FGF2 RI", "MEKi", "E6T; FGF2"]
    seriesLegend = ["C+A 30h; FGF2", "C+A 30h; FGF2 RI", "MEKi", "E6T; FGF2"]

    conditionShape = np.array(meta.conditions, dtype=object).shape
    nDataChannels = len(opts["dataChannels"])
    allTimes = [t for times in seriesTimes for t in times]
    timeLimits = (min(allTimes) - 10, max(allTimes) + 10)

    def styleSnapshotAxes(ax):
        """Bold axes as in the MATLAB figures."""
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.tick_params(labelsize=16, width=2)
        ax.set_xlabel("time (min)", fontsize=16, fontweight="bold")
        ax.set_ylabel("ppERK (a.u.)", fontsize=16, fontweight="bold")
        ax.set_xlim(*timeLimits)

    # size: conditions x channels, all images of a condition pooled
    cytlevelMeanPooled = np.zeros((*conditionShape, nDataChannels))
    cytlevelStdPooled = np.zeros((*conditionShape, nDataChannels))
    if not timelapse:
        for _ci in range(meta.nWells):
            _i, _j = np.unravel_index(_ci, conditionShape, order="F")
            _tot = np.concatenate(
                [
                    positions[_pi].cellData[0].cytLevel
                    for _pi in range(posPerCondition * _ci, posPerCondition * (_ci + 1))
                ]
            )
            cytlevelMeanPooled[_i, _j] = [nanmean(_c) for _c in _tot.T]
            cytlevelStdPooled[_i, _j] = [nanstd(_c) for _c in _tot.T]

        _fig, _ax = plt.subplots(figsize=(8, 6))
        for _idx, _times in zip(seriesIdx, seriesTimes, strict=True):
            _avg = cytlevelMeanPooled[:, :, pERKChannel].ravel(order="F")[_idx]
            _std = cytlevelStdPooled[:, :, pERKChannel].ravel(order="F")[_idx]
            _ax.errorbar(_times, _avg, _std, marker="x", linewidth=2)
        styleSnapshotAxes(_ax)
        _ax.legend(pooledLegend)
        _fig.savefig(dataDir / "timeTrace_snapshots.png", bbox_inches="tight")
        plt.show()
    return (
        conditionShape,
        nDataChannels,
        seriesIdx,
        seriesLegend,
        seriesTimes,
        styleSnapshotAxes,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Variability between images
    """)


@app.cell
def _(
    conditionShape,
    dataDir,
    meta,
    nDataChannels,
    nanmean,
    nanstd,
    np,
    orderedcolors,
    pERKChannel,
    plt,
    posPerCondition,
    positions,
    seriesIdx,
    seriesLegend,
    seriesTimes,
    styleSnapshotAxes,
    timelapse,
):
    # size: conditions x images x channels
    cytlevelMean = np.zeros((*conditionShape, posPerCondition, nDataChannels))
    cytlevelStd = np.zeros((*conditionShape, posPerCondition, nDataChannels))
    if not timelapse:
        for _ci in range(meta.nWells):
            _i, _j = np.unravel_index(_ci, conditionShape, order="F")
            for _cpi in range(posPerCondition):
                _levels = positions[posPerCondition * _ci + _cpi].cellData[0].cytLevel
                cytlevelMean[_i, _j, _cpi] = [nanmean(_c) for _c in _levels.T]
                cytlevelStd[_i, _j, _cpi] = [nanstd(_c) for _c in _levels.T]

        _colors = orderedcolors("gem")
        # combined figure
        _fig, _ax = plt.subplots(figsize=(8, 6))
        for _k in range(posPerCondition):
            for _g, (_idx, _times) in enumerate(
                zip(seriesIdx, seriesTimes, strict=True)
            ):
                _ax.errorbar(
                    _times,
                    cytlevelMean[:, :, _k, pERKChannel].ravel(order="F")[_idx],
                    cytlevelStd[:, :, _k, pERKChannel].ravel(order="F")[_idx],
                    marker="x",
                    linewidth=1,
                    color=_colors[_g],
                    label=seriesLegend[_g] if _k == 0 else None,
                )
        styleSnapshotAxes(_ax)
        _ax.legend()
        _fig.savefig(dataDir / "timeTrace_snapshots_posvar.png", bbox_inches="tight")
        plt.show()

        # one figure per series, images shifted by their index
        for _g, (_idx, _times) in enumerate(zip(seriesIdx, seriesTimes, strict=True)):
            _fig, _ax = plt.subplots(figsize=(8, 6))
            for _k in range(posPerCondition):
                _ax.errorbar(
                    np.asarray(_times) + _k + 1,
                    cytlevelMean[:, :, _k, pERKChannel].ravel(order="F")[_idx],
                    cytlevelStd[:, :, _k, pERKChannel].ravel(order="F")[_idx],
                    marker="x",
                    linewidth=1,
                    color=_colors[_g],
                )
            styleSnapshotAxes(_ax)
            _ax.set_ylim(500, 4000)
            _ax.set_title(seriesLegend[_g])
            _fig.savefig(
                dataDir / f"timeTrace_{seriesLegend[_g]}.png", bbox_inches="tight"
            )
            plt.show()


if __name__ == "__main__":
    app.run()
