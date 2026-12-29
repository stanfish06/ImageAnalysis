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
    # Analyze live vs fixed

    Python version of `template scripts/analyze_live_vs_fixed.m`: maps the fixed cells to the cells at the last live time point, shows the mapping, the mean ERK-KTR (C:N) of the last live frame and the mean pERK of the fixed data per position, and the per-cell correlation of pERK with ERK-KTR.

    Input in `dataDir`: the live and fixed experiment folders, each with `positions.mat`, `meta.mat` and the nuclear images.

    Output: `fixed_live_mapping_p<pi>.png`, `live_final.png`, `fixed_final.png` and `fixed_live_correlation_p<pi>.png` in `dataDir`, drawn with matplotlib. Position numbers in file names are 0-based.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from imageanalysis.general.LineageTrace import LineageTrace
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.shared import (
        corrcoef,
        imadjust,
        mat2gray,
        matlabSum,
        median,
        nanmean,
        nanstd,
    )

    # raw data location
    dataDir = Path("/path/to/experiment")

    liveDir = dataDir / "200114_ERKgeminin_live_inhibitorGF_thenFix_2"
    fixedDir = dataDir / "200116_ERKgeminin_live_inhibitorGF_thenFix_2_pERK_Z"

    # ERK-KTR channel of the live levels, pERK channel of the fixed levels
    ERKKTRchannel = 0
    pERKchannelIndex = 1

    # largest distance (pixels) between a fixed cell and its live cell
    maxDist = 10

    # position whose mapping is shown, and positions for the pERK vs ERK-KTR scatter
    checkPosition = 2
    scatterPositions = [2]

    # condition labels, one per well
    conditions = ["tesr", "F/C", "Mi0.5/C", "Mi5/C", "Mi5", "Mi0.5", "F", "tesr"]
    return (
        ERKKTRchannel,
        LineageTrace,
        Metadata,
        checkPosition,
        conditions,
        corrcoef,
        dataDir,
        fixedDir,
        imadjust,
        liveDir,
        mat2gray,
        matlabSum,
        maxDist,
        median,
        nanmean,
        nanstd,
        np,
        pERKchannelIndex,
        plt,
        scatterPositions,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Map live and fixed
    """)


@app.cell
def _(LineageTrace, Metadata, fixedDir, liveDir, maxDist):
    liveMeta = Metadata.load(filename=liveDir / "meta.mat")

    lt = LineageTrace.from_dirs(liveDir=liveDir, fixedDir=fixedDir)
    lt.mapPoints(max_distance=maxDist)
    return liveMeta, lt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Check mapping between live and fixed
    """)


@app.cell
def _(
    checkPosition,
    dataDir,
    fixedDir,
    imadjust,
    liveDir,
    lt,
    mat2gray,
    median,
    np,
    plt,
):
    fixedPos = lt.fixed_position[checkPosition]
    livePos = lt.live_position[checkPosition]
    fixedIm = fixedPos.loadImage(fixedDir, fixedPos.nucChannel, 0)
    liveIm = livePos.loadImage(liveDir, livePos.nucChannel, livePos.nTime - 1)
    # MIP of the fixed z-stack; images come with trailing singleton dimensions
    fixedIm = np.squeeze(fixedIm)
    if fixedIm.ndim == 3:
        fixedIm = fixedIm.max(axis=2)
    liveIm = np.squeeze(liveIm)
    green = mat2gray(imadjust(fixedIm))
    # imshowpair falsecolor: first image green, second magenta
    magenta = mat2gray(imadjust(liveIm))
    _fig, _ax = plt.subplots(figsize=(7, 7))
    _ax.imshow(np.stack([magenta, green, magenta], axis=2))
    fixedXY = fixedPos.cellData[0].XY
    liveXY = livePos.cellData[-1].XY
    _mapped = lt.mapped_idxs[checkPosition]
    mappedSourceIdx = np.flatnonzero(_mapped >= 0)
    mappedTargetIdx = _mapped[_mapped >= 0]
    dXY = liveXY[mappedTargetIdx] - fixedXY[mappedSourceIdx]
    _ax.scatter(fixedXY[:, 0], fixedXY[:, 1], 10, color="blue")
    _ax.scatter(liveXY[:, 0], liveXY[:, 1], 10, color="y")
    _ax.quiver(
        fixedXY[mappedSourceIdx, 0],
        fixedXY[mappedSourceIdx, 1],
        dXY[:, 0],
        dXY[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color="C0",
    )
    meandXY = np.array([median(dXY[:, 0]), median(dXY[:, 1])])
    center = np.array(fixedIm.shape[::-1]) / 2
    _ax.quiver(
        *center,
        *meandXY,
        angles="xy",
        scale_units="xy",
        scale=1,
        color="C1",
        width=0.006,
    )
    _ax.set_axis_off()
    _fig.savefig(dataDir / f"fixed_live_mapping_p{checkPosition:04d}.png")
    plt.show()
    return (livePos,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Mean trends in live vs fixed
    """)


@app.cell
def _(
    conditions,
    dataDir,
    liveMeta,
    livePos,
    lt,
    matlabSum,
    nanmean,
    nanstd,
    np,
    pERKchannelIndex,
    plt,
):
    nWells = liveMeta.nWells
    # MATLAB uses the first entry of a posPerCondition vector here
    posPerCondition = int(np.atleast_1d(liveMeta.posPerCondition)[0])
    nPositions = nWells * posPerCondition
    CNratio = {}
    # C:N ratio of the last live frame per position
    liveR = np.zeros((nPositions, livePos.nChannels))
    liveE = np.zeros((nPositions, livePos.nChannels))
    _fig, _ax = plt.subplots()
    for wellnr in range(nWells):
        for _pi in range(posPerCondition * wellnr, posPerCondition * (wellnr + 1)):
            last = lt.live_position[_pi].cellData[-1]
            liveBG = np.ravel(last.background)
            CNratio[_pi] = (last.cytLevel - liveBG) / (last.nucLevel - liveBG)
            liveR[_pi] = [nanmean(c) for c in CNratio[_pi].T]
            liveE[_pi] = [nanstd(c) for c in CNratio[_pi].T]
            for ci in range(liveR.shape[1]):
                _ax.errorbar(
                    wellnr, liveR[_pi, ci], liveE[_pi, ci], fmt=".", markersize=10
                )
    _ax.set_xticks(range(nWells), conditions[:nWells])
    _ax.set_ylim(0, 2)
    _fig.savefig(dataDir / "live_final.png")
    plt.show()
    fixedM = np.zeros(nPositions)
    fixedS = np.zeros(nPositions)
    _fig, _ax = plt.subplots()
    for wellnr in range(nWells):
        for _pi in range(posPerCondition * wellnr, posPerCondition * (wellnr + 1)):
            fixedC = lt.fixed_position[_pi].cellData[0].cytLevel[:, pERKchannelIndex]
            fixedM[_pi] = matlabSum(fixedC) / fixedC.size
            fixedS[_pi] = np.sqrt(
                matlabSum(np.abs(fixedC - fixedM[_pi]) ** 2) / (fixedC.size - 1)
            )
            _ax.errorbar(
                wellnr, fixedM[_pi], fixedS[_pi], fmt=".", markersize=10
            )  # mean and std (N - 1), summed in MATLAB's order
    _ax.set_xticks(range(nWells), conditions[:nWells])
    _ax.set_ylim(2000, 8000)
    _fig.savefig(dataDir / "fixed_final.png")
    plt.show()
    return (CNratio,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scatter fixed pERK vs live ERK-KTR
    """)


@app.cell
def _(
    CNratio,
    ERKKTRchannel,
    corrcoef,
    dataDir,
    lt,
    matlabSum,
    np,
    pERKchannelIndex,
    plt,
    scatterPositions,
):
    for _pi in scatterPositions:
        _mapped = lt.mapped_idxs[_pi]
        sourceIdx = np.flatnonzero(_mapped >= 0)
        targetIdx = _mapped[_mapped >= 0]
        ERKKTRvals = CNratio[_pi][targetIdx, ERKKTRchannel]
        good = ~np.isnan(ERKKTRvals)
        ERKKTRvals = ERKKTRvals[
            good
        ]  # MATLAB pairs with the mask of the filtered values; pair by the cells instead
        pERKvals = (
            lt.fixed_position[_pi]
            .cellData[0]
            .cytLevel[sourceIdx[good], pERKchannelIndex]
        )
        C = corrcoef(pERKvals, ERKKTRvals)
        print(C)
        _fig, _ax = plt.subplots()
        _ax.scatter(pERKvals, ERKKTRvals)
        _ax.scatter(
            matlabSum(pERKvals) / pERKvals.size,
            matlabSum(ERKKTRvals) / ERKKTRvals.size,
            color="r",
        )
        _ax.set_ylim(0.5, 3)
        _ax.set_xlim(2000, 10000)
        _ax.set_ylabel("ERK-KTR (C:N)")
        _ax.set_xlabel("pERK (au)")
        _ax.set_box_aspect(1)
        _fig.savefig(dataDir / f"fixed_live_correlation_p{_pi:04d}.png")
        plt.show()


if __name__ == "__main__":
    app.run()
