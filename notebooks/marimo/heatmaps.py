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
    # Heatmaps

    Python version of `template scripts/heatmaps.m`: the mean and standard deviation of the nuclear levels per condition, normalized per channel to [0, 1], shown as heatmaps of Activin by CHIR condition.

    Input in `dataDir`: a `.mat` file with the variable `positions` (a Position array with `cellData.nucLevel`), the positions of each condition consecutive.

    Output: heatmap figures, drawn with matplotlib. Conditions with the same Activin and CHIR label are averaged, as MATLAB's `heatmap` does; label pairs without a condition are gray.

    Set the options in the cells below, then run all cells. Indices count from 0.
    """)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from imageanalysis.general.Position import Position
    from imageanalysis.general.shared import matlabSum

    # raw data location
    dataDir = Path("/path/to/experiment")
    workspace = "updatedworkspace201117.mat"
    return Position, dataDir, matlabSum, np, plt, workspace


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conditions
    """)


@app.cell
def _():
    # Activin and CHIR label of each condition, in position order
    Activin_labels = (
        ["SB10", "x", "A100"] * 6
        + ["A10", "A10", "A30", "A30", "SB30A100", "SB30A100", "SB100", "SB100"]
        + ["SB10A100"] * 5
        + ["mtesr"]
    )
    CHIR_labels = (
        ["IWP2"] * 3
        + ["x"] * 3
        + ["C1"] * 3
        + ["C3"] * 3
        + ["C6"] * 3
        + ["C10"] * 3
        + ["C3", "C6", "C3", "C6", "C3", "C6", "C3", "C6", "x", "C1", "C3", "C6", "C10"]
        # MATLAB labels this 'Mtesr', which its heatmap order 'mtesr' never shows
        + ["mtesr"]
    )

    # heatmap row (CHIR) and column (Activin) order
    CHIR_labels_order = ["C10", "C6", "C3", "C1", "x", "IWP2", "mtesr"]
    Activin_labels_order = [
        "mtesr",
        "SB10",
        "x",
        "SB30A100",
        "SB10A100",
        "A10",
        "A30",
        "A100",
    ]

    channelLabels = ["DAPI", "BRA", "EOMES", "SOX2"]
    # channels to show as heatmaps
    channelsToPlot = [1, 2]

    # positions per condition, and positions to ignore (0-based)
    posPerCondition = 4
    excludePositions = [18]
    return (
        Activin_labels,
        Activin_labels_order,
        CHIR_labels,
        CHIR_labels_order,
        channelLabels,
        channelsToPlot,
        excludePositions,
        posPerCondition,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Condition means and standard deviations
    """)


@app.cell
def _(
    CHIR_labels,
    Position,
    channelLabels,
    dataDir,
    excludePositions,
    matlabSum,
    np,
    posPerCondition,
    workspace,
):
    positions = Position.load(filename=dataDir / workspace)

    nConditions = len(CHIR_labels)
    nChannels = len(channelLabels)

    conditionMeans = np.zeros((nConditions, nChannels))
    conditionStd = np.zeros((nConditions, nChannels))
    for cii in range(nConditions):
        startci = posPerCondition * cii
        conditionIdx = [
            p
            for p in range(startci, startci + posPerCondition)
            if p not in excludePositions
        ]
        # concatenate the nuclear levels tables for the different positions of the
        # condition
        conditionNucLevels = np.concatenate(
            [cell.nucLevel for p in conditionIdx for cell in positions[p].cellData],
            axis=0,
        )
        n = conditionNucLevels.shape[0]
        for ci in range(nChannels):
            # mean and std(x, 1) (normalized by n), summed in MATLAB's order
            values = conditionNucLevels[:, ci]
            mu = matlabSum(values) / n
            conditionMeans[cii, ci] = mu
            conditionStd[cii, ci] = np.sqrt(matlabSum(np.abs(values - mu) ** 2) / n)

    # normalize
    levelRange = conditionMeans.max(axis=0) - conditionMeans.min(axis=0)
    conditionMeansNorm = (conditionMeans - conditionMeans.min(axis=0)) / levelRange
    return conditionMeansNorm, nConditions


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Heatmaps
    """)


@app.cell
def _(
    Activin_labels,
    Activin_labels_order,
    CHIR_labels,
    CHIR_labels_order,
    channelLabels,
    channelsToPlot,
    conditionMeansNorm,
    matlabSum,
    nConditions,
    np,
    plt,
):
    heatmapData = {}
    for _ci in channelsToPlot:
        levels = conditionMeansNorm[:, _ci]
        # mean of the conditions with each label pair, NaN where there are none
        data = np.full((len(CHIR_labels_order), len(Activin_labels_order)), np.nan)
        for r, chir in enumerate(CHIR_labels_order):
            for c, activin in enumerate(Activin_labels_order):
                match = [
                    levels[k]
                    for k in range(nConditions)
                    if CHIR_labels[k] == chir and Activin_labels[k] == activin
                ]
                if match:
                    data[r, c] = matlabSum(np.array(match)) / len(match)
        heatmapData[_ci] = data

        fig, ax = plt.subplots(figsize=(8, 6))
        cmap = plt.get_cmap("bone").with_extremes(bad="lightgray")
        image = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, aspect="auto")
        for (r, c), value in np.ndenumerate(data):
            if not np.isnan(value):
                ax.text(
                    c,
                    r,
                    f"{value:.4g}",
                    ha="center",
                    va="center",
                    color="black" if value > 0.5 else "white",
                )
        ax.set_xticks(
            range(len(Activin_labels_order)), Activin_labels_order, rotation=90
        )
        ax.set_yticks(range(len(CHIR_labels_order)), CHIR_labels_order)
        ax.set_xlabel("Activin_labels")
        ax.set_ylabel("CHIR_labels")
        ax.set_title(f"Normalized means of {channelLabels[_ci]}")
        fig.colorbar(image, ax=ax)
        plt.show()


if __name__ == "__main__":
    app.run()
