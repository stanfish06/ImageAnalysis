"""
Run the example notebooks on synthetic data and compare them with MATLAB references.

Usage: ``make test-notebooks``. For each notebook, copies its input to
notebooks/.run/<notebook>/<format>/, sets the notebook options to match, runs the
Jupyter notebook with nbclient and the marimo notebook as a script, and compares the
outputs with the MATLAB reference:

- preprocess_images: the tiles of the montage_weightedsample stitch parity case;
  stitched z-stacks, MIPs and previews
- combineSegmentations: the experiment folder of tests/data/combinesegmentations;
  final segmentations, overlays and _masks.mat files of MATLAB's script run
- singleCellQuantification*: the fixed, live and livequant folders of
  tests/data/singlecellquantification; positions.mat, meta_combined.mat, the CSV
  file and the fate histories of MATLAB's script runs
- makeMIP: the .ims tiles of tests/data/makemip; MIPs, stitched stacks and previews,
  meta.mat and upperleft.mat of MATLAB's script run
- makeOverview, makeOverview_unstructured: the .ims files of tests/data/makeoverview*;
  the preview file names of MATLAB's script runs (the images are compared by
  tests/test_makeoverview_script.py)
- make_previews: the MIPs of tests/data/make_previews, without labels; the preview
  JPEGs of MATLAB's script run
- makePositionsNoQuantification: the stitched stacks of tests/data/makepositions;
  positions.mat of MATLAB's script run
- makeXsections: the .ims stacks of tests/data/makexsections; the MIP PNGs of
  MATLAB's script run, and the names of its cross-section figures
- sumChannels: the MIPs of tests/data/sumchannels; the *_SUM.tif files of MATLAB's
  script run
- analyze_nucseg (and analyze_nucseg/timelapse): the synthetic snapshot and time-lapse
  plates of tests/data/nucseg; positions.mat, the overlays (up to the random nucleus
  colors), figure names and plotted values of MATLAB's two script runs
- analyze_live_vs_fixed: the synthetic live and fixed folders of tests/data/livefixed;
  the figure names and the mapping, means and correlation of MATLAB's script run
- analyze_snapshots_dirtyseg: the synthetic plate of tests/data/dirtyseg; the
  *_seg.tif overlays, efficiency, confluence and summary lines of MATLAB's script run
- analyze_fixed_integrated: the synthetic micropattern plate of
  tests/data/fixedintegrated; positions, counts, the profiles, densities, areas and
  contrast limits, and the image names (digits masked) of MATLAB's script run
- analyze_fixed_integrated_Z: the synthetic 3-D micropattern experiment of
  tests/data/fixedintegratedz; positions, counts, the cross-section and pie contrast
  limits, the (r, z) densities, the 1-D and 2-D profiles, positive fractions, areas,
  and the image names (digits masked) of MATLAB's script run
- heatmaps: the synthetic workspace of tests/data/heatmaps; the condition means,
  standard deviations and heatmap data of MATLAB's script run (captured from the
  notebook, CAPTURED)
"""

from __future__ import annotations

import os
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import nbformat
import numpy as np
from nbclient import NotebookClient
from scipy.io import loadmat

if TYPE_CHECKING:
    from collections.abc import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from heemskerklab.general.Metadata import Metadata  # noqa: E402
from matlab_reference.combineseg_reference import (  # noqa: E402
    SCRIPT_INPUT,
    compareScript,
)
from matlab_reference.dirtyseg_reference import CROP as DIRTYSEG_CROP  # noqa: E402
from matlab_reference.dirtyseg_reference import (  # noqa: E402
    SCRIPT_INPUT as DIRTYSEG_INPUT,
)
from matlab_reference.dirtyseg_reference import compareDirtyseg  # noqa: E402
from matlab_reference.fixedintegrated_reference import (  # noqa: E402
    NOTEBOOK_OPTIONS as FIXEDINTEGRATED_OPTIONS,
)
from matlab_reference.fixedintegrated_reference import (  # noqa: E402
    SCRIPT_INPUT as FIXEDINTEGRATED_INPUT,
)
from matlab_reference.fixedintegrated_reference import (  # noqa: E402
    VARIABLES as FIXEDINTEGRATED_VARS,
)
from matlab_reference.fixedintegrated_reference import (  # noqa: E402
    compareFixedIntegrated,
)
from matlab_reference.fixedintegratedz_reference import (  # noqa: E402
    NOTEBOOK_OPTIONS as FIXEDINTEGRATEDZ_OPTIONS,
)
from matlab_reference.fixedintegratedz_reference import (  # noqa: E402
    SCRIPT_INPUT as FIXEDINTEGRATEDZ_INPUT,
)
from matlab_reference.fixedintegratedz_reference import (  # noqa: E402
    VARIABLES as FIXEDINTEGRATEDZ_VARS,
)
from matlab_reference.fixedintegratedz_reference import (  # noqa: E402
    compareFixedIntegratedZ,
)
from matlab_reference.heatmaps_reference import (  # noqa: E402
    SCRIPT_INPUT as HEATMAPS_INPUT,
)
from matlab_reference.heatmaps_reference import compareHeatmaps  # noqa: E402
from matlab_reference.livefixed_reference import (  # noqa: E402
    SCRIPT_INPUT as LIVEFIXED_INPUT,
)
from matlab_reference.livefixed_reference import (  # noqa: E402
    VARIABLES as LIVEFIXED_VARS,
)
from matlab_reference.livefixed_reference import compareLiveFixed  # noqa: E402
from matlab_reference.makepositions_reference import (  # noqa: E402
    SCRIPT_INPUT as MAKEPOSITIONS_INPUT,
)
from matlab_reference.makepositions_reference import comparePositions  # noqa: E402
from matlab_reference.makexsections_reference import (  # noqa: E402
    INDEX_FIRST,
    INDEX_SECOND,
    compareXsections,
)
from matlab_reference.makexsections_reference import (  # noqa: E402
    SCRIPT_INPUT as XSECTIONS_INPUT,
)
from matlab_reference.mip_reference import SCRIPT_INPUT as MIP_INPUT  # noqa: E402
from matlab_reference.mip_reference import (  # noqa: E402
    compareScript as compareMIP,
)
from matlab_reference.nucseg_reference import (  # noqa: E402
    SCRIPT_INPUT as NUCSEG_INPUT,
)
from matlab_reference.nucseg_reference import (  # noqa: E402
    SNAPSHOT_VARS,
    TIMELAPSE_VARS,
    compareNucseg,
)
from matlab_reference.overview_reference import SCRIPT_ROOTS  # noqa: E402
from matlab_reference.overview_reference import (  # noqa: E402
    compareScript as compareOverview,
)
from matlab_reference.previews_reference import (  # noqa: E402
    SCRIPT_INPUT as PREVIEWS_INPUT,
)
from matlab_reference.previews_reference import comparePreviews  # noqa: E402
from matlab_reference.quantification_reference import (  # noqa: E402
    SCRIPT_INPUT as QUANTIFICATION_INPUT,
)
from matlab_reference.quantification_reference import (  # noqa: E402
    compareScript as compareQuantification,
)
from matlab_reference.stitch_reference import DATA_ROOT, collectOutputs  # noqa: E402
from matlab_reference.sumchannels_reference import (  # noqa: E402
    SCRIPT_INPUT as SUMCHANNELS_INPUT,
)
from matlab_reference.sumchannels_reference import compareSums  # noqa: E402

# ---- options ---------------------------------------------------------------
CASE = "montage_weightedsample"
RUN_ROOT = PROJECT_ROOT / "notebooks" / ".run"
JUPYTER_DIR = PROJECT_ROOT / "notebooks" / "jupyter"
MARIMO_DIR = PROJECT_ROOT / "notebooks" / "marimo"
# preprocess_images variable -> value that matches the stitch parity case
STITCH_OPTIONS = {
    "ext": '".ome.tif"',
    "gridsize": "(2, 3)",
    "montageOverlap": "20",
    "nucChannel": "1",
    "ngrids": "1",
    "conditions": '["ctrl"]',
    "channelLabel": '["DAPI", "GFP"]',
    "posPerCondition": "[1]",
    "seed": "3",
}
# outputs that the case options and the notebook defaults both determine
COMPARED = ("tifs", "mips", "previews")
# singleCellQuantification notebooks: experiment folder in the copied input
FIXED_OPTIONS = {"baseDir": 'Path("{runDir}") / "fixed"'}
LIVE_OPTIONS = {"dataDir": 'Path("{runDir}") / "livequant"'}
# makeOverview notebook variable -> value for the synthetic 2 x 2 plate
OVERVIEW_OPTIONS = {
    "conditions": '[["IGF 17nM", "LY 10uM"], ["RTKi 10uM", "SM"]]',
    "channelLabelIdx": "[[0, 0], [0, 0]]",
}
# makeMIP notebook variable -> value for the synthetic montage of tests/data/makemip
MIP_OPTIONS = {
    "conditions": '["well1"]',
    "posPerCondition": "4",
    "montageGridSize": "[2, 2]",
}


def _valueEnd(source: str, start: int) -> int:
    """End of an assigned value: its closing bracket if it opens one, else the line end."""
    if source[start] not in "([{":
        end = source.find("\n", start)
        return len(source) if end < 0 else end
    depth = 0
    for k in range(start, len(source)):
        if source[k] in "([{":
            depth += 1
        elif source[k] in ")]}":
            depth -= 1
            if depth == 0:
                return k + 1
    return len(source)


def setOptions(source: str, dataDir: Path, options: dict[str, str]) -> str:
    """
    Replace the option assignments in notebook code; {runDir} in a value is dataDir.

    A value that opens a bracket is replaced up to its closing bracket, so options can
    span several lines.
    """
    values = {"dataDir": f'Path("{dataDir}")', **options}
    for name, value in values.items():
        value = value.replace("{runDir}", str(dataDir))
        for match in reversed(
            list(re.finditer(rf"^(\s*){name} = ", source, flags=re.M))
        ):
            end = _valueEnd(source, match.end())
            source = source[: match.end()] + value + source[end:]
    return source


def prepareStitch(runDir: Path) -> None:
    """Fresh copy of the case tiles, without the meta.mat the notebook writes."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(DATA_ROOT / CASE / "input", runDir)
    (runDir / "meta.mat").unlink()
    (runDir / "opts.mat").unlink()


def prepareCombine(runDir: Path) -> None:
    """Fresh copy of the synthetic experiment folder."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(SCRIPT_INPUT, runDir)


def prepareQuantification(runDir: Path) -> None:
    """Fresh copy of the synthetic fixed and live experiment folders."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(QUANTIFICATION_INPUT, runDir)


def prepareMIP(runDir: Path) -> None:
    """Fresh copy of the synthetic .ims tiles."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(MIP_INPUT, runDir)


def prepareOverview(script: str) -> Callable[[Path], None]:
    """Fresh copy of the synthetic .ims files of a makeOverview script."""

    def prepare(runDir: Path) -> None:
        if runDir.exists():
            shutil.rmtree(runDir)
        shutil.copytree(SCRIPT_ROOTS[script] / "input", runDir)

    return prepare


def preparePreviews(runDir: Path) -> None:
    """Fresh copy of the synthetic MIPs and meta.mat."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(PREVIEWS_INPUT, runDir)


def prepareMakePositions(runDir: Path) -> None:
    """Fresh copy of the synthetic stitched stacks and meta.mat."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(MAKEPOSITIONS_INPUT, runDir)


def prepareXsections(runDir: Path) -> None:
    """Fresh copy of the synthetic .ims stacks."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(XSECTIONS_INPUT, runDir)


def prepareSumChannels(runDir: Path) -> None:
    """Fresh copy of the synthetic MIP folder."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(SUMCHANNELS_INPUT, runDir)


def prepareHeatmaps(runDir: Path) -> None:
    """Fresh copy of the synthetic workspace."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(HEATMAPS_INPUT, runDir)


def prepareFixedIntegrated(runDir: Path) -> None:
    """Fresh copy of the synthetic micropattern plate."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(FIXEDINTEGRATED_INPUT, runDir)


def prepareFixedIntegratedZ(runDir: Path) -> None:
    """Fresh copy of the synthetic 3-D micropattern experiment."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(FIXEDINTEGRATEDZ_INPUT, runDir)


def prepareNucseg(variant: str) -> Callable[[Path], None]:
    """Fresh copy of the synthetic plate of the variant."""

    def prepare(runDir: Path) -> None:
        if runDir.exists():
            shutil.rmtree(runDir)
        shutil.copytree(NUCSEG_INPUT / variant, runDir)

    return prepare


def prepareLiveFixed(runDir: Path) -> None:
    """Fresh copy of the synthetic live and fixed folders."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(LIVEFIXED_INPUT, runDir)


def prepareDirtyseg(runDir: Path) -> None:
    """Fresh copy of the synthetic plate."""
    if runDir.exists():
        shutil.rmtree(runDir)
    shutil.copytree(DIRTYSEG_INPUT, runDir)


def compareHistories(variant: str) -> Callable[[Path], list[str]]:
    """Compare a fixed-data run, including the histories the notebook pickles."""

    def compare(runDir: Path) -> list[str]:
        with (runDir / "fixed" / "histories.pkl").open("rb") as f:
            histories = pickle.load(f)
        return compareQuantification(variant, runDir, histories=histories)

    return compare


def captureCode(runDir: Path, names: list[str]) -> str:
    """Code that pickles the named notebook variables to runDir / CAPTURE_FILE."""
    items = ", ".join(f"{name!r}: {name}" for name in names)
    return (
        "import pickle as _pickle\n\n"
        f"with open({str(runDir / CAPTURE_FILE)!r}, 'wb') as _f:\n"
        f"    _pickle.dump({{{items}}}, _f)\n"
    )


def runJupyter(
    notebook: Path, runDir: Path, options: dict[str, str], capture: list[str]
) -> None:
    """Execute a Jupyter notebook with the given options in runDir."""
    nb: Any = nbformat.read(notebook, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = setOptions(cell.source, runDir, options)
    if capture:
        nb.cells.append(nbformat.v4.new_code_cell(captureCode(runDir, capture)))
    NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(runDir)}},
    ).execute()
    # executed copy, for inspection
    nbformat.write(nb, runDir / notebook.name)


def runMarimo(
    notebook: Path, runDir: Path, options: dict[str, str], capture: list[str]
) -> None:
    """Run a marimo notebook as a script with the given options in runDir."""
    script = runDir / notebook.name
    source = setOptions(notebook.read_text(), runDir, options)
    if capture:
        # a last cell that takes the variables as arguments, as marimo passes them
        body = "".join(
            f"    {line}\n" for line in captureCode(runDir, capture).splitlines()
        )
        cell = f"@app.cell\ndef _({', '.join(capture)}):\n{body}    return\n\n\n"
        anchor = 'if __name__ == "__main__":'
        source = source.replace(anchor, cell + anchor)
    script.write_text(source)
    # Agg: plt.show() in a script would otherwise open windows and block
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
        cwd=runDir,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )


def compareStitch(runDir: Path) -> list[str]:
    """Differences between the notebook run and the MATLAB reference of the case."""
    problems: list[str] = []
    ref = loadmat(DATA_ROOT / CASE / "reference.mat", simplify_cells=True)["out"]
    py = collectOutputs(runDir, None)
    for group in COMPARED:
        names = [str(n) for n in py[group]["names"]]
        refNames = [str(n) for n in np.atleast_1d(ref[group]["names"])]
        if names != refNames:
            problems.append(f"{group}: files {names} vs {refNames}")
            continue
        for name, a, b in zip(
            names, ref[group]["data"], py[group]["data"], strict=True
        ):
            if not np.array_equal(np.asarray(a), np.asarray(b)):
                problems.append(f"{name} differs")
    meta = Metadata.load(filename=runDir / "meta.mat")
    if not np.array_equal(np.asarray(meta.posPerCondition), [1]):
        problems.append(f"posPerCondition {meta.posPerCondition}")
    return problems


# notebook -> variables pickled to <runDir>/CAPTURE_FILE after the run, for results
# the notebook only shows in figures
CAPTURE_FILE = "notebook_variables.pkl"
CAPTURED: dict[str, list[str]] = {
    "heatmaps": ["conditionMeans", "conditionStd", "conditionMeansNorm", "heatmapData"],
    "analyze_snapshots_dirtyseg": ["efficiency", "confluence", "summaryLines"],
    "analyze_nucseg": ["nucmasks", "segMIPs", *SNAPSHOT_VARS],
    "analyze_nucseg/timelapse": ["nucmasks", "segMIPs", *TIMELAPSE_VARS],
    # lt for its mapped_idxs
    "analyze_live_vs_fixed": [v for v in LIVEFIXED_VARS if v != "mappedIdxs"] + ["lt"],
    "analyze_fixed_integrated": list(FIXEDINTEGRATED_VARS),
    # expression: the grid inside the hull of the cells (MATLAB: expressionGrid)
    "analyze_fixed_integrated_Z": [
        "expression" if v == "expressionGrid" else v for v in FIXEDINTEGRATEDZ_VARS
    ],
}

# notebook name -> (prepare input, options, compare with MATLAB)
NOTEBOOKS: dict[
    str,
    tuple[Callable[[Path], None], dict[str, str], Callable[[Path], list[str]]],
] = {
    "preprocess_images": (prepareStitch, STITCH_OPTIONS, compareStitch),
    "combineSegmentations": (prepareCombine, {}, compareScript),
    "singleCellQuantificationFixed": (
        prepareQuantification,
        FIXED_OPTIONS,
        compareHistories("fixed"),
    ),
    "singleCellQuantification": (
        prepareQuantification,
        FIXED_OPTIONS,
        lambda runDir: compareQuantification("MP", runDir),
    ),
    "singleCellQuantification2D": (
        prepareQuantification,
        FIXED_OPTIONS,
        compareHistories("2D"),
    ),
    "singleCellQuantificationLive": (
        prepareQuantification,
        LIVE_OPTIONS,
        lambda runDir: compareQuantification("live", runDir),
    ),
    "makeMIP": (prepareMIP, MIP_OPTIONS, lambda runDir: compareMIP(root=runDir)),
    "makeOverview": (
        prepareOverview("makeOverview"),
        OVERVIEW_OPTIONS,
        lambda runDir: compareOverview("makeOverview", runDir),
    ),
    "makeOverview_unstructured": (
        prepareOverview("makeOverview_unstructured"),
        {},
        lambda runDir: compareOverview("makeOverview_unstructured", runDir),
    ),
    # MATLAB's reference holds no text (no_text/insertText.m)
    "make_previews": (
        preparePreviews,
        {"insertLabels": "False"},
        lambda runDir: comparePreviews(root=runDir),
    ),
    "makePositionsNoQuantification": (
        prepareMakePositions,
        {},
        lambda runDir: comparePositions(root=runDir),
    ),
    # MATLAB's 1-based rows of the reference run, 0-based here
    "makeXsections": (
        prepareXsections,
        {"index": str(INDEX_FIRST - 1), "indexAlt": str(INDEX_SECOND - 1)},
        lambda runDir: compareXsections(root=runDir),
    ),
    "sumChannels": (
        prepareSumChannels,
        {},
        lambda runDir: compareSums(root=runDir),
    ),
    "analyze_nucseg": (
        prepareNucseg("snapshot"),
        {},
        lambda runDir: compareNucseg(root=runDir, variant="snapshot"),
    ),
    "analyze_nucseg/timelapse": (
        prepareNucseg("timelapse"),
        {
            "conditions": '[["0 min", "10 min", "30 min", "60 min"]]',
            "timelapse": "True",
            "FGFtimeseriesIdx": "[2, 0, 3, 1]",
        },
        lambda runDir: compareNucseg(root=runDir, variant="timelapse"),
    ),
    "analyze_live_vs_fixed": (
        prepareLiveFixed,
        {},
        lambda runDir: compareLiveFixed(root=runDir),
    ),
    "analyze_snapshots_dirtyseg": (
        prepareDirtyseg,
        {"cropSize": str(DIRTYSEG_CROP)},
        lambda runDir: compareDirtyseg(root=runDir),
    ),
    "heatmaps": (
        prepareHeatmaps,
        {},
        lambda runDir: compareHeatmaps(root=runDir),
    ),
    "analyze_fixed_integrated": (
        prepareFixedIntegrated,
        FIXEDINTEGRATED_OPTIONS,
        lambda runDir: compareFixedIntegrated(root=runDir),
    ),
    "analyze_fixed_integrated_Z": (
        prepareFixedIntegratedZ,
        FIXEDINTEGRATEDZ_OPTIONS,
        lambda runDir: compareFixedIntegratedZ(root=runDir),
    ),
}


def main() -> None:
    """Run every notebook in both formats and report differences from MATLAB."""
    failed = False
    for name, (prepare, options, compare) in NOTEBOOKS.items():
        # a key "<notebook>/<variant>" runs the notebook again with other options
        notebookName = name.split("/")[0]
        for label, run, notebook in (
            ("jupyter", runJupyter, JUPYTER_DIR / f"{notebookName}.ipynb"),
            ("marimo", runMarimo, MARIMO_DIR / f"{notebookName}.py"),
        ):
            runDir = RUN_ROOT / name / label
            prepare(runDir)
            run(notebook, runDir, options, CAPTURED.get(name, []))
            problems = compare(runDir)
            for problem in problems:
                print(f"{name} {label}: FAIL {problem}")
            if not problems:
                print(f"{name} {label}: ok, outputs in {runDir}")
            failed |= bool(problems)
    if failed:
        sys.exit("notebook outputs differ from the MATLAB reference")


if __name__ == "__main__":
    main()
