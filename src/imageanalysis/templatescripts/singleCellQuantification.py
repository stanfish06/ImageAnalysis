from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.correctChromaticAberration import correctChromaticAberration
from imageanalysis.general.Position import CellData, Position
from imageanalysis.general.shared import matlabSum, sprintf
from imageanalysis.micropattern.Colony import Colony
from imageanalysis.preprocessing.parseFilename import parseFilename
from imageanalysis.sixi.readIntensityValues import readIntensityValues
from imageanalysis.sixi.readoutFromMasks import readoutFromMasks
from imageanalysis.sixi.xyalignImageStack import xyalignImageStack
from imageanalysis.sixi.zShiftScale import zShiftScale

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from imageanalysis.general.LineageTrace import LineageTrace
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.sixi.makeNucCytMasks import NucCytMasks

IMAGE_TYPES = ("MP", "disordered")
# margin around nominal radius to exclude cells from, in micron; 96h colonies extend
# beyond 350 um
COLONY_MARGIN = 50
# cellData fields left out of the geometric columns of the data matrix
_EXCLUDED = ("XY", "nucLevel", "cytLevel", "NCratio", "background")
# MATLAB's cellData field order: the fields linkMasksInZ creates, then the nucstats
# of makeNucCytMasks; the data matrix columns follow it
_CELLDATA_ORDER = (
    "XY",
    "nucArea",
    "nucVolume",
    "nucZ",
    "Z",
    "nucOrientation",
    "nucMajorAxis",
    "nucMinorAxis",
    "nucCircularity",
)
# readouts in the data matrix and the prefixes of their column names
_READOUTS = {"nucLevel": "", "cytLevel": "cyto", "NCratio": "nc"}

Masks = list[dict[str, NDArray[np.int64]]]


@dataclass
class RoundAlignment:
    """
    Alignment of an imaging round to the first round.

    The inputs the scripts pass to ``xyalignImageStack`` and ``zShiftScale`` for
    every round after the first.

    Attributes
    ----------
    shiftyx : tuple of float
        xy shift, as ``alignImage`` takes it
    shiftz : float
        z shift in slices
    scalez : float
        z scaling factor
    nz1 : int
        number of slices of the first round
    """

    shiftyx: tuple[float, float]
    shiftz: float
    scalez: float
    nz1: int


def fileName(meta: Metadata, pidx: int) -> str:
    """
    File name of position pidx: MATLAB's ``meta.fileNames{pidx}``.

    MATLAB indexes the cell of file names linearly, column by column; the port keeps
    them as rows (conditions) of columns.
    """
    grid = meta.fileNames or []
    # one name per position, as batchMIP sets it
    names = [name for name in grid if isinstance(name, str)]
    if names:
        return names[pidx]
    nrows = len(grid)
    return str(grid[pidx % nrows][pidx // nrows])


def maskPrefix(meta: Metadata, pidx: int, segDir: str | Path, time: int = 0) -> str:
    """
    Name of the masks of position pidx before ``_masks.mat``.

    Parameters
    ----------
    meta : Metadata
        metadata of the first round
    pidx : int
        0-based position
    segDir : str or pathlib.Path
        folder of the segmentation, for ``parseFilename``
    time : int, optional
        0-based time point
    """
    nucChannel = meta.nucChannel or 0
    if not meta.fileNames:
        bare = Path(meta.filenameFormat or "").stem
        return sprintf(bare, pidx, nucChannel, time)
    barefname, ID = parseFilename(fname=fileName(meta, pidx), dataDir=segDir)
    if ID is None:
        return sprintf(barefname + "_w%.4d_t%.4d", nucChannel, time)
    return sprintf(barefname + "_p%.4d_w%.4d_t%.4d", int(ID), nucChannel, time)


def loadMasks(filename: str | Path) -> tuple[Masks, CellData, NDArray[np.bool_]]:
    """
    Load ``<prefix>_masks.mat`` as combineSegmentations saves it.

    Returns
    -------
    masks : list of dict
        per cell 'nucmask' and 'cytmask': 0-based column-major pixel indices
    cellData : CellData
        the saved cellData, 0-based (``XY``, ``nucZ``; ``Z`` in ``extra`` stays
        as saved)
    bgmask : numpy.ndarray
        background mask per slice, rows x columns x z
    """
    from matio import load_from_mat

    from imageanalysis.general.Position import (
        _cellDataFromMatlab,  # pyright: ignore[reportPrivateUsage]
    )

    variables: dict[str, Any] = dict(
        load_from_mat(  # pyright: ignore[reportArgumentType]
            file_path=Path(filename), variable_names=["masks", "cellData", "bgmask"]
        )
    )
    masks: Masks = []
    for element in np.ravel(variables["masks"], order="F"):
        masks.append(
            {
                name: np.asarray(element[name], dtype=np.float64)
                .ravel(order="F")
                .astype(np.int64)
                - 1
                for name in element.dtype.names
            }
        )
    cellData = _cellDataFromMatlab(variables["cellData"])[0]
    bgmask = np.asarray(variables["bgmask"]) != 0
    return masks, cellData, bgmask


def makePosition(
    meta: Metadata,
    pidx: int,
    imageType: str,
    segDir: str | Path,
    radii: Sequence[float] | None = None,
) -> Position:
    """
    Make the Position or Colony of position pidx, before its readout.

    Parameters
    ----------
    meta : Metadata
        metadata of the first round
    pidx : int
        0-based position
    imageType : str
        'MP' (micropatterned, a Colony) or 'disordered' (a Position)
    segDir : str or pathlib.Path
        folder of the segmentation, for ``parseFilename``
    radii : sequence of float, optional
        radius in micron of the micropatterns of each condition, for 'MP'
    """
    # condition index
    condi = int(np.flatnonzero(pidx >= meta.conditionStartPos)[-1])
    position: Position
    match imageType:
        case "MP":
            colony = Colony.from_metadata(meta=meta, ID=pidx)
            assert isinstance(colony, Colony)
            if radii is None:
                raise ValueError("imageType 'MP' needs radii")
            colony.setRadius(
                radiusMicron=radii[condi], resolution=float(meta.xres or 0)
            )
            colony.well = condi
            position = colony
        case "disordered":
            position = Position.from_metadata(meta=meta, ID=pidx)
        case _:
            raise ValueError(
                f"imageType must be one of {IMAGE_TYPES}, not {imageType!r}"
            )

    # shared properties between micropattern and disordered; fix: 0-based channels
    position.dataChannels = np.arange(position.nChannels or 0, dtype=np.int64)
    if meta.fileNames:
        name = fileName(meta, pidx)
        _, ID = parseFilename(fname=name, dataDir=segDir)
        position.filenameFormat = Path(name).name
        # MATLAB's setID(id + 1) is 1-based; an unparsed id stays empty
        position.setID(None if ID is None else int(ID))
    else:
        position.filenameFormat = meta.filenameFormat
        position.setID(pidx)
    return position


def loadChannel(
    position: Position,
    dataDir: str | Path,
    channel: int,
    time: int = 0,
    alignment: RoundAlignment | None = None,
    chromaticMeta: Metadata | None = None,
) -> NDArray[Any]:
    """
    Load one channel of a position, aligned to the first round and corrected.

    Parameters
    ----------
    position : Position
    dataDir : str or pathlib.Path
        folder of the round
    channel : int
        0-based channel
    time : int, optional
        0-based time point
    alignment : RoundAlignment, optional
        for a round after the first: apply shift and warping to the image stack, then
        z shift and scaling
    chromaticMeta : Metadata, optional
        metadata for ``correctChromaticAberration`` (singleCellQuantification.m);
        None leaves the stack uncorrected
    """
    img = position.loadImage(dataDir=dataDir, channels=channel, time=time)
    if alignment is not None:
        img = xyalignImageStack(img=img, shiftyx=alignment.shiftyx)
        img = zShiftScale(
            img=img, shift=alignment.shiftz, scale=alignment.scalez, nz1=alignment.nz1
        )
    if chromaticMeta is not None:
        img = correctChromaticAberration(img=img, chan=channel, meta=chromaticMeta)
    return img


def _alignment(
    alignments: Sequence[RoundAlignment | None] | None, ri: int
) -> RoundAlignment | None:
    """Alignment of round ri (0-based); every round after the first needs one."""
    if ri == 0:
        return None
    alignment = None if alignments is None else alignments[ri]
    if alignment is None:
        raise ValueError(f"round {ri + 1} needs a RoundAlignment to the first round")
    return alignment


def readLevels(
    position: Position,
    dataDirs: Sequence[str | Path],
    metas: Sequence[Metadata],
    masks: Masks,
    bgmask: NDArray[np.bool_],
    time: int = 0,
    alignments: Sequence[RoundAlignment | None] | None = None,
    chromaticAberration: bool = False,
) -> dict[str, NDArray[np.float64]]:
    """
    Read out intensities of every channel of every round with ``readIntensityValues``.

    Parameters
    ----------
    position : Position
    dataDirs : sequence of str or pathlib.Path
        folder of each round
    metas : sequence of Metadata
        metadata of each round
    masks : list of dict
        per cell 0-based 'nucmask' and 'cytmask' pixel indices
    bgmask : numpy.ndarray
        background mask per slice
    time : int, optional
        0-based time point
    alignments : sequence of RoundAlignment or None, optional
        one per round; the first round's entry is ignored
    chromaticAberration : bool, optional
        correct with ``correctChromaticAberration`` and the first round's metadata

    Returns
    -------
    dict
        'nucLevel', 'cytLevel', 'NCratio' (ncells x channels of all rounds) and
        'background' (channels of all rounds)
    """
    levels: dict[str, list[NDArray[np.float64]]] = {
        "nucLevel": [],
        "cytLevel": [],
        "NCratio": [],
        "background": [],
    }
    nrounds = len(dataDirs)
    for ri in range(nrounds):
        print(f"round {ri + 1} of {nrounds}")
        alignment = _alignment(alignments=alignments, ri=ri)
        nchannels = metas[ri].nChannels or 0
        ncells = len(masks)
        nucLevel = np.full((ncells, nchannels), np.nan, dtype=np.float64)
        cytLevel = np.full((ncells, nchannels), np.nan, dtype=np.float64)
        NCratio = np.full((ncells, nchannels), np.nan, dtype=np.float64)
        BG = np.full(nchannels, np.nan, dtype=np.float64)
        for ci in range(nchannels):
            img = loadChannel(
                position=position,
                dataDir=dataDirs[ri],
                channel=ci,
                time=time,
                alignment=alignment,
                chromaticMeta=metas[0] if chromaticAberration else None,
            )
            nL, cL, ncR, bg = readIntensityValues(img=img, masks=masks, bgmask=bgmask)
            nucLevel[:, ci] = nL
            cytLevel[:, ci] = cL
            NCratio[:, ci] = ncR
            BG[ci] = bg
        levels["nucLevel"].append(nucLevel)
        levels["cytLevel"].append(cytLevel)
        levels["NCratio"].append(NCratio)
        levels["background"].append(BG)
    return {
        name: np.concatenate(arrays, axis=1 if name != "background" else 0)
        for name, arrays in levels.items()
    }


def quantifyPosition(
    metas: Sequence[Metadata],
    pidx: int,
    dataDirs: Sequence[str | Path],
    segDir: str | Path,
    timeMasks: Sequence[tuple[Masks, CellData, NDArray[np.bool_]]],
    imageType: str = "disordered",
    radii: Sequence[float] | None = None,
    alignments: Sequence[RoundAlignment | None] | None = None,
    chromaticAberration: bool = False,
    margin: float = COLONY_MARGIN,
) -> Position:
    """
    Read out the nuclear and cytoplasmic levels of one position.

    Parameters
    ----------
    metas : sequence of Metadata
        metadata of each round
    pidx : int
        0-based position
    dataDirs : sequence of str or pathlib.Path
        folder of each round
    segDir : str or pathlib.Path
        folder of the segmentation
    timeMasks : sequence of tuple
        ``loadMasks`` output of each time point
    imageType : str, optional
        'MP' or 'disordered' (default)
    radii : sequence of float, optional
        micropattern radius in micron per condition, for 'MP'
    alignments : sequence of RoundAlignment or None, optional
        one per round, for rounds after the first
    chromaticAberration : bool, optional
        correct the non-nuclear channels (singleCellQuantification.m)
    margin : float, optional
        margin around the nominal radius in micron, for 'MP'
    """
    position = makePosition(
        meta=metas[0], pidx=pidx, imageType=imageType, segDir=segDir, radii=radii
    )
    cellData: list[CellData] = []
    ncells: list[int] = []
    for ti, (masks, cell, bgmask) in enumerate(timeMasks):
        levels = readLevels(
            position=position,
            dataDirs=dataDirs,
            metas=metas,
            masks=masks,
            bgmask=bgmask,
            time=ti,
            alignments=alignments,
            chromaticAberration=chromaticAberration,
        )
        for name, value in levels.items():
            setattr(cell, name, value)
        cellData.append(cell)
        ncells.append(len(masks))
    position.cellData = cellData
    position.ncells = np.asarray(ncells, dtype=np.int64)
    if isinstance(position, Colony):
        position.setCenter(margin=margin)
    return position


def quantifyPosition2D(
    metas: Sequence[Metadata],
    pidx: int,
    dataDirs: Sequence[str | Path],
    segDir: str | Path,
    masks: NucCytMasks,
    opts: dict[str, Any] | None = None,
    imageType: str = "disordered",
    radii: Sequence[float] | None = None,
    alignments: Sequence[RoundAlignment | None] | None = None,
    margin: float = COLONY_MARGIN,
) -> Position:
    """
    Read out one position from a 2-D segmentation with ``readoutFromMasks``.

    The geometry comes from the first round; the levels of later rounds are
    appended as more channels.

    Parameters
    ----------
    metas, pidx, dataDirs, segDir, imageType, radii, alignments, margin
        as ``quantifyPosition``
    masks : NucCytMasks
        masks of the 2-D segmentation (``makeNucCytMasks``)
    opts : dict, optional
        ``readoutFromMasks`` options
    """
    position = makePosition(
        meta=metas[0], pidx=pidx, imageType=imageType, segDir=segDir, radii=radii
    )
    nrounds = len(dataDirs)
    levels: dict[str, list[NDArray[np.float64]]] = {
        name: [] for name in ("nucLevel", "cytLevel", "NCratio", "background")
    }
    for ri in range(nrounds):
        print(f"round {ri + 1} of {nrounds}")
        alignment = _alignment(alignments=alignments, ri=ri)
        imgs = [
            loadChannel(
                position=position,
                dataDir=dataDirs[ri],
                channel=ci,
                alignment=alignment,
            )
            for ci in range(metas[ri].nChannels or 0)
        ]
        celldata = readoutFromMasks(imgs=imgs, masks=masks, opts=opts)
        for name in levels:
            levels[name].append(celldata[name])
        if ri == 0:
            position.cellData = [_cellDataFromReadout(celldata)]
            position.ncells = np.array([celldata["XY"].shape[0]], dtype=np.int64)
    cell = position.cellData[0]
    for name, arrays in levels.items():
        setattr(
            cell, name, np.concatenate(arrays, axis=1 if name != "background" else 0)
        )
    if isinstance(position, Colony):
        position.setCenter(margin=margin)
    return position


def _cellDataFromReadout(celldata: dict[str, NDArray[np.float64]]) -> CellData:
    """CellData from ``readoutFromMasks`` output; nucZ as integer slices."""
    cell = CellData()
    for name, value in celldata.items():
        setattr(cell, name, value.astype(np.int64) if name == "nucZ" else value)
    return cell


def colonyCenter(
    position: Position, radiusMicron: float, xres: float, margin: float = 20
) -> NDArray[np.float64]:
    """
    Center of the cells of a colony per time point, ignoring cells outside it.

    The area-weighted mean cell position, recomputed without the cells farther than
    the radius plus margin from it.

    Parameters
    ----------
    position : Position
    radiusMicron : float
        colony radius in micron
    xres : float
        micron per pixel
    margin : float, optional
        margin in micron

    Returns
    -------
    numpy.ndarray
        ntime x 2 (x, y), 0-based
    """
    radiusPixel = radiusMicron / xres
    ntime = position.nTime
    cm = np.zeros((ntime, 2), dtype=np.float64)
    for ti in range(ntime):
        # extractData setting center based on mean cell centroid; on 1-based
        # coordinates so the sums round as in MATLAB
        areas = np.asarray(position.cellData[ti].nucArea, dtype=np.float64)
        xys = np.asarray(position.cellData[ti].XY, dtype=np.float64) + 1
        cm[ti] = _weightedMean(areas=areas, xys=xys)

        # exclude cells/junk outside colony
        d = np.sqrt((xys[:, 0] - cm[ti, 0]) ** 2 + (xys[:, 1] - cm[ti, 1]) ** 2)
        outside = d > radiusPixel + margin / xres
        xys = xys[~outside]
        areas = areas[~outside]

        # recenter after removing junk outside
        cm[ti] = _weightedMean(areas=areas, xys=xys)
    return cm - 1


def _weightedMean(
    areas: NDArray[np.float64], xys: NDArray[np.float64]
) -> NDArray[np.float64]:
    """MATLAB's mean(areas.*xys)/mean(areas)."""
    n = areas.size
    weighted = areas[:, None] * xys
    meanXY = np.array([matlabSum(weighted[:, 0]), matlabSum(weighted[:, 1])]) / n
    return meanXY / (matlabSum(areas) / n)


def dataMatrix(
    positions: Sequence[Position],
    meta: Metadata,
    pidxs: Sequence[int],
    chans: Sequence[int],
    centers: NDArray[np.float64],
) -> pd.DataFrame:
    """
    Collect the cells of positions into one table for a CSV file.

    Columns: nuclear, cytoplasmic ('cyto') and N:C ratio ('nc') readouts of each
    channel in chans, named after the channel labels (duplicates numbered by
    ``renameDuplicateChannels``); then the other single-column cellData fields;
    then 'Colony' (1-based position), 'X', 'Y' (1-based pixels), 'CenterX',
    'CenterY' (1-based) and 'RadialDist' (micron from the center).

    The geometric fields follow MATLAB's cellData field order (as ``linkMasksInZ``
    creates them); other fields follow, in the order of ``CellData`` and its
    ``extra`` fields.

    Parameters
    ----------
    positions : sequence of Position
    meta : Metadata
        'channelLabel' and 'xres'
    pidxs : sequence of int
        0-based positions to include
    chans : sequence of int
        0-based channels to include
    centers : numpy.ndarray
        npositions x 2 colony centers (x, y), 0-based, as ``colonyCenter``
    """
    from dataclasses import fields as dataclassFields

    import pandas as pd

    from imageanalysis.sixi.renameDuplicateChannels import renameDuplicateChannels

    channelLabels = renameDuplicateChannels(meta.channelLabel or [])
    cls = [channelLabels[c] for c in chans]
    intnames = [pref + label for pref in _READOUTS.values() for label in cls]

    first = positions[pidxs[0]].cellData[0]
    names = [
        f.name
        for f in dataclassFields(first)
        if f.name != "extra" and getattr(first, f.name) is not None
    ] + list(first.extra)
    fields = sorted(
        (name for name in names if name not in _EXCLUDED),
        key=lambda name: (
            _CELLDATA_ORDER.index(name)
            if name in _CELLDATA_ORDER
            else len(_CELLDATA_ORDER)
        ),
    )
    varnames = [*fields, "Colony", "X", "Y", "CenterX", "CenterY", "RadialDist"]

    rows: list[NDArray[np.float64]] = []
    xres = float(meta.xres or 0)
    for pidx in pidxs:
        cell = positions[pidx].cellData[0]
        xys = np.asarray(cell.XY, dtype=np.float64) + 1
        ncell = xys.shape[0]
        # nuclear, cytoplasmic, and N:C ratio readouts in each channel
        intdata = np.column_stack(
            [np.asarray(getattr(cell, name))[:, list(chans)] for name in _READOUTS]
        ).reshape(ncell, -1)
        # data on nucleus geometry, cell position, etc.
        geometric = np.full((ncell, len(fields) + 6), np.nan, dtype=np.float64)
        for fi, name in enumerate(fields):
            value = cell.extra[name] if name in cell.extra else getattr(cell, name)
            value = np.asarray(value, dtype=np.float64).ravel()
            # nucZ is 0-based here, 1-based in MATLAB
            geometric[:, fi] = value + 1 if name == "nucZ" else value
        center = centers[pidx] + 1
        d = xres * np.sqrt(np.sum((xys - center) ** 2, axis=1))
        nf = len(fields)
        geometric[:, nf] = pidx + 1
        geometric[:, nf + 1 : nf + 3] = xys
        geometric[:, nf + 3] = center[0]
        geometric[:, nf + 4] = center[1]
        geometric[:, nf + 5] = d
        rows.append(np.hstack([intdata, geometric]))
    return pd.DataFrame(np.vstack(rows), columns=[*intnames, *varnames])


def dataMatrixName(dirs: Sequence[str]) -> str:
    """CSV file name: the first round's folder name up to its _RD<number>_ part."""
    import re

    match = re.search(r"_RD[1234567890]+_", dirs[0])
    # MATLAB's dirs{1}(1:I) keeps the underscore; no match keeps nothing
    return (dirs[0][: match.start() + 1] if match else "") + "datamatrix.csv"


def fateHistories(
    lt: LineageTrace,
    pidx: int,
    fields: Sequence[str],
    verified: NDArray[np.bool_] | None,
    fromStart: bool = True,
) -> list[dict[str, Any]]:
    """
    Histories of the live cells linked to fixed cells, fixed levels as fate markers.

    Builds a history from the tracking graph for each cell of the last live frame,
    keeps those that start at the first time point (optional in the script) and are
    mapped to a fixed cell, marks them verified, and gives each the fixed cell's
    ``nucLevel`` as 'fateMarkers'. Sets ``lt.histories[pidx]``.

    Parameters
    ----------
    lt : LineageTrace
        after ``mapPoints`` for pidx
    pidx : int
        0-based position
    fields : sequence of str
        cellData fields of the histories
    verified : numpy.ndarray or None
        per cell of the last live frame whether its track was verified; None marks
        every history unverified
    fromStart : bool, optional
        only keep histories of cells tracked all the way back to the first time point

    Raises
    ------
    RuntimeError
        when the last cell of a history is not the live cell nearest its position
        ("indexing is messed up somewhere")
    """
    from imageanalysis.live.graphSignalingHistories import graphSignalingHistories

    live = lt.live_position[pidx]
    ncells = live.ncells
    assert ncells is not None
    # build single-cell histories from the tracking digraph for each cell in the
    # last frame of the live data
    histories = graphSignalingHistories(
        P=live, G=live.G, fields=list(fields), idxs=np.arange(int(ncells[-1]))
    )
    if fromStart:
        histories = [h for h in histories if h["Time"][0] == 0]
    # values become arrays and the bool 'verified'
    histories = cast("list[dict[str, Any]]", histories)

    XYfinal = np.asarray(live.cellData[-1].XY, dtype=np.float64)
    assert lt.mapped_idxs is not None
    mapped = lt.mapped_idxs[pidx]
    assert mapped is not None
    fixedLevels = lt.fixed_position[pidx].cellData[0].nucLevel
    assert fixedLevels is not None

    # only keep histories mapped to fixed data; this only works if the positions
    # were not cropped for tracking
    histories = [h for h in histories if np.isin(h["CellIdxs"][-1], mapped)]
    for history in histories:
        # mark each cell as verified or not
        last = int(history["CellIdxs"][-1])
        history["verified"] = (
            bool(verified[last]) if verified is not None and verified.size else False
        )
        # determine index of final cell in the history
        xy = np.asarray(history["XY"], dtype=np.float64).reshape(-1, 2)[-1]
        d = np.sum((XYfinal - xy) ** 2, axis=1)
        if int(np.argmin(d)) != last:
            raise RuntimeError("indexing is messed up somewhere")
        fixedIdx = np.flatnonzero(mapped == last)
        history["fateMarkers"] = fixedLevels[fixedIdx, :]
    lt.histories[pidx] = histories
    return histories
