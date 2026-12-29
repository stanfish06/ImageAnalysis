from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from .digraph import INDEX_NODE_COLUMNS, digraph
from .matfile import (
    column,
    emptyDouble,
    emptyStruct,
    hasFields,
    isEmpty,
    isUnset,
    row,
    scalar,
    structArray,
    toStr,
    vector,
)
from .shared import matlabRound, matlabSum, median, sprintf
from .tree import tree as _tree

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_BIOFORMATS_EXT = frozenset({".vsi", ".oif", ".oib", ".ims", ".nd2"})
_TIFF_EXT = frozenset({".tif", ".btf"})
_FLAT_EXT = frozenset({".jpg", ".png"})

_POS_MARKER = re.compile(r"_[Ffwptm][0-9]+")
_POS_INDEX = re.compile(r"_[Ffpm]([0-9]+)")
_MONTAGE_MARKER = re.compile(r"[mf][0-9]+")

# variable name lab scripts use: save(fullfile(dataDir,'positions.mat'),'positions')
_MAT_VARIABLE = "positions"
# cellData fields stored as nCells x 1 columns in MATLAB
_CELL_COLUMNS = (
    "area",
    "cytMaskArea",
    "nucArea",
    "nucOrientation",
    "nucMajorAxis",
    "nucMinorAxis",
    "nucCircularity",
)


def _as_zstack(plane: NDArray[Any]) -> NDArray[Any]:
    """Give a ``(y, x)`` plane an explicit trailing z axis."""
    return plane[:, :, np.newaxis] if plane.ndim == 2 else plane


@dataclass
class CellData:
    """
    Data class to store single-cell data for one time point.

    Attributes
    ----------
    XY : numpy.ndarray or None
    nucZ : numpy.ndarray or None
    area : numpy.ndarray or None
    cytMaskArea : numpy.ndarray or None
        nCells array: number of pixels in in each cytoplasmic mask
    nucLevel: numpy.ndarray or None
        nCell x nChannels array
    cytLevel: numpy.ndarray or None
        nCell x nChannels array
    NCratio : numpy.ndarray or None
    background : numpy.ndarray or None
        nChannels array
    nucmask, cytmask : list of numpy.ndarray or None
    nucArea, nucOrientation, nucMajorAxis, nucMinorAxis, nucCircularity : numpy.ndarray or None
    labels : numpy.ndarray or None
    extra : dict
        fields this class does not define, e.g. from positions.mat files written
        by older MATLAB code; kept as mat-io loaded them and written back by
        ``Position.save``
    """

    # basic properties
    XY: NDArray[np.float64] | None = None
    nucZ: NDArray[np.int64] | None = None
    area: NDArray[np.float64] | None = None
    cytMaskArea: NDArray[np.float64] | None = None
    nucLevel: NDArray[np.float64] | None = None
    cytLevel: NDArray[np.float64] | None = None
    NCratio: NDArray[np.float64] | None = None
    background: NDArray[np.float64] | None = None
    # nuclear and cytoplasmic masks per cell
    nucmask: list[NDArray[np.int64]] | None = None
    cytmask: list[NDArray[np.int64]] | None = None
    # nuclear geometry
    nucArea: NDArray[np.float64] | None = None
    nucOrientation: NDArray[np.float64] | None = None
    nucMajorAxis: NDArray[np.float64] | None = None
    nucMinorAxis: NDArray[np.float64] | None = None
    nucCircularity: NDArray[np.float64] | None = None
    # cell labels
    labels: NDArray[np.int64] | None = None
    # fields from positions.mat that this class does not define
    extra: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        """To be added later."""
        return ""


@dataclass
class Position:
    """
    Data class to store cell data in a field of view.

    Attributes
    ----------
    ncells : numpy.ndarray or None
        number of cells
    cellData : list of CellData
        structure array indexed by time
    timeTraces : dict
        structure: reorganizes cellData
        - nucLevelAvg:    vector indexed by time
        - cytLevelAvg
        - background
        NOT IMPLEMENTED YET: traces of tracked cells
    dataChannels : numpy.ndarray or None
        we may not want to quantify all channels, 0-based
    nChannels : int
        number of colors imaged
    nucChannel : int
        nuclear channel, 0-based
    nTime : int
        number of time points
    filenameFormat : str or None
        e.g. ``"colony_MIP_p%.4d_w%.4d.tif"``. Any directory component is
        stripped on construction.
    tree : tree or Any
        stores a tree object with tracks (deprecated); node contents are
        0-based cell indices per time point, NaN where the track is absent
    G : digraph or None
        graph with links from tracking; node indices and the node columns
        ``frame`` and ``cellidx`` are 0-based
    ID : int or None
        identifier of colony, 0-based
    extra : dict
        properties this class does not define, e.g. from positions.mat files
        written by older MATLAB code; kept as mat-io loaded them and written back
        by ``save``
    """

    # The 4 positional fields to reproduce the ``if nargin == 4``
    # route in the original constructor
    nChannels: int | None = None
    filenameFormat: str | None = None
    nTime: int = 1
    nucChannel: int = 0
    # Other fields
    ncells: NDArray[np.int64] | None = None
    cellData: list[CellData] = field(default_factory=list)
    timeTraces: dict[str, Any] = field(default_factory=dict)
    dataChannels: NDArray[np.int64] | None = None
    tree: _tree | Any = None
    G: digraph | Any = None
    # A protected property in the original Matlab class
    _ID: int | None = None
    # properties from positions.mat that this class does not define
    extra: dict[str, Any] = field(default_factory=dict)

    def __setattr__(self, name: str, value: Any, /) -> None:
        # Make ID protected as in the original Matlab code
        if name == "_ID" and "_ID" in self.__dict__:
            raise AttributeError("_ID is protected. Set via setID")
        object.__setattr__(self, name, value)

    @property
    def ID(self) -> int | None:
        """Identifier of colony, 0-based."""
        return self._ID

    def setID(self, ID: int | None) -> None:
        """Set the identifier of colony."""
        object.__setattr__(self, "_ID", ID)

    def __post_init__(self) -> None:
        """Strip off path in case it was provided."""
        if self.filenameFormat:
            self.filenameFormat = Path(self.filenameFormat).name

    @property
    def filename(self) -> str:
        """Filename for this position."""
        if not self.filenameFormat:
            raise ValueError("filenameFormat is not set")
        if self.ID is None:
            raise ValueError(f"{self.filenameFormat!r} needs an ID, but ID is None")
        return sprintf(self.filenameFormat, self.ID)

    @property
    def barefilename(self) -> str:
        """Filename without extension."""
        if not self.filenameFormat:
            raise ValueError("filenameFormat is not set")
        return self.filenameFormat[:-4]

    @classmethod
    def from_metadata(cls, meta: Any, ID: int | None = None) -> Position:
        """
        Build a position from a Metadata instance and ID (optional).

        Position(meta)
        Position(meta, id)

        Parameters
        ----------
        meta : Metadata
        ID : int or None, optional
            identifier of colony, 0-based.
        """
        nChannels = meta.nChannels
        filenameFormat: str | None = meta.filenameFormat
        nTime = meta.nTime
        nucChannel = meta.nucChannel

        # same route as the ``if nargin == 2``
        if ID is not None:
            posPerCondition = np.atleast_1d(np.asarray(meta.posPerCondition))
            if posPerCondition.size > 1:
                startPos = np.asarray(meta.conditionStartPos)
                conditionIdx = int(np.flatnonzero(startPos <= ID)[-1])
                conditionPos = ID - int(startPos[conditionIdx])
            else:
                # backwards compatibility
                perCondition = int(posPerCondition[0])
                """
                original code uses ceil for 1-based indexing in matlab
                - so ID = 2 and posPerCondition = 3 yeild 1, first conidtion
                - for 0-based indexing, floor should be used instead
                """
                conditionIdx = ID // perCondition
                conditionPos = ID % perCondition
            if not filenameFormat and meta.fileNames:
                # a plate grid indexed linearly, as MATLAB fileNames{conditionIdx}
                filenameFormat = meta.fileNamesLinear[conditionIdx][conditionPos]

        return cls(
            nChannels=nChannels,
            filenameFormat=filenameFormat,
            nTime=nTime,
            nucChannel=nucChannel,
            _ID=ID,
        )

    @classmethod
    def load(cls, filename: str | Path) -> list[Position]:
        """
        Load the positions saved by MATLAB or by ``save``.

        Lab scripts store positions with ``save(fullfile(dataDir,'positions.mat'),
        'positions')``, an array of ``Position`` objects; this reads that variable
        and returns the array in MATLAB's order.

        Conversions to the port's conventions: ``ID``, ``cellData.XY``,
        ``cellData.nucZ`` and the ``cellData.nucmask``/``cytmask`` pixel indices
        become 0-based (channels are 0-based in MATLAB already), column vectors
        become 1-D arrays, ``[]`` becomes None. ``tree`` and ``G`` (a MATLAB
        ``digraph``) become 0-based ``tree`` and ``digraph`` objects. Properties and
        cellData fields this class does not define go to ``extra``.

        Parameters
        ----------
        filename : str or pathlib.Path
            .mat file with the variable ``positions``

        Raises
        ------
        ValueError
            for an array of a class other than ``Position`` or ``Colony``
        """
        from matio import load_from_mat

        # mat-io annotates the return as a list; it is a dict of variables
        variables = cast(
            "dict[str, Any]",
            load_from_mat(file_path=Path(filename), variable_names=[_MAT_VARIABLE]),
        )
        if _MAT_VARIABLE not in variables:
            raise ValueError(f"{filename} has no variable {_MAT_VARIABLE!r}")
        value = variables[_MAT_VARIABLE]
        from ..micropattern.Colony import Colony

        classes: dict[str, type[Position]] = {"Position": Position, "Colony": Colony}
        classname = getattr(value, "classname", None)
        if classname not in classes:
            raise ValueError(
                f"{_MAT_VARIABLE!r} in {filename} is not a Position or Colony array: "
                f"{classname or type(value).__name__}"
            )
        positionClass = classes[classname]
        # a 1x1 object array loads as one object
        objects = [value] if np.ndim(value) == 0 else list(np.ravel(value, order="F"))
        positions: list[Position] = []
        for obj in objects:
            values = dict(obj.properties)
            position = positionClass()
            position._setFromMatlab(values=values)
            # properties this class does not define
            position.extra = values
            positions.append(position)
        return positions

    @staticmethod
    def save(filename: str | Path, positions: Sequence[Position]) -> None:
        """
        Save positions to a .mat file that loads in MATLAB as a ``Position`` array.

        Reverses the conversions of ``load``. An empty ``cellData`` or
        ``timeTraces`` is written as ``struct()``, what the MATLAB constructor
        sets.

        Parameters
        ----------
        filename : str or pathlib.Path
            e.g. ``dataDir / "positions.mat"``
        positions : sequence of Position
        """
        from matio import save_to_mat
        from matio.utils.matclass import MatlabOpaque, MatlabOpaqueArray

        classnames = {type(position).__name__ for position in positions}
        # a MATLAB object array holds one class
        if len(classnames) > 1:
            raise ValueError(f"positions mix classes {sorted(classnames)}")
        classname = classnames.pop() if classnames else "Position"
        objects = np.empty((1, len(positions)), dtype=object)
        for i, position in enumerate(positions):
            objects[0, i] = MatlabOpaque(
                properties={**position._toMatlab(), **position.extra},
                classname=classname,
            )
        save_to_mat(
            file_path=Path(filename),
            mdict={_MAT_VARIABLE: MatlabOpaqueArray(objects, classname=classname)},
            version="v7",
        )

    def _setFromMatlab(self, values: dict[str, Any]) -> None:
        """
        Set the fields from MATLAB property values, popping the properties used.

        Parameters
        ----------
        values : dict
            property name -> value as returned by mat-io; what is left over goes to
            ``extra``
        """
        filenameFormat = values.pop("filenameFormat", None)
        self.filenameFormat = None if isUnset(filenameFormat) else toStr(filenameFormat)
        for name in ("nChannels", "nTime", "nucChannel"):
            value = values.pop(name, None)
            # an unset nTime or nucChannel (Position() with no arguments) keeps the
            # dataclass default
            if not isUnset(value):
                setattr(self, name, int(np.asarray(value).item()))
        ID = values.pop("ID", None)
        if not isUnset(ID):
            # MATLAB position IDs are 1-based
            self.setID(int(np.asarray(ID).item()) - 1)
        ncells = values.pop("ncells", None)
        self.ncells = None if isUnset(ncells) else vector(ncells, np.int64)
        # channel numbers are 0-based in MATLAB too
        dataChannels = values.pop("dataChannels", None)
        self.dataChannels = (
            None if isUnset(dataChannels) else vector(dataChannels, np.int64)
        )
        self.cellData = _cellDataFromMatlab(values.pop("cellData", None))
        self.timeTraces = _timeTracesFromMatlab(values.pop("timeTraces", None))
        self.tree = _treeFromMatlab(values.pop("tree", None))
        self.G = _digraphFromMatlab(values.pop("G", None))

    def _toMatlab(self) -> dict[str, Any]:
        """Convert the fields to MATLAB property values; reverses ``_setFromMatlab``."""
        return {
            "ncells": row(self.ncells),
            "cellData": _cellDataToMatlab(self.cellData),
            "timeTraces": _timeTracesToMatlab(self.timeTraces),
            "dataChannels": row(self.dataChannels),
            "nChannels": scalar(self.nChannels),
            "nucChannel": scalar(self.nucChannel),
            "nTime": scalar(self.nTime),
            "filenameFormat": self.filenameFormat or emptyDouble(),
            "tree": _treeToMatlab(self.tree),
            "G": _digraphToMatlab(self.G),
            "ID": scalar(None if self.ID is None else self.ID + 1),
        }

    def __repr__(self) -> str:
        """To be added later."""
        return ""

    # saving and loading
    # ---------------------------------

    def loadImage(
        self,
        dataDir: str | Path,
        channels: int | Sequence[int] | None = None,
        time: int = 0,
    ) -> NDArray[Any]:
        """
        Load position image.

        Parameters
        ----------
        dataDir : str or pathlib.Path
            main data directory
        channels : int or sequence of int or None, optional
            desired channels to be loaded, leave empty for all, 0-based
        time : int, optional
            time to load, 0-based

        Returns
        -------
        numpy.ndarray
            loaded image. ``(y, x, z)`` for one channel. Several channels are concatenated
            along the third axis as ``cat(3, img{:})`` does, which interleaves
            channel and z when both exceed one.
        """
        if channels is None:
            channelList = list(range(self.nChannels or 0))
        elif isinstance(channels, int):
            channelList = [channels]
        else:
            channelList = list(channels)
        # The original code has ``if ~exist('useMIP','var')`` dead code, ignore here

        dataDir = Path(dataDir)
        ext = Path(self.filenameFormat or "").suffix

        if ext in _TIFF_EXT or ext in _FLAT_EXT:
            return self._loadPlanarImage(
                dataDir, channelList, time, flat=ext in _FLAT_EXT
            )
        # bioformats
        if ext in _BIOFORMATS_EXT:
            return self._loadBioformatsImage(dataDir, channelList, time)
        raise ValueError(f"unknown format {ext!r}")

    def _loadPlanarImage(
        self,
        dataDir: Path,
        channels: Sequence[int],
        time: int,
        flat: bool,
    ) -> NDArray[Any]:
        """
        Load tif, btf, png or jpg planes.

        Parameters
        ----------
        dataDir : pathlib.Path
        channels : sequence of int
            0-based.
        time : int
            0-based.
        flat : bool
            True for single-plane formats, which have no pages.
        """
        import tifffile

        fmt = self.filenameFormat or ""
        head = re.split(r"_F[0-9]", fmt)
        if len(head) > 1:
            fmt = head[0] + "_MIP_p%.4d_w%.4d.tif"

        hasTime = "_t" in fmt
        hasChannel = "_c" in fmt or "_w" in fmt
        planes: list[NDArray[Any]] = []

        for channel in channels:
            if hasTime and hasChannel:
                fname = sprintf(fmt, self.ID or 0, channel, time)
                page: int | None = None
            elif hasChannel:
                # this doesn't handle z and t in the same tiff
                fname = sprintf(fmt, self.ID or 0, channel)
                page = time
            else:
                # this doesn't handle z and t in the same tiff
                fname = sprintf(fmt, self.ID or 0)
                page = time

            path = dataDir / fname
            if flat:
                planes.append(_as_zstack(np.asarray(tifffile.imread(path))))
            elif page is None:
                # tifffile yields (z, y, x) for a multipage file.
                stack = np.asarray(tifffile.imread(path))
                planes.append(
                    np.moveaxis(stack, 0, -1) if stack.ndim == 3 else _as_zstack(stack)
                )
            else:
                with tifffile.TiffFile(path) as tif:
                    planes.append(_as_zstack(np.asarray(tif.pages[page].asarray())))

        return np.concatenate(planes, axis=2)

    def _loadBioformatsImage(
        self,
        dataDir: Path,
        channels: Sequence[int],
        time: int,
    ) -> NDArray[Any]:
        """
        Load a bioformats-backed image.

        Parameters
        ----------
        dataDir : pathlib.Path
        channels : sequence of int
            0-based.
        time : int
            0-based.
        """
        from bioio import BioImage

        path = dataDir / self.filename
        image = BioImage(path)

        if len(image.scenes) > 1 and path.suffix == ".nd2":
            image.set_scene(self.ID or 0)

        stack = image.get_image_data("YXCZ", T=time, C=list(channels))
        return np.squeeze(np.asarray(stack))

    def loadSegmentation(
        self,
        dataDir: str | Path,
        channel: int,
        segfileformat: str | None = None,
    ) -> NDArray[np.bool_] | None:
        """
        Load segmentation.

        Segmentation is expected to have the same name as the raw data but with
        .tif -> '_Simple Segmentation.h5'. By convention use green for
        foreground in Ilastik.

        Parameters
        ----------
        dataDir : str or pathlib.Path
            main data directory
        channel : int
            0-based.
        segfileformat : str or None, optional
            Explicit format taking the channel as its only argument. Skips the
            filename guessing.

        Returns
        -------
        numpy.ndarray or None
            binary image of nuclei, or None when no matching file exists.
        """
        import h5py

        dataDir = Path(dataDir)

        if segfileformat is not None:
            fname: Path | None = dataDir / sprintf(segfileformat, channel)
        else:
            fname = self._findSegmentationFile(dataDir, channel)

        if fname is None or not fname.exists():
            warnings.warn(
                f"segmentation for channel {channel} not found in {dataDir}",
                stacklevel=2,
            )
            return None

        # actually reading the file
        with h5py.File(fname, "r") as handle:
            # h5read reverses the stored axis order, .T reproduces it
            raw = np.asarray(handle["/exported_data"]).T

        # Probabilities -> treshold to get binary, this is not set up to deal
        # with more than 2 classes yet (fg/bg). Simple Segmentation (could be
        # more than 2 classes) is taken as is.
        seg = np.squeeze(raw[0:1] >= 0.5) if raw.shape[0] > 1 else np.squeeze(raw)

        # Ilastik output data has xy transposed
        axes = (1, 0) if seg.ndim == 2 else (1, 0, 2)
        return np.asarray(np.transpose(seg, axes))

    def _findSegmentationFile(self, dataDir: Path, channel: int) -> Path | None:
        """
        Guess the segmentation filename from the naming conventions.

        possible cases for filename vs segmentation:
        1) 1.a) Andor multiposition
           blabla_F00.ims -> blabla_MIP_p0000_w0000.tif
                          -> blabla_MIP_p0000_w0000_Simple Segmentation.h5
           1.b) can use MIP instead of raw data for quantification
        2) Snaps with well names for condition
           A1_blabla.vsi  -> A1_blabla_MIP_w0000.tif
                          -> A1_blabla_MIP_w0000_Simple Segmentation.h5

        Parameters
        ----------
        dataDir : pathlib.Path
        channel : int
            0-based.
        """
        filename = self.filename

        # split by _ <letter> <number>
        head = _POS_MARKER.split(filename)[0]
        # get the position index from the raw data
        match = _POS_INDEX.search(filename)
        positionIdx = int(match.group(1)) if match else 0
        # add MIP if the 'raw' data filename is not a MIP (usual case) because
        # we always segment MIPS. 'raw' data is MIP for the stitched grids
        stem = "_p%.4d" if "_MIP" in head else "_MIP_p%.4d"
        # case 1 then case 2
        candidates = [head + stem % positionIdx, filename[:-4]]

        # find the first barefname for which there is an h5 file
        listing: list[Path] = []
        for candidate in candidates:
            listing = sorted(dataDir.glob(candidate + "*.h5"))
            if listing:
                break
        else:
            raise FileNotFoundError(
                f"segmentation for {filename} for channel {channel} "
                f"not found in {dataDir}"
            )

        # DON'T DROP THE CHANNEL CHECK, IT WILL LOAD THE WRONG CHANNEL
        found: Path | None = None
        for path in listing:
            if f"_w{channel:04d}" in path.name or f"_c{channel}" in path.name:
                found = path
        return found

    def loadMIPidx(
        self,
        dataDir: str | Path,
        channel: int,
        time: int = 0,
    ) -> NDArray[Any]:
        """
        Load MIP index of position.

        Parameters
        ----------
        dataDir : str or pathlib.Path
            main data directory
        channel : int
            0-based.
        time : int, optional
            time to load, 0-based, default 0 for static images.

        Returns
        -------
        numpy.ndarray
            loaded image
        """
        import tifffile

        dataDir = Path(dataDir)
        match = _POS_MARKER.search(self.filename)
        if match is None:
            raise FileNotFoundError(f"no position marker in {self.filename}")
        barefname = self.filename[: match.start() + 1]

        listing = sorted(dataDir.glob(barefname + "*MIPidx*"))
        if not listing:
            raise FileNotFoundError(f"no MIPidx file for {barefname} in {dataDir}")

        perTimeFile = "_t" in listing[0].name
        if perTimeFile:
            fname = sprintf(
                barefname + "MIPidx_p%.4d_w%.4d_t%.4d.tif", self.ID or 0, channel, time
            )
        else:
            fname = sprintf(barefname + "MIPidx_p%.4d_w%.4d.tif", self.ID or 0, channel)

        # when I make MIPs I replace m or f by p, I want all positions labeled
        # the same and thats how Andor should have done it
        montage = _MONTAGE_MARKER.search(fname)
        if montage is not None:
            fname = fname[: montage.start()] + "p" + fname[montage.start() + 1 :]

        path = dataDir / fname
        if not path.exists():
            raise FileNotFoundError(f"MIPidx file does not exist: {path}")

        if perTimeFile:
            return np.asarray(tifffile.imread(path))
        with tifffile.TiffFile(path) as tif:
            return np.asarray(tif.pages[time].asarray())

    # process data
    # ---------------------------------

    def extractData(
        self, dataDir: str | Path, opts: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Populate ``cellData`` and ``ncells`` for every time point.

        Parameters
        ----------
        dataDir : str or pathlib.Path
            data directory
        opts : mapping, optional
            fields (MATLAB names):

            - dataChannels: channels to quantify, 0-based; default every channel
            - tMax: number of time points, default nTime
            - cleanupOptions: options for ``nuclearCleanup``
            - dirtyOptions: use ``dirtyNuclearSegmentation`` with these options
            - nucShrinkage: pixels to shrink the nuclear mask by
            - cytoplasmicLevels: extract approximate cytoplasmic levels
            - cytoSize: width of the cytoplasmic annulus, default 10
            - cytoMargin: margin around the nucleus for the ring, default 0
            - fgChannel: channel whose complement is the background mask
            - bgMargin: erosion size of the inverse foreground, default 2
            - imopenBGsub: disk radius for opening-based background subtraction
            - segFG: segmentation class of the foreground; required unless
              nuclearSegmentation is given
            - MIPidxDir: directory of MIPidx files
            - segmentationDir: directory of segmentations, default dataDir
            - nuclearSegmentation: (y, x, t) mask stack given by hand
            - keepPixelIdxs: store each cell's pixel indices
            - saveCleanNucMask: write the clean and raw nuclear masks to dataDir

        Returns
        -------
        dict
            debugInfo of the last time point: bgmask, nucmaskraw, nucmask,
            fgmask, cytmask, and segall (the segmentation of each channel)
        """
        import imageanalysis.general.extractData as stages

        options = stages.extractDataOptions(position=self, dataDir=dataDir, opts=opts)
        self.dataChannels = np.array(options["dataChannels"], dtype=np.int64)
        allChannels = {self.nucChannel, *options["dataChannels"]}
        if "fgChannel" in options:
            allChannels.add(int(options["fgChannel"]))
        channelList = sorted(allChannels)

        seg, junkmask, nucChannelIdx = stages.loadSegmentations(
            position=self, opts=options, allChannels=channelList
        )
        if Path(self.filename).suffix == ".oib":
            # MATLAB loads .oib data at once with readStack2, whose source is missing
            raise NotImplementedError(
                ".oib files need readStack2, which is not in the MATLAB repository "
                "(docs/issues.md)"
            )

        tMax = options["tMax"]
        while len(self.cellData) < tMax:
            self.cellData.append(CellData())
        ncells = np.zeros(max(tMax, 0), dtype=np.int64)
        if self.ncells is not None:
            ncells = np.concatenate([self.ncells[:tMax], ncells[self.ncells.size :]])
        self.ncells = ncells

        fgmask = bgmask = None
        nucmaskraw: NDArray[Any] | None = None
        nucmask: NDArray[np.bool_] | None = None
        cytPixelLists: list[NDArray[np.int64]] | None = None
        for ti in range(tMax):
            # progress indicator
            print(".", end="", flush=True)
            if (ti + 1) % 60 == 0:
                print()
            cell = self.cellData[ti]

            fgmask, bgmask = stages.backgroundMasks(
                seg=seg, allChannels=channelList, opts=options, ti=ti
            )
            nucmaskraw, nucmask = stages.nuclearMask(
                position=self,
                dataDir=dataDir,
                seg=seg,
                nucChannelIdx=nucChannelIdx,
                opts=options,
                ti=ti,
            )
            L: NDArray[np.int64] | None = None
            if options["cytoplasmicLevels"]:
                L, cytPixelLists = stages.cytoplasmicMasks(
                    nucmask=nucmask,
                    nucmaskraw=nucmaskraw,
                    fgmask=fgmask,
                    junkmask=junkmask,
                    opts=options,
                    ti=ti,
                )
            else:
                cytPixelLists = None

            nucmask, stats = stages.nuclearStats(nucmask=nucmask, opts=options)
            nucPixelLists: list[NDArray[np.int64]] = stats["PixelIdxList"]
            nCells = len(nucPixelLists)
            if L is not None and cytPixelLists is not None:
                cytPixelLists, cell.cytMaskArea = stages.alignCytoplasm(
                    L=L, nucPixelLists=nucPixelLists, cytPixelLists=cytPixelLists
                )
            if options["keepPixelIdxs"]:
                cell.nucmask = nucPixelLists
                if cytPixelLists is not None:
                    cell.cytmask = cytPixelLists

            self.ncells[ti] = nCells
            cell.XY = np.array(stats["Centroid"], dtype=np.float64).reshape(-1, 2)
            # nuclear geometry
            cell.nucArea = np.array(stats["Area"], dtype=np.float64)
            cell.nucOrientation = np.array(stats["Orientation"], dtype=np.float64)
            cell.nucMajorAxis = np.array(stats["MajorAxisLength"], dtype=np.float64)
            cell.nucMinorAxis = np.array(stats["MinorAxisLength"], dtype=np.float64)
            cell.nucCircularity = np.array(stats["Circularity"], dtype=np.float64)

            # if there is no MIPidx, analyze the MIP
            MIPidx = (
                self.loadMIPidx(options["MIPidxDir"], self.nucChannel, ti)
                if not stages.isempty(options["MIPidxDir"])
                else None
            )
            if ti == 0 and MIPidx is None:
                warnings.warn("------------ NO MIPidx FOUND ------------", stacklevel=2)
            previous = self.cellData[ti - 1].background if ti > 0 else None
            levels = stages.readLevels(
                position=self,
                dataDir=dataDir,
                opts=options,
                ti=ti,
                nucmask=nucmask,
                nucPixelLists=nucPixelLists,
                cytPixelLists=cytPixelLists,
                bgmask=bgmask,
                MIPidx=MIPidx,
                previousBackground=previous,
            )
            bgmask = levels["bgmask"]
            cell.background = levels["background"]
            cell.nucLevel = levels["nucLevel"]
            cell.nucZ = levels["nucZ"]
            if cytPixelLists is not None:
                cell.cytLevel = levels["cytLevel"]
                cell.NCratio = levels["NCratio"]
        print()

        # make cytomask for debugInfo
        shape = nucmask.shape if nucmask is not None else (0, 0)
        cytmask = np.zeros(shape, dtype=np.bool_, order="F")
        if cytPixelLists:
            # column-major view: the pixel lists are column-major indices
            cytmask.ravel(order="F")[np.concatenate(cytPixelLists)] = True
        return {
            "bgmask": bgmask,
            "nucmaskraw": nucmaskraw,
            "nucmask": nucmask,
            "fgmask": fgmask,
            "cytmask": cytmask,
            "segall": seg,
        }

    def addCellLabels(self, labelMatrix: NDArray[Any]) -> None:
        """
        Assign each cell the label of the pixel under its centroid.

        Parameters
        ----------
        labelMatrix : numpy.ndarray
            ``(y, x, t)`` label image, one plane per time point.

        Notes
        -----
        Positions are rounded halves away from zero, as MATLAB's round.
        """
        for ti in range(labelMatrix.shape[2]):
            cell = self.cellData[ti]
            if self.ncells is None or self.ncells[ti] <= 0 or cell.XY is None:
                cell.labels = None
                continue
            L = labelMatrix[:, :, ti]
            rows = matlabRound(cell.XY[:, 1]).astype(np.int64)
            cols = matlabRound(cell.XY[:, 0]).astype(np.int64)
            cell.labels = np.asarray(L[rows, cols], dtype=np.int64)

    def cellDataOverview(self, time: int) -> None:
        """
        Print a summary of the measurements at one time point.

        Parameters
        ----------
        time : int
            0-based.
        """
        cell = self.cellData[time]
        ncells = 0 if self.ncells is None else int(self.ncells[time])

        print(f"number of cells: {ncells}")
        if cell.nucArea is not None:
            print(f"mean nuclear area: {round(float(np.mean(cell.nucArea)))} pixels")
        if cell.background is not None:
            print(f"background: {np.round(cell.background).astype(int)}")
        if cell.nucLevel is not None:
            print(
                f"mean nuclear level: {np.round(cell.nucLevel.mean(axis=0)).astype(int)}"
            )
        if cell.cytLevel is not None:
            print(
                "mean cytoplasmic level: "
                f"{np.round(np.nanmean(cell.cytLevel, axis=0)).astype(int)}"
            )
        if cell.NCratio is not None:
            ratio = np.nanmean(cell.NCratio, axis=0)
            print(f"N:C {np.round(ratio, 2)}")
            print(f"C:N {np.round(1.0 / ratio, 2)}")

    def makeAvgTimeTraces(self, SNRcutoff: Sequence[float] | None = None) -> None:
        """
        Make time traces of the mean levels in cellData.

        Populates the ``timeTraces`` entries ``nucLevelAvg``, ``nucLevelMed``,
        ``cytLevelAvg``, ``cytLevelMed``, ``ratioAvg`` and ``background``,
        nTime x len(dataChannels) arrays. ``...Med`` is the median of level times
        nuclear area over the mean area. The SNR cutoff divides by the background of
        the time point and channel (MATLAB divides by ``bg(ci)``, the ci-th element of
        the background array in column-major order).

        Parameters
        ----------
        SNRcutoff : sequence of float or None, optional
            per data channel: exclude a cell if N/bg or C/bg < SNRcutoff; only
            applied when there is cytLevel. Default 0.
        """
        nCh = 0 if self.dataChannels is None else self.dataChannels.size
        cutoff = (
            np.zeros(nCh, dtype=np.float64)
            if SNRcutoff is None
            else np.asarray(SNRcutoff, dtype=np.float64).ravel()
        )
        names = [
            "nucLevelAvg",
            "nucLevelMed",
            "cytLevelAvg",
            "cytLevelMed",
            "ratioAvg",
            "background",
        ]
        traces = {name: np.zeros((self.nTime, nCh), dtype=np.float64) for name in names}

        def put(name: str, ti: int, ci: int, value: float) -> None:
            # MATLAB grows the array when there are more time points than nTime
            values = traces[name]
            if ti >= values.shape[0]:
                values = np.vstack(
                    [
                        values,
                        np.zeros((ti + 1 - values.shape[0], nCh), dtype=np.float64),
                    ]
                )
                traces[name] = values
            values[ti, ci] = value

        def mean(values: NDArray[np.float64]) -> np.float64:
            # MATLAB's mean: NaN for no values
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.float64(matlabSum(values)) / values.size

        for ti, cell in enumerate(self.cellData):
            if cell.nucLevel is None or cell.background is None or cell.nucArea is None:
                raise ValueError(
                    f"cellData[{ti}] has no nucLevel, background or nucArea"
                )
            nucLevel = cell.nucLevel
            cytLevel = (
                cell.cytLevel
                if cell.cytLevel is not None and cell.cytLevel.size > 0
                else None
            )
            A = cell.nucArea

            for ci in range(nCh):
                put("background", ti, ci, float(cell.background[ci]))
                bg = traces["background"]

                # implement SNR cutoff necessary for varying expression
                # levels to exclude outliers from dim cells
                if cytLevel is not None:
                    # background of this time point and channel (MATLAB indexes
                    # bg(ci), element ci of the time x channel array)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        tooDim = (cytLevel[:, ci] / bg[ti, ci] < cutoff[ci]) | (
                            nucLevel[:, ci] / bg[ti, ci] < cutoff[ci]
                        )
                    idx = (
                        ~tooDim
                        & ~np.isnan(nucLevel[:, ci])
                        & ~np.isnan(cytLevel[:, ci])
                    )
                else:
                    idx = ~np.isnan(nucLevel[:, ci])

                if idx.size > 0 and np.sum(idx) / idx.size < 0.2:
                    warnings.warn(
                        f"{100 * (1 - np.sum(idx) / idx.size):.3g}% of cells excluded "
                        f"based on SNR in channel {ci} at time {ti}!",
                        UserWarning,
                        stacklevel=2,
                    )

                if idx.size > 0:
                    # weight by cell area - may or may not be sensible in context;
                    # MATLAB weights by W = ones, so the mean is unweighted
                    meanArea = mean(A[idx])
                    put("nucLevelAvg", ti, ci, mean(nucLevel[idx, ci]))
                    put(
                        "nucLevelMed",
                        ti,
                        ci,
                        median(nucLevel[idx, ci] * A[idx]) / meanArea,
                    )

                    if cytLevel is not None:
                        put("cytLevelAvg", ti, ci, mean(cytLevel[idx, ci]))
                        put(
                            "cytLevelMed",
                            ti,
                            ci,
                            median(cytLevel[idx, ci] * A[idx]) / meanArea,
                        )
                        bgti = bg[ti, ci]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ratio = (nucLevel[idx, ci] - bgti) / (
                                cytLevel[idx, ci] - bgti
                            )
                        put("ratioAvg", ti, ci, mean(ratio))

        self.timeTraces.update(traces)

    def makeTimeTraces(self, minlength: int = 10) -> None:
        """
        Make single-cell time traces from the tracks in ``tree``.

        Each leaf of the tree is a track: the node contents (cell index per time
        point) on the path from the root to the leaf, later nodes overriding
        earlier ones. Populates the ``timeTraces`` entries ``trackT`` (time
        points of each track), ``pointIdx`` (cell index at those times) and,
        for each field in _TRACK_FIELDS, a list with one
        len(trackT) x width array per track of the cellData values, width
        taken from the first time point with cells.

        Parameters
        ----------
        minlength : int, optional
            minimal length of tracks kept (in frames)
        """
        if self.tree is None:
            raise ValueError("You must create tracks first")
        if not isinstance(self.tree, _tree):
            raise TypeError(f"tree is a {type(self.tree).__name__}, not a tree")
        tracksTree = self.tree
        ntime = self.nTime
        # find first frame with at least one cell
        withCells = np.flatnonzero(
            np.asarray([] if self.ncells is None else self.ncells) > 0
        )
        frame = int(withCells[0]) if withCells.size > 0 else None

        # find all the nodes of the tree with no children
        leaves = tracksTree.findleaves()
        tracks: list[NDArray[np.float64]] = []
        for leaf in leaves:
            # node IDs from the leaf up to, without, the root
            nodeIDs: list[int] = []
            idx = int(leaf)
            while idx != 0:
                nodeIDs.append(idx)
                idx = tracksTree.getparent(idx)
            # put the nodes in order from root to leaf
            track = np.full(ntime, np.nan)
            for ni in sorted(nodeIDs):
                content = np.asarray(tracksTree.get(ni), dtype=np.float64).ravel(
                    order="F"
                )
                nnans = np.flatnonzero(~np.isnan(content))
                if nnans.size > 0 and nnans[-1] >= track.size:
                    # MATLAB grows the track and fills the gap with 0, an index
                    # that errors later; -1 here, which _cellFieldRow rejects
                    track = np.concatenate(
                        [track, np.full(nnans[-1] + 1 - track.size, -1.0)]
                    )
                track[nnans] = content[nnans]
            tracks.append(track)

        # keep the tracks that are long enough
        goodtracks = [t for t in tracks if np.sum(~np.isnan(t)) >= minlength]
        trackT: list[NDArray[np.int64]] = []
        pointIdx: list[NDArray[np.int64]] = []
        traces: dict[str, list[NDArray[np.float64]]] = {
            name: [] for name in _TRACK_FIELDS
        }
        for track in goodtracks:
            # relevant time points and the cell index at each
            times = np.flatnonzero(~np.isnan(track)).astype(np.int64)
            cidx = track[times].astype(np.int64)
            trackT.append(times)
            pointIdx.append(cidx)
            if frame is None:
                raise ValueError("no time point has cells")
            for name in _TRACK_FIELDS:
                width = _cellFieldWidth(self.cellData[frame], name)
                values = np.full((times.size, width), np.nan)
                # value of the field at the cell of each time point
                for ti, (time, ci) in enumerate(zip(times, cidx, strict=True)):
                    values[ti, :] = _cellFieldRow(self.cellData[time], name, ci)
                traces[name].append(values)

        self.timeTraces.update(traces)
        self.timeTraces["trackT"] = trackT
        self.timeTraces["pointIdx"] = pointIdx


def _cellFieldFromMatlab(name: str, value: Any) -> Any:
    """
    Convert one MATLAB cellData field to the CellData field type.

    Parameters
    ----------
    name : str
        CellData field name
    value : Any
        non-empty value as returned by mat-io
    """
    match name:
        case "XY":
            # MATLAB centroids are 1-based (x, y)
            return np.asarray(value, dtype=np.float64) - 1
        case "nucZ":
            # MATLAB z planes are 1-based
            return vector(value, np.int64) - 1
        case "labels":
            return vector(value, np.int64)
        case "background":
            return vector(value, np.float64)
        case "nucmask" | "cytmask":
            # MATLAB pixel indices are 1-based, column-major as here
            return [
                np.empty(0, dtype=np.int64)
                if isEmpty(idx)
                else vector(idx, np.int64) - 1
                for idx in np.ravel(value, order="F")
            ]
        case _ if name in _CELL_COLUMNS:
            return vector(value, np.float64)
        case _:
            # nucLevel, cytLevel, NCratio: nCells x nChannels
            return np.atleast_2d(np.asarray(value, dtype=np.float64))


def _cellFieldToMatlab(name: str, value: Any) -> Any:
    """
    Convert one CellData field to what MATLAB stores; reverses _cellFieldFromMatlab.

    Parameters
    ----------
    name : str
        CellData field name
    value : Any
        field value, not None
    """
    match name:
        case "XY":
            return np.asarray(value, dtype=np.float64) + 1
        case "nucZ":
            return column(np.asarray(value) + 1)
        case "background":
            return row(value)
        case "nucmask" | "cytmask":
            cell = np.empty((1, len(value)), dtype=object)
            for k, idx in enumerate(value):
                cell[0, k] = column(np.asarray(idx) + 1)
            return cell
        case _ if name == "labels" or name in _CELL_COLUMNS:
            return column(value)
        case _:
            return np.asarray(value, dtype=np.float64)


def _cellDataFromMatlab(value: Any) -> list[CellData]:
    """
    Convert the MATLAB cellData struct array to a list of CellData, one per time.

    Parameters
    ----------
    value : Any
        cellData as returned by mat-io
    """
    # struct() from the constructor: nothing extracted yet
    if not hasFields(value):
        return []
    known = {f.name for f in fields(CellData)} - {"extra"}
    cellData: list[CellData] = []
    for element in np.ravel(value, order="F"):
        cell = CellData()
        for name in element.dtype.names:
            item = element[name]
            if name not in known:
                cell.extra[name] = item
            elif not isUnset(item):
                setattr(cell, name, _cellFieldFromMatlab(name=name, value=item))
        cellData.append(cell)
    return cellData


def _cellDataToMatlab(cellData: Sequence[CellData]) -> NDArray[Any]:
    """
    Convert CellData per time point to a MATLAB struct array.

    Parameters
    ----------
    cellData : sequence of CellData
    """
    if not cellData:
        return emptyStruct()
    elements: list[dict[str, Any]] = []
    for cell in cellData:
        element = {
            f.name: _cellFieldToMatlab(name=f.name, value=getattr(cell, f.name))
            for f in fields(cell)
            if f.name != "extra" and getattr(cell, f.name) is not None
        }
        elements.append({**element, **cell.extra})
    return structArray(elements)


def _digraphFromMatlab(value: Any) -> Any:
    """
    Convert a MATLAB ``digraph`` to a 0-based digraph.

    mat-io loads a digraph with its adjacency in compressed sparse column form
    (``Underlying.Jc`` pointers per source node, ``Underlying.Ir`` 0-based
    targets) and its node and edge tables as data frames. The node columns
    ``frame`` and ``cellidx`` shift to 0-based. Other values stay as
    mat-io loads them.

    Parameters
    ----------
    value : Any
        Position.G as returned by mat-io
    """
    from matio.utils.matclass import MatlabOpaque

    if isUnset(value):
        return None
    if not (isinstance(value, MatlabOpaque) and value.classname == "digraph"):
        return value
    underlying = value.properties["Underlying"].properties
    Jc = np.asarray(underlying["Jc"], dtype=np.int64).ravel()
    target = np.asarray(underlying["Ir"], dtype=np.int64).ravel()
    numnodes = Jc.size - 1
    source = np.repeat(np.arange(numnodes, dtype=np.int64), np.diff(Jc))
    Nodes: dict[str, NDArray[Any]] = {}
    for name, values in value.properties["NodeProperties"].items():
        values = np.asarray(values)
        Nodes[str(name)] = (
            values.astype(np.int64) - 1 if name in INDEX_NODE_COLUMNS else values
        )
    Edges = {
        str(name): np.asarray(values)
        for name, values in value.properties["EdgeProperties"].items()
    }
    return digraph(
        numnodes=numnodes,
        EndNodes=np.column_stack([source, target]),
        Nodes=Nodes,
        Edges=Edges,
    )


def _digraphToMatlab(value: Any) -> Any:
    """
    Convert a digraph to a MATLAB ``digraph``; reverses _digraphFromMatlab.

    Parameters
    ----------
    value : Any
    """
    import pandas as pd
    from matio.utils.matclass import MatlabOpaque, MatlabOpaqueProperty, PropertyType

    if value is None:
        return emptyDouble()
    if not isinstance(value, digraph):
        return value
    source, target = value.EndNodes[:, 0], value.EndNodes[:, 1]
    order = np.lexsort((target, source))
    Jc = np.concatenate(
        [[0], np.cumsum(np.bincount(source, minlength=value.numnodes))]
    ).astype(np.uint64)
    Nodes = {
        name: (values + 1).astype(np.float64) if name in INDEX_NODE_COLUMNS else values
        for name, values in value.Nodes.items()
    }
    # version 2 is what MATLAB R2026a writes for digraph
    compatibility = np.empty(
        (1, 1), dtype=[("versionSavedFrom", "O"), ("minCompatibleVersion", "O")]
    )
    compatibility[0, 0] = (np.array([[2.0]]), np.array([[2.0]]))
    underlying = MatlabOpaque(
        properties={
            "Ir": target[order].astype(np.uint64).reshape(-1, 1),
            "Jc": Jc.reshape(-1, 1),
            "IsMultigraph": MatlabOpaqueProperty(
                np.int32(0), ptype=PropertyType.INTEGER_VALUE
            ),
        },
        classname="matlab.internal.graph.MLDigraph",
    )
    return MatlabOpaque(
        properties={
            "CompatibilityHelper": compatibility,
            "Underlying": underlying,
            "EdgeProperties": pd.DataFrame(
                {name: values[order] for name, values in value.Edges.items()},
                index=pd.RangeIndex(value.numedges()),
            ),
            "NodeProperties": pd.DataFrame(Nodes, index=pd.RangeIndex(value.numnodes)),
        },
        classname="digraph",
    )


def _timeTracesFromMatlab(value: Any) -> dict[str, Any]:
    """
    Convert the MATLAB timeTraces struct to a dict of its fields.

    Cell arrays (e.g. ``radAvgNuc{channel}``) become lists with None for ``[]``;
    other values stay as mat-io loads them. The makeTimeTraces entries
    ``trackT`` and ``pointIdx`` become 0-based 1-D arrays and ``XY`` 0-based.

    Parameters
    ----------
    value : Any
        timeTraces as returned by mat-io
    """
    if not hasFields(value):
        return {}
    if np.size(value) != 1:
        raise ValueError(
            f"timeTraces is a {np.shape(value)} struct array, expected 1x1"
        )
    element = np.ravel(value)[0]
    traces: dict[str, Any] = {}
    for name in element.dtype.names:
        item = element[name]
        if isinstance(item, np.ndarray) and item.dtype == object:
            item = [None if isUnset(x) else x for x in np.ravel(item, order="F")]
            if name in _TRACE_INDICES:
                item = [None if x is None else vector(x, np.int64) - 1 for x in item]
            elif name in _TRACE_COORDINATES:
                item = [None if x is None else x - 1 for x in item]
        traces[name] = item
    return traces


def _timeTracesToMatlab(timeTraces: Mapping[str, Any]) -> NDArray[Any]:
    """
    Convert timeTraces to a 1x1 MATLAB struct; reverses _timeTracesFromMatlab.

    Parameters
    ----------
    timeTraces : mapping
    """
    if not timeTraces:
        return emptyStruct()
    fieldValues: dict[str, Any] = {}
    for name, value in timeTraces.items():
        if isinstance(value, list):
            # makeTimeTraces cells are ntraces x 1, the others 1 x n
            tracks = name in _TRACK_FIELDS or name in _TRACE_INDICES
            cell = np.empty(
                (len(value), 1) if tracks else (1, len(value)), dtype=object
            )
            for k, item in enumerate(value):
                if item is None:
                    item = emptyDouble()
                elif name in _TRACE_INDICES:
                    item = column(item + 1)
                elif name in _TRACE_COORDINATES:
                    item = item + 1
                cell.flat[k] = item
            value = cell
        fieldValues[name] = value
    return structArray([fieldValues])


# fields (besides trackT and pointIdx) makeTimeTraces saves for single cells
_TRACK_FIELDS = (
    "XY",
    "NCratio",
    "cytLevel",
    "nucLevel",
    "divs",
    "nucArea",
    "nucMajorAxis",
    "nucMinorAxis",
)
# timeTraces entries holding 0-based indices or coordinates, 1-based in MATLAB
_TRACE_INDICES = ("trackT", "pointIdx")
_TRACE_COORDINATES = ("XY",)


def _cellField(cell: CellData, name: str) -> Any:
    """Return a cellData field by name, from the dataclass or ``extra`` (``divs``)."""
    if name in cell.extra:
        return cell.extra[name]
    if name in {f.name for f in fields(CellData)} and name != "extra":
        return getattr(cell, name)
    # MATLAB: Unrecognized field name
    raise AttributeError(f"cellData has no field {name}")


def _cellFieldWidth(cell: CellData, name: str) -> int:
    """MATLAB's ``size(cellData.(name), 2)``; 1-D arrays are MATLAB columns."""
    value = _cellField(cell, name)
    if value is None:
        return 0
    value = np.asarray(value)
    return 1 if value.ndim == 1 else int(value.shape[1])


def _cellFieldRow(cell: CellData, name: str, ci: int) -> NDArray[Any]:
    """MATLAB's ``cellData.(name)(ci,:)``."""
    value = _cellField(cell, name)
    rows = 0 if value is None else np.asarray(value).shape[0]
    if ci < 0 or ci >= rows:
        raise IndexError(f"cell index {ci} out of range for {name} with {rows} rows")
    return np.asarray(value)[ci]


def _treeFromMatlab(value: Any) -> Any:
    """
    Convert a MATLAB ``tree`` object to a tree with 0-based indices.

    Node contents are track cell indices per time point: numeric ones are
    shifted to 0-based (NaN stays NaN), ``[]`` becomes None. Other values stay
    as mat-io loads them.

    Parameters
    ----------
    value : Any
        Position.tree as returned by mat-io
    """
    from matio.utils.matclass import MatlabOpaque

    if isUnset(value):
        return None
    if not (isinstance(value, MatlabOpaque) and value.classname == "tree"):
        return value
    nodes: list[Any] = []
    for content in np.ravel(value.properties["Node"], order="F"):
        if isUnset(content) or (isinstance(content, np.ndarray) and content.size == 0):
            nodes.append(None)
        elif isinstance(content, np.ndarray) and content.dtype.kind in "iuf":
            nodes.append(vector(content, np.float64) - 1)
        else:
            nodes.append(content)
    parent = vector(value.properties["Parent"], np.int64) - 1
    return _tree(Node=nodes, Parent=parent)


def _treeToMatlab(value: Any) -> Any:
    """
    Convert a tree to a MATLAB ``tree`` object; reverses _treeFromMatlab.

    Node is an n x 1 cell and Parent an n x 1 column, as ``addnode`` builds
    them; numeric contents become 1-based columns.

    Parameters
    ----------
    value : Any
    """
    from matio.utils.matclass import MatlabOpaque

    if value is None:
        return emptyDouble()
    if not isinstance(value, _tree):
        return value
    nodes = np.empty((len(value.Node), 1), dtype=object)
    for k, content in enumerate(value.Node):
        if content is None:
            nodes[k, 0] = emptyDouble()
        elif isinstance(content, np.ndarray) and content.dtype.kind in "iuf":
            nodes[k, 0] = column(content + 1)
        else:
            nodes[k, 0] = content
    return MatlabOpaque(
        properties={"Node": nodes, "Parent": column(value.Parent + 1)},
        classname="tree",
    )
