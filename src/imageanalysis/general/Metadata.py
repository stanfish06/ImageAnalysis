from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from ..fixed.getPlateFileNames import getPlateFileNames
from .matfile import emptyDouble, fromCell, isEmpty, toCell, toStr
from .shared import sprintf

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_EXTENSIONS = ("*.ims", "*.lif", "*.nd2", "*tif", "*.vsi")

_POS_MARKER = re.compile(r"_[Ffwptm][0-9]+")

# variable name lab scripts use: save(fullfile(dataDir,'meta.mat'),'meta')
_MAT_VARIABLE = "meta"

# MATLAB stores every number as double; these fields are int/float/bool here
_INT_FIELDS = frozenset(
    {"xSize", "ySize", "nZslices", "nChannels", "nTime", "nucChannel", "nPositions"}
)
_FLOAT_FIELDS = frozenset({"xres", "yres", "zres", "timeInterval", "montageOverlap"})
_BOOL_FIELDS = frozenset({"loop4well", "chromAbFlag"})


@dataclass
class Metadata:
    """
    A class to create a uniform metadata interface.

    Attributes
    ----------
    filenameFormat : str or None
    fileNames : list of str, list of list of str, list of list of list of str, or None
        filenames per condition; with plateLayoutNames, a ``[row][column]`` grid of
        filename lists; ``batchMIP`` sets a flat list with one name per position
    xres, yres, zres : float or None
        x-, y- and z-resolution
    xSize, ySize : int or None
    nZslices : int or None
    nChannels : int or None
        number of channels
    channelNames : list of str or None
        list of channel names, when read by bioformats: detector name or dye
    excitationWavelength : list of int or None
    channelLabel : list of str or None
        names given to channels by hand, e.g. labeled protein
    nTime : int or None
        number of time points
    timeInterval : float or None
    nucChannel : int or None
        nuclear label channel (e.g. DAPI or H2B), 0-based
    nPositions : int or None
    montageOverlap : float or None
        percent overlap of montage
    montageGridSize : tuple of int or None
        grid size n by m locations
    XYZ : numpy.ndarray or None
        position coordinates
    loop4well : bool or None
        boolean if loop 4-well
    raw : str or None
        store unprocessed metadata if necessary
    posPerCondition : numpy.ndarray or None
        positions per well, to keep track of multi-well experiments
    conditions : list of str, list of list of str, or None
        list of condition labels, following plate layout; with plateLayoutNames, a
        list of plate rows
    chromAbFlag : bool or None
        set to true if acquisition was using the dragonfly 40x water objective
    """

    filenameFormat: str | None = None
    fileNames: list[str] | list[list[str]] | list[list[list[str]]] | None = None
    xres: float | None = None
    yres: float | None = None
    zres: float | None = None
    xSize: int | None = None
    ySize: int | None = None
    nZslices: int | None = None
    nChannels: int | None = None
    channelNames: list[str] = field(default_factory=list)
    excitationWavelength: list[int | None] = field(default_factory=list)
    channelLabel: list[str] | None = None
    nTime: int | None = None
    timeInterval: float | None = None
    nucChannel: int | None = None
    nPositions: int | None = None
    montageOverlap: float | None = None
    montageGridSize: tuple[int, int] | None = None
    XYZ: NDArray[np.float64] | None = None
    loop4well: bool | None = None
    raw: str | None = None
    posPerCondition: NDArray[np.int64] | None = None
    conditions: list[str] | list[list[str]] | None = None
    chromAbFlag: bool | None = None

    @property
    def conditionStartPos(self) -> NDArray[np.int64]:
        """Positions at which conditions start, 0-based."""
        posPerCondition = np.atleast_1d(np.asarray(self.posPerCondition))
        if posPerCondition.size == 1:
            # a scalar (plateLayoutNames) holds for every well; MATLAB starts only
            # the first well
            posPerCondition = np.repeat(posPerCondition, max(self.nWells, 1))
        return np.concatenate(([0], np.cumsum(posPerCondition)))[:-1].astype(np.int64)

    @property
    def nWells(self) -> int:
        """Number of wells/conditions."""
        if self.conditions is None:
            return 0
        # numel(conditions): count every cell of a plate layout grid
        return sum(1 if isinstance(row, str) else len(row) for row in self.conditions)

    @property
    def conditionsLinear(self) -> list[str]:
        """Conditions in MATLAB's linear order, a plate grid read column-major."""
        return cast("list[str]", _columnMajor(self.conditions or [], isCell=_isStr))

    @property
    def fileNamesLinear(self) -> list[list[str]]:
        """Per-well filename lists in MATLAB's linear order (``fileNames{i}``)."""
        return cast(
            "list[list[str]]",
            _columnMajor(
                self.fileNames or [],
                isCell=lambda c: (
                    _isStr(c) or (isinstance(c, list) and all(_isStr(n) for n in c))
                ),
            ),
        )

    @classmethod
    def from_dataDir(cls, dataDir: str | Path, manualMeta: Any = None) -> Metadata:
        """
        Build metadata from a data directory or file.

        Parameters
        ----------
        dataDir : str or pathlib.Path
            directory containing the raw data
        manualMeta : dict or None, optional
            fields matching class properties: nWells, loop4well, conditions,
            nucChannel, channelLabel; and one parameter: plateLayoutNames, if
            files are named A1.. etc rather than a fixed format
        """
        this = cls()
        dataDir = Path(dataDir)

        # find first image file in directory
        filelist: list[Path] = []
        if dataDir.is_file():
            filename = dataDir
        else:
            for extension in _EXTENSIONS:
                filelist = sorted(dataDir.glob(extension))
                if filelist:
                    break
            if not filelist:
                raise FileNotFoundError("no image files found in data directory")
            filename = filelist[0]

        # read metadata from image file (and possibly corresponding txt file)
        this.read(filename)

        # set format of raw data image files
        this.filenameFormat = _asFilenameFormat(filename.name)

        # if there is manual metadata:
        if manualMeta is not None:
            # copy over manual metadata
            for key, value in manualMeta.items():
                if hasattr(this, key):
                    setattr(this, key, value)
            if "loop4well" not in manualMeta:
                this.loop4well = False

            # if there are individual filenames rather than a format, we use a
            # list this.fileNames and clear the filenameFormat
            if manualMeta.get("plateLayoutNames", False):
                if not filelist:
                    raise ValueError("plateLayoutNames needs a data directory")
                fileNames, _ = getPlateFileNames(
                    listing=filelist, conditions=this.conditions or []
                )
                this.fileNames = fileNames
                this.nPositions = sum(len(names) for row in fileNames for names in row)
                if this.posPerCondition is None:
                    this.posPerCondition = np.array(
                        [this.nPositions // max(this.nWells, 1)]
                    )
                this.filenameFormat = None  # to prevent confusion
            else:
                # could generate a cell array of filenames from filenameFormat
                # here, seems unnecessary right now
                if this.nPositions is None and this.posPerCondition is None:
                    # no position count in the file metadata (.ims): MATLAB's
                    # repmat([] / nWells, 1, nWells) leaves posPerCondition empty, its
                    # check against [] is false, and every condition gets no names
                    this.posPerCondition = np.zeros(0, dtype=np.int64)
                    this.fileNames = [[] for _ in range(this.nWells)]
                    return this
                if this.posPerCondition is None:
                    this.posPerCondition = np.full(
                        this.nWells, (this.nPositions or 0) // max(this.nWells, 1)
                    )
                posPerCondition = np.atleast_1d(
                    np.asarray(this.posPerCondition, dtype=np.int64)
                )
                if this.nPositions != int(posPerCondition.sum()):
                    warnings.warn(
                        "positions ~= posPerConditon*nWells", UserWarning, stacklevel=2
                    )
                if posPerCondition.size == 1:
                    # scalar posPerCondition: MATLAB loops every well with it
                    posPerCondition = np.repeat(posPerCondition, max(this.nWells, 1))
                this.fileNames = _makeFileNames(this.filenameFormat, posPerCondition)

        return this

    def read(self, filename: str | Path) -> None:
        """
        Read metadata from file using bioformats.

        Parameters
        ----------
        filename : str or pathlib.Path
        """
        from bioio import BioImage

        filename = Path(filename)
        image = BioImage(filename)
        pixels = image.ome_metadata.images[0].pixels

        self.xSize = pixels.size_x
        self.ySize = pixels.size_y

        nZslices: int = image.dims.Z
        self.nZslices = nZslices
        self.nTime = image.dims.T

        self.xres = image.physical_pixel_sizes.X
        self.yres = image.physical_pixel_sizes.Y
        if nZslices > 1:
            self.zres = image.physical_pixel_sizes.Z
            if self.zres is None:
                warnings.warn(
                    "Unable to extract z resolution from the image file, "
                    "set meta.zres to the z step spacing in microns",
                    UserWarning,
                    stacklevel=2,
                )

        self.timeInterval = pixels.time_increment

        self.nChannels = image.dims.C
        self.channelNames = [channel.name or "" for channel in pixels.channels]

        # bioformats reports the wavelength in nm
        self.excitationWavelength = [
            None
            if channel.excitation_wavelength is None
            else round(channel.excitation_wavelength)
            for channel in pixels.channels
        ]

        # temporary fix, don't think we actually use meta.raw for much
        try:
            self.raw = image.ome_metadata.to_xml()
        except Exception:
            self.raw = None

        # ---- SPECIAL FOR LASX -------------
        nSeries = len(image.scenes)
        if nSeries > 1 and filename.suffix == ".lif":
            self.nPositions = nSeries
            warnings.warn(
                "multiple series in file, assuming nPositions = nSeries",
                UserWarning,
                stacklevel=2,
            )

        # ---- SPECIAL FOR FUSION ---------------
        fusionMetaFilename = filename.parent / (filename.stem + "_metadata.txt")
        if fusionMetaFilename.exists():
            print("reading Fusion metadata file")
            XYZ = _readFusionPositions(fusionMetaFilename)
            self.XYZ = XYZ * 10**3  # mm->um
            self.nPositions = XYZ.shape[0]

        self.chromAbFlag = (
            filename.suffix == ".ims" and abs((self.xres or 0) - 0.3015) < 0.01
        )

    def save(self, filename: str | Path) -> None:
        """
        Save this object to a .mat or .json file, picked by the suffix.

        Lab scripts store metadata with ``save(fullfile(dataDir,'meta.mat'),'meta')``.
        A .mat file written here loads in MATLAB as a ``Metadata`` object under the
        variable ``meta``; .json is the Python-native format and keeps 0-based
        ``nucChannel``.

        Parameters
        ----------
        filename : str or pathlib.Path
            e.g. ``dataDir / "meta.mat"`` or ``dataDir / "meta.json"``
        """
        filename = Path(filename)
        match filename.suffix:
            case ".mat":
                from matio import save_to_mat
                from matio.utils.matclass import MatlabOpaque

                properties = {
                    f.name: _toMatlab(name=f.name, value=getattr(self, f.name))
                    for f in fields(self)
                }
                save_to_mat(
                    file_path=filename,
                    mdict={
                        _MAT_VARIABLE: MatlabOpaque(
                            properties=properties, classname="Metadata"
                        )
                    },
                    version="v7",
                )
            case ".json":
                data = {f.name: _toJson(getattr(self, f.name)) for f in fields(self)}
                filename.write_text(json.dumps(data, indent=2))
            case _:
                raise ValueError(f"unsupported metadata file type: {filename.suffix}")

    @classmethod
    def load(cls, filename: str | Path) -> Metadata:
        """
        Load metadata saved by MATLAB (.mat) or by ``save`` (.mat or .json).

        Parameters
        ----------
        filename : str or pathlib.Path
            .mat file holding a ``Metadata`` object in the variable ``meta``, or a
            .json file written by ``save``
        """
        filename = Path(filename)
        match filename.suffix:
            case ".mat":
                from matio import load_from_mat

                # mat-io annotates the return as a list; it is a dict of variables
                variables = cast(
                    "dict[str, Any]",
                    load_from_mat(file_path=filename, variable_names=[_MAT_VARIABLE]),
                )
                properties: dict[str, Any] = variables[_MAT_VARIABLE].properties
                return cls(
                    **{
                        f.name: _fromMatlab(name=f.name, value=properties[f.name])
                        for f in fields(cls)
                        if f.name in properties
                    }
                )
            case ".json":
                data = json.loads(filename.read_text())
                return cls(
                    **{
                        f.name: _fromJson(name=f.name, value=data[f.name])
                        for f in fields(cls)
                        if f.name in data
                    }
                )
            case _:
                raise ValueError(f"unsupported metadata file type: {filename.suffix}")

    def displayPositions(self) -> None:
        """
        Display positions.

        Positions are center of field of view?
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        XYZ = np.asarray(self.XYZ)
        w = 1024 * (self.xres or 1)
        h = 1024 * (self.yres or 1)

        ax = plt.gca()
        for i in range(XYZ.shape[0]):
            ax.text(XYZ[i, 0], XYZ[i, 1], str(i))
            ax.add_patch(
                Rectangle((XYZ[i, 0] - w / 2, XYZ[i, 1] - h / 2), w, h, fill=False)
            )
        ax.axis(
            (
                XYZ[:, 0].min() - w,
                XYZ[:, 0].max() + w,
                XYZ[:, 1].min() - h,
                XYZ[:, 1].max() + h,
            )
        )
        ax.set_aspect("equal")
        ax.axis("off")


def _asFilenameFormat(filename: str) -> str:
    """
    Turn ``_F00`` style position markers into ``_F%.2d`` format specifiers.

    Parameters
    ----------
    filename : str
    """
    matches = _POS_MARKER.findall(filename)
    if not matches:
        return filename
    parts = _POS_MARKER.split(filename)
    out = parts[0]
    for mi, marker in enumerate(matches):
        ndigits = len(marker) - 2
        out += f"{marker[:2]}%.{ndigits}d" + parts[mi + 1]
    return out


def _isStr(value: object) -> bool:
    return isinstance(value, str)


def _columnMajor(cells: Sequence[Any], isCell: Callable[[object], bool]) -> list[Any]:
    """
    MATLAB's linear (column-major) order of a cell list or of a rows x columns grid.

    Parameters
    ----------
    cells : sequence
        cells, or grid rows of cells
    isCell : callable
        true for a cell, false for a grid row
    """
    if all(isCell(c) for c in cells):
        return list(cells)
    nCols = max(len(row) for row in cells)
    return [row[ci] for ci in range(nCols) for row in cells if ci < len(row)]


def _makeFileNames(
    filenameFormat: str | None, posPerCondition: Sequence[int] | NDArray[np.int64]
) -> list[list[str]]:
    """
    Build the per-condition filename lists from the filename format.

    Parameters
    ----------
    filenameFormat : str or None
    posPerCondition : sequence of int
    """
    posPerCondition = np.atleast_1d(np.asarray(posPerCondition))
    fileNames: list[list[str]] = []
    for wi in range(posPerCondition.size):
        start = int(posPerCondition[:wi].sum())
        fileNames.append(
            [
                # count from zero
                sprintf(filenameFormat or "", start + cpi)
                for cpi in range(int(posPerCondition[wi]))
            ]
        )
    return fileNames


def _readFusionPositions(fusionMetaFilename: Path) -> NDArray[np.float64]:
    """
    Read the XYZ stage coordinates out of a Fusion ``_metadata.txt`` file.

    Parameters
    ----------
    fusionMetaFilename : pathlib.Path
    """
    XYZ: list[list[float]] = []
    lines = fusionMetaFilename.read_text().splitlines()
    for i, line in enumerate(lines):
        if "[FieldDefinition]" in line:
            x = lines[i + 1].split("X=")[1]
            y = lines[i + 2].split("Y=")[1]
            z = lines[i + 3].split("ReferenceZ=")[1]
            XYZ.append([float(x), float(y), float(z)])
    return np.asarray(XYZ, dtype=np.float64)


def _toMatlab(name: str, value: Any) -> Any:
    """
    Convert a field value to what MATLAB stores for that property.

    Parameters
    ----------
    name : str
        field name
    value : Any
        field value
    """
    if value is None:
        return emptyDouble()
    match name:
        case "conditions":
            return toCell(value=value, isGrid=_isGrid(value=value, leafType=str))
        case "fileNames" if all(isinstance(names, str) for names in value):
            return toCell(value=value, isGrid=False)
        case "fileNames":
            return toCell(
                value=value,
                isGrid=_isGrid(value=value, leafType=list),
                convert=lambda names: (
                    toCell(value=names, isGrid=False) if names else emptyDouble()
                ),
            )
        case "channelNames" | "channelLabel" | "excitationWavelength":
            return toCell(value=value, isGrid=False)
        case _ if name in _BOOL_FIELDS:
            return np.bool_(value)
        case _ if isinstance(value, str):
            return value
        case _:
            # numbers, XYZ, posPerCondition and montageGridSize are doubles
            return np.atleast_2d(np.asarray(value, dtype=np.float64))


def _isGrid(value: list[Any], leafType: type) -> bool:
    """
    Tell a plate layout grid (list of rows) from a flat list of ``leafType``.

    Parameters
    ----------
    value : list
    leafType : type
        type of one cell entry: str for conditions, list for fileNames
    """
    return any(isinstance(row, list) for row in value) and not all(
        isinstance(row, leafType) and _isLeaf(row) for row in value
    )


def _isLeaf(item: Any) -> bool:
    """
    Check that ``item`` is a cell entry, not a row of entries.

    Parameters
    ----------
    item : Any
    """
    # a fileNames entry is a list of str; a grid row is a list of lists
    return not (isinstance(item, list) and any(isinstance(x, list) for x in item))


def _fromMatlab(name: str, value: Any) -> Any:
    """
    Convert a MATLAB property value loaded by mat-io back to the field type.

    Parameters
    ----------
    name : str
        field name
    value : Any
        property value as returned by ``matio.load_from_mat``
    """
    if isEmpty(value):
        return [] if np.asarray(value).dtype == object else None
    array = np.asarray(value)
    match name:
        case _ if name in _INT_FIELDS:
            return int(array.item())
        case _ if name in _FLOAT_FIELDS:
            return float(array.item())
        case _ if name in _BOOL_FIELDS:
            return bool(array.item())
        case "filenameFormat" | "raw":
            return toStr(array)
        case "XYZ":
            return array.astype(np.float64)
        case "posPerCondition":
            return array.ravel(order="F").astype(np.int64)
        case "montageGridSize":
            return tuple(int(x) for x in array.ravel(order="F"))
        case "conditions":
            return fromCell(cell=array, convert=toStr)
        # a cell of names, one per position (batchMIP)
        case "fileNames" if all(
            np.asarray(names).dtype != object for names in array.flat
        ):
            return fromCell(cell=array, convert=toStr)
        case "fileNames":
            return fromCell(
                cell=array,
                convert=lambda names: fromCell(cell=np.asarray(names), convert=toStr),
            )
        case "channelNames" | "channelLabel":
            return fromCell(cell=array, convert=toStr)
        case "excitationWavelength":
            return fromCell(
                cell=array,
                convert=lambda x: (
                    None if isEmpty(x) else round(float(np.asarray(x).item()))
                ),
            )
        case _:
            return array


def _toJson(value: Any) -> Any:
    """
    Make a field value JSON serializable.

    Parameters
    ----------
    value : Any
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _fromJson(name: str, value: Any) -> Any:
    """
    Restore numpy arrays and tuples from JSON.

    Parameters
    ----------
    name : str
        field name
    value : Any
    """
    if value is None:
        return None
    match name:
        case "XYZ":
            return np.asarray(value, dtype=np.float64)
        case "posPerCondition":
            return np.asarray(value, dtype=np.int64)
        case "montageGridSize":
            return tuple(value)
        case _:
            return value
