from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..general.matfile import (
    column,
    emptyDouble,
    fromCell,
    hasFields,
    isUnset,
    row,
    scalar,
    structArray,
    toCell,
    vector,
)
from ..general.Position import Position
from ..general.shared import linspace, matlabRound, matlabSum, nanmean, nanstd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

# radial bin width of makeRadialAvgSeg in microns, about two cell widths
_BIN_WIDTH_MICRON = 8
# RadialProfile fields stored as nBins x 1 columns in MATLAB
_PROFILE_COLUMNS = ("NucArea", "CytMaskArea")


@dataclass
class RadialProfile:
    """
    Radial profile of one time point: rows are radial bins, columns data channels.

    Attributes
    ----------
    BinEdges : numpy.ndarray or None
        radial bin edges in pixels, assumed to be the same for segmented and
        unsegmented
    NucAvgSeg, NucStdSeg, CytAvgSeg, CytStdSeg, NucCytRatio : numpy.ndarray or None
        nBins x nChannels: radial average and standard deviation based on
        segmentation
    nCells : numpy.ndarray or None
        number of cells per bin
    NucArea, CytMaskArea : numpy.ndarray or None
        mean nuclear area and cytoplasmic mask area per bin
    NucAvg, NucStd, CytAvg, CytStd : numpy.ndarray or None
        nBins x nChannels: radial average and standard deviation without
        segmentation (``makeRadialAvgNoSeg``, not ported)
    extra : dict
        fields this class does not define, as mat-io loaded them
    """

    BinEdges: NDArray[np.float64] | None = None
    NucAvgSeg: NDArray[np.float64] | None = None
    NucStdSeg: NDArray[np.float64] | None = None
    CytAvgSeg: NDArray[np.float64] | None = None
    CytStdSeg: NDArray[np.float64] | None = None
    NucCytRatio: NDArray[np.float64] | None = None
    nCells: NDArray[np.int64] | None = None
    NucArea: NDArray[np.float64] | None = None
    CytMaskArea: NDArray[np.float64] | None = None
    NucAvg: NDArray[np.float64] | None = None
    NucStd: NDArray[np.float64] | None = None
    CytAvg: NDArray[np.float64] | None = None
    CytStd: NDArray[np.float64] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Colony(Position):
    """
    Data class to store a stem cell colony.

    The constructor routes are those of ``Position`` (``Colony(meta, id)`` is
    ``Colony.from_metadata(meta, ID)``).

    Attributes
    ----------
    center : numpy.ndarray or None
        nTime x 2 x-y pixel coordinates of center (relative to btf), 0-based
    well : int or None
        well located in, 0-based
    radiusPixel : float or None
        radius of colony
    radiusMicron : float or None
    radialProfile : list of RadialProfile
        one per time point
    I : Any
        second moments (inertia tensor) per channel, from ``calculateMoments``; as
        mat-io loads it from MATLAB files
    """

    center: NDArray[np.float64] | None = None
    well: int | None = None
    radiusPixel: float | None = None
    radiusMicron: float | None = None
    radialProfile: list[RadialProfile] = field(default_factory=list)
    I: list[NDArray[np.float64]] | None = None

    @property
    def radius(self) -> float | None:
        """=radiusPixel for compatibility with CellTracker."""
        return self.radiusPixel

    def extractData(
        self, dataDir: str | Path, opts: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run ``Position.extractData``, then center the colony and drop cells outside
        it.
        """
        debugInfo = super().extractData(dataDir, opts)
        self.center = np.zeros((self.nTime, 2), dtype=np.float64)
        self.setCenter()
        return debugInfo

    def setCenter(self, margin: float = 20) -> None:
        """
        Set the center to the area-weighted mean centroid and drop cells outside.

        A cell is outside when it is farther than ``radiusPixel + margin/xyres``
        from the center; it is removed from every cellData field except
        ``background`` (and ``cytLevel`` when that is empty). The center is then
        recomputed without it.

        ``ncells`` holds the count of each time point, per-cell pixel lists
        (``keepPixelIdxs``) keep the lists of the cells inside, and the centroid of a
        single cell is its own position. MATLAB assigns the last count to all of
        ``ncells``, errors on the pixel lists (``(~outside,:)`` on a 1 x n cell) and
        averages a single cell's x and y.

        Parameters
        ----------
        margin : float, optional
            margin in microns
        """
        if self.center is None:
            self.center = np.zeros((self.nTime, 2), dtype=np.float64)
        # MATLAB's struct array has a field if any time point set it
        present = list(
            dict.fromkeys(
                [
                    *(
                        f.name
                        for cell in self.cellData
                        for f in fields(cell)
                        if f.name != "extra" and getattr(cell, f.name) is not None
                    ),
                    *(name for cell in self.cellData for name in cell.extra),
                ]
            )
        )
        for ti in range(self.nTime):
            cell = self.cellData[ti]
            # extractData setting center based on mean cell centroid
            self.center[ti] = _weightedCentroid(cell.XY, cell.nucArea)

            # exclude cells/junk outside colony
            XY = _required(cell.XY, "XY")
            d = np.sqrt(
                (XY[:, 0] - self.center[ti, 0]) ** 2
                + (XY[:, 1] - self.center[ti, 1]) ** 2
            )
            radiusPixel = _required(self.radiusPixel, "radiusPixel")
            xyres = _required(self.radiusMicron, "radiusMicron") / radiusPixel
            outside = d > radiusPixel + margin / xyres

            names = [name for name in present if name != "background"]
            if cell.cytLevel is None or cell.cytLevel.size == 0:
                names = [name for name in names if name != "cytLevel"]
            for name in names:
                if name in cell.extra:
                    cell.extra[name] = _selectRows(cell.extra[name], ~outside, name)
                else:
                    setattr(
                        cell, name, _selectRows(getattr(cell, name), ~outside, name)
                    )

            # count of this time point (MATLAB assigns it to all of ncells)
            if self.ncells is None or self.ncells.size < self.nTime:
                ncells = np.zeros(self.nTime, dtype=np.int64)
                if self.ncells is not None:
                    ncells[: self.ncells.size] = self.ncells
                self.ncells = ncells
            self.ncells[ti] = int(np.sum(~outside))

            # recenter after removing junk outside
            self.center[ti] = _weightedCentroid(cell.XY, cell.nucArea)

    def makeRadialAvgSeg(
        self,
        channels: Sequence[int] | None = None,
        normChannel: int | None = None,
        badidx: Sequence[NDArray[np.bool_]] | None = None,
    ) -> None:
        """
        Create radial profiles of segmented single cell data.

        Populates ``radialProfile`` (one RadialProfile per time point, rows are
        radial bins, columns channels) and the ``timeTraces`` entries
        ``radAvgNuc``, ``radAvgCyt``, ``radAvgRatio`` and ``moment``, lists
        indexed by channel. Bins are ``sqrt(linspace(0, radiusPixel^2, N + 1))``
        with ``N = radiusMicron/8`` (about two cell widths), around the mean cell
        position.

        Parameters
        ----------
        channels : sequence of int or None, optional
            columns of nucLevel/cytLevel (positions in dataChannels), 0-based;
            all by default
        normChannel : int or None, optional
            column to divide the nuclear levels by after background subtraction,
            0-based. MATLAB passes a 1-based column and 0 for none; None here.
        badidx : sequence of numpy.ndarray or None, optional
            per time point, cells to leave out of the bins
        """
        warnings.warn(
            "this function averages in radial bins that may contain very few points "
            "on the edge, leading to artefacts of averages going down on the edge, "
            "plotRadialProfiles no longer uses this as input but computes with fixed "
            "numbers of points per bin directly from stats",
            UserWarning,
            stacklevel=2,
        )
        if channels is None:
            if self.dataChannels is None or self.dataChannels.size == 0:
                raise ValueError("dataChannel and channels empty")
            channels = range(self.dataChannels.size)
        channels = list(channels)

        self.radialProfile = [RadialProfile()]
        radiusPixel = _required(self.radiusPixel, "radiusPixel")
        N = _required(self.radiusMicron, "radiusMicron") / _BIN_WIDTH_MICRON
        binEdges = np.sqrt(linspace(0, radiusPixel**2, N + 1))
        nBins: int | None = None

        for ti, cell in enumerate(self.cellData):
            XY = cell.XY
            if XY is None or XY.size == 0:
                continue
            badidxti = (
                np.zeros(XY.shape[0], dtype=np.bool_) if badidx is None else badidx[ti]
            )
            XY = _centered(XY)

            # determine which bin each cell is in; MATLAB histc: bin k (1-based)
            # holds edges(k) <= r < edges(k+1); the last edge's own bin is ignored
            r = np.sqrt(XY[:, 0] ** 2 + XY[:, 1] ** 2)
            bini = np.searchsorted(binEdges, r, side="right")
            nBins = binEdges.size - 1

            nCh = 0 if self.dataChannels is None else self.dataChannels.size
            NucAvgSeg = np.zeros((nBins, nCh))
            NucStdSeg = np.zeros((nBins, nCh))
            CytAvgSeg = np.zeros((nBins, nCh))
            CytStdSeg = np.zeros((nBins, nCh))
            nCells = np.zeros(nBins, dtype=np.int64)
            NucArea = np.zeros(nBins)
            NucCytRatio = np.zeros((nBins, nCh))
            CytMaskArea = np.zeros(nBins)
            cyt = cell.cytLevel is not None and cell.cytLevel.size > 0
            nucLevel = _required(cell.nucLevel, "nucLevel")
            background = _required(cell.background, "background")
            nucArea = _required(cell.nucArea, "nucArea")

            for cii in channels:
                for i in range(nBins):
                    # for the cells in bini calculate properties
                    idx = (bini == i + 1) & ~badidxti
                    nucbindata = nucLevel[idx, cii] - background[cii]

                    # make nuc:cyt before potentially normalizing nuc by DAPI
                    # levels below
                    if cyt:
                        cytLevel = _required(cell.cytLevel, "cytLevel")
                        cytbindata = cytLevel[idx, cii] - background[cii]
                        CytAvgSeg[i, cii] = nanmean(cytbindata)
                        CytStdSeg[i, cii] = nanstd(cytbindata)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            R = nucbindata / cytbindata
                        NucCytRatio[i, cii] = nanmean(R)

                    # 180626 the behavior is different here from old code, where
                    # normChannel = 0 normalized by cytoplasm, because here
                    # NucCytRatio is its own thing, this may affect Smad2 analysis
                    # if rerun
                    if normChannel is not None:
                        bg = nucLevel[idx, normChannel] - background[normChannel]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            nucbindata = nucbindata / bg

                    NucAvgSeg[i, cii] = nanmean(nucbindata)
                    NucStdSeg[i, cii] = nanstd(nucbindata)
                    nCells[i] = int(np.sum(idx))
                    NucArea[i] = nanmean(nucArea[idx])
                    if cyt:
                        cytMaskArea = _required(cell.cytMaskArea, "cytMaskArea")
                        CytMaskArea[i] = nanmean(cytMaskArea[idx])

            # MATLAB's this.radialProfile(ti) = ... pads skipped time points
            while len(self.radialProfile) <= ti:
                self.radialProfile.append(RadialProfile())
            self.radialProfile[ti] = RadialProfile(
                BinEdges=binEdges.copy(),
                NucAvgSeg=NucAvgSeg,
                NucStdSeg=NucStdSeg,
                CytAvgSeg=CytAvgSeg,
                CytStdSeg=CytStdSeg,
                nCells=nCells,
                NucArea=NucArea,
                NucCytRatio=NucCytRatio,
                CytMaskArea=CytMaskArea,
            )

        if nBins is None:
            # MATLAB's nBins is undefined when no time point has cells
            raise ValueError("no time point has cells")

        # make radial time traces
        for cii in channels:
            radAvgNuc = np.zeros((self.nTime, nBins))
            radAvgCyt = np.zeros((self.nTime, nBins))
            radAvgRatio = np.zeros((self.nTime, nBins))
            moment = np.zeros((self.nTime, 2))
            for ti, cell in enumerate(self.cellData):
                # moment
                # 1-based as in _centered
                XY1 = _required(cell.XY, "XY") + 1
                XY = XY1 - _meanRows(XY1)
                nucdata = _required(cell.nucLevel, "nucLevel")[:, cii]
                with np.errstate(divide="ignore", invalid="ignore"):
                    moment[ti] = _sumRows(XY * nucdata[:, None]) / matlabSum(nucdata)

                # radial averages
                profile = self.radialProfile[ti]
                radAvgNuc[ti] = _required(profile.NucAvgSeg, "NucAvgSeg")[:, cii]
                radAvgCyt[ti] = _required(profile.CytAvgSeg, "CytAvgSeg")[:, cii]
                radAvgRatio[ti] = _required(profile.NucCytRatio, "NucCytRatio")[:, cii]
            for name, value in (
                ("radAvgNuc", radAvgNuc),
                ("radAvgCyt", radAvgCyt),
                ("radAvgRatio", radAvgRatio),
                ("moment", moment),
            ):
                _setCellEntry(self.timeTraces, name, cii, value)

    def makeRadialAvgNoSeg(self, *args: Any) -> None:
        """
        Radial averages of the image without segmentation.

        Not ported: it needs ``makeRadialBinningMasks``, which is not in the MATLAB
        repository, and reads ``this.boundingBox``, which Colony no longer has
        (``docs/issues.md``).
        """
        raise NotImplementedError(
            "makeRadialAvgNoSeg needs makeRadialBinningMasks, which is not in the "
            "MATLAB repository"
        )

    def calculateMoments(self, colimg: NDArray[Any]) -> None:
        """
        Center of mass and inertia tensor of each channel of a colony image.

        Sets ``I`` to the inertia tensor of each channel, a 2 x 2 array, about the
        center of mass of the background-subtracted intensity inside the colony
        radius; coordinates are relative to the image center (x columns, y rows).
        The center of mass is not kept. MATLAB stores it in ``this.CM``, a property
        commented out of the class, so it errors; its coordinate grid also swaps
        rows and columns, which fails for non-square images.

        Parameters
        ----------
        colimg : numpy.ndarray
            colony image, y x channel
        """
        siz = colimg.shape
        # image center, 1-based as in MATLAB (round: halves away from zero)
        C = np.floor(np.array(siz[:2], dtype=np.float64) / 2 + 0.5)
        X, Y = np.meshgrid(
            np.arange(1, siz[1] + 1, dtype=np.float64),
            np.arange(1, siz[0] + 1, dtype=np.float64),
        )
        X = X - C[1]
        Y = Y - C[0]

        def total(A: NDArray[np.float64]) -> float:
            # MATLAB's sum(sum(A)): column sums, then their sum
            return matlabSum(np.array([matlabSum(A[:, k]) for k in range(A.shape[1])]))

        R = float(matlabRound(np.array(_required(self.radiusPixel, "radiusPixel"))))
        mask = X**2 + Y**2 < R**2
        self.I = []
        for ci in range(self.nChannels or 0):
            # background intensity outside colony
            M = colimg[:, :, ci].astype(np.float64)
            outside = M.ravel(order="F")[~mask.ravel(order="F")]
            bg = matlabSum(outside) / outside.size
            M = M * mask

            # weight for center of mass
            Mp = M - bg
            W = Mp / matlabSum(Mp.ravel(order="F"))
            CM = (total(W * X), total(W * Y))

            # inertia tensor
            Xp = X - CM[0]
            Yp = Y - CM[1]
            Ixy = total(W * Yp * Xp)
            self.I.append(
                np.array(
                    [[total(W * Xp * Xp), Ixy], [Ixy, total(W * Yp * Yp)]],
                    dtype=np.float64,
                )
            )

    def setRadius(self, radiusMicron: float, resolution: float) -> None:
        """
        Set the radius in microns and in pixels.

        Parameters
        ----------
        radiusMicron : float
        resolution : float
            microns per pixel
        """
        self.radiusMicron = radiusMicron
        # MATLAB round: halves away from zero (D5)
        self.radiusPixel = float(matlabRound(np.array(radiusMicron / resolution)))

    def _setFromMatlab(self, values: dict[str, Any]) -> None:
        """
        Set the fields from MATLAB property values, popping the properties used.

        Parameters
        ----------
        values : dict
            property name -> value as returned by mat-io
        """
        super()._setFromMatlab(values)
        center = values.pop("center", None)
        # MATLAB pixel coordinates are 1-based
        self.center = (
            None
            if isUnset(center)
            else np.atleast_2d(np.asarray(center, np.float64)) - 1
        )
        well = values.pop("well", None)
        # MATLAB conditions are 1-based
        self.well = None if isUnset(well) else int(np.asarray(well).item()) - 1
        for name in ("radiusPixel", "radiusMicron"):
            value = values.pop(name, None)
            setattr(
                self, name, None if isUnset(value) else float(np.asarray(value).item())
            )
        self.radialProfile = _radialProfileFromMatlab(values.pop("radialProfile", None))
        I = values.pop("I", None)
        # a cell of 2 x 2 tensors, one per channel
        self.I = (
            None
            if isUnset(I)
            else fromCell(I, lambda v: np.asarray(v, dtype=np.float64))
        )

    def _toMatlab(self) -> dict[str, Any]:
        """Convert the fields to MATLAB property values; reverses ``_setFromMatlab``."""
        return {
            **super()._toMatlab(),
            "center": emptyDouble() if self.center is None else self.center + 1,
            "well": scalar(None if self.well is None else self.well + 1),
            "radiusPixel": scalar(self.radiusPixel),
            "radiusMicron": scalar(self.radiusMicron),
            "radialProfile": _radialProfileToMatlab(self.radialProfile),
            "I": emptyDouble()
            if self.I is None
            else toCell(
                list(self.I),
                isGrid=False,
                convert=lambda v: np.asarray(v, dtype=np.float64),
            ),
        }


def _required(value: Any, name: str) -> Any:
    """Return a field MATLAB would index, raising where MATLAB would error on ``[]``."""
    if value is None:
        raise ValueError(f"{name} is not set")
    return value


def _weightedCentroid(
    XY: NDArray[np.float64] | None, nucArea: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    """
    MATLAB's ``mean(nucArea.*XY)/mean(nucArea)``, 0-based.

    Computed in MATLAB's 1-based coordinates and sums so the rounding matches; shifting
    by 1 is exact for these coordinates.
    """
    XY1 = _required(XY, "XY") + 1
    area = _required(nucArea, "nucArea")
    with np.errstate(divide="ignore", invalid="ignore"):
        meanArea = matlabSum(area) / area.size
        CM = _meanRows(area[:, None] * XY1) / meanArea
    return CM - 1


def _sumRows(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    MATLAB's ``sum(A, 1)`` on an n x k matrix, one value per column.

    MATLAB's ``sum(A)`` sums a single row across instead; the port sums per column for
    one cell too.
    """
    return np.array([matlabSum(A[:, k]) for k in range(A.shape[1])], dtype=np.float64)


def _meanRows(A: NDArray[np.float64]) -> NDArray[np.float64]:
    """MATLAB's ``mean(A, 1)`` on an n x k matrix, one value per column."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return _sumRows(A) / A.shape[0]


def _centered(XY: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    MATLAB's ``XY - mean(XY)`` per column, computed on 1-based coordinates.

    The difference equals the 0-based one mathematically; computing it from the
    1-based values reproduces MATLAB's rounding.
    """
    XY1 = XY + 1
    n = XY1.shape[0]
    return np.column_stack(
        [XY1[:, k] - matlabSum(XY1[:, k]) / n for k in range(XY1.shape[1])]
    )


def _selectRows(value: Any, keep: NDArray[np.bool_], name: str) -> Any:
    """
    MATLAB's ``value(keep,:)`` on a cellData field.

    Per-cell pixel lists (a 1 x n cell in MATLAB) keep the lists of the kept cells;
    MATLAB's ``(keep,:)`` errors on them.
    """
    if isinstance(value, list):
        return [value[k] for k in np.flatnonzero(keep)]
    # [] at this time point has no rows: MATLAB errors unless no row is kept
    nRows = 0 if value is None else (np.shape(value)[0] if np.ndim(value) > 0 else 1)
    kept = np.flatnonzero(keep)
    if kept.size and kept[-1] >= nRows:
        raise IndexError(
            f"cellData.{name}: the logical indices in position 1 contain a true "
            "value outside of the array bounds"
        )
    if value is None:
        return None
    return np.asarray(value)[kept]


def _setCellEntry(
    timeTraces: dict[str, Any], name: str, index: int, value: NDArray[np.float64]
) -> None:
    """MATLAB's ``timeTraces.(name){index} = value``: the cell grows with ``[]``."""
    entries: list[Any] = list(timeTraces.get(name, []))
    while len(entries) <= index:
        entries.append(None)
    entries[index] = value
    timeTraces[name] = entries


def _profileFieldFromMatlab(name: str, value: Any) -> Any:
    """Convert one radialProfile field loaded by mat-io to the RadialProfile type."""
    match name:
        case "BinEdges":
            return vector(value, np.float64)
        case "nCells":
            return vector(value, np.int64)
        case _ if name in _PROFILE_COLUMNS:
            return vector(value, np.float64)
        case _:
            return np.atleast_2d(np.asarray(value, dtype=np.float64))


def _profileFieldToMatlab(name: str, value: Any) -> Any:
    """Convert one RadialProfile field to what MATLAB stores."""
    match name:
        case "BinEdges":
            return row(value)
        case "nCells":
            return column(value)
        case _ if name in _PROFILE_COLUMNS:
            return column(value)
        case _:
            return np.asarray(value, dtype=np.float64)


def _radialProfileFromMatlab(value: Any) -> list[RadialProfile]:
    """Convert the MATLAB radialProfile struct array to RadialProfile per time point."""
    if not hasFields(value):
        return []
    known = {f.name for f in fields(RadialProfile)} - {"extra"}
    profiles: list[RadialProfile] = []
    for element in np.ravel(value, order="F"):
        profile = RadialProfile()
        for name in element.dtype.names:
            item = element[name]
            if name not in known:
                profile.extra[name] = item
            elif not isUnset(item):
                setattr(profile, name, _profileFieldFromMatlab(name, item))
        profiles.append(profile)
    return profiles


def _radialProfileToMatlab(profiles: Sequence[RadialProfile]) -> NDArray[Any]:
    """Convert RadialProfile per time point to a MATLAB struct array, or ``[]``."""
    if not profiles:
        return emptyDouble()
    elements = [
        {
            **{
                f.name: _profileFieldToMatlab(f.name, getattr(profile, f.name))
                for f in fields(profile)
                if f.name != "extra" and getattr(profile, f.name) is not None
            },
            **profile.extra,
        }
        for profile in profiles
    ]
    return structArray(elements)
