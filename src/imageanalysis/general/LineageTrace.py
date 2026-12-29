"""Link fixed cells to the cells at the end of a live time-lapse and their histories."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..live.graphSignalingHistories import graphSignalingHistories
from ..live.livefixedlinker import livefixedlinker
from ..preprocessing.stitchedlim import stitchedlim
from .Metadata import Metadata
from .Position import Position
from .shared import imadjust, matlabRound
from .xcorr2fft import xcorr2fft

if TYPE_CHECKING:
    from collections.abc import Sequence

# cellData fields copied from the live position into the histories
_HISTORY_FIELDS = (
    "XY",
    "NCratio",
    "nucLevel",
    "cytLevel",
    "nucArea",
    "nucZ",
    "nucMajorAxis",
    "nucMinorAxis",
)
# folder with maximum intensity projections, tried when loading from the data
# folder fails
_MIP_DIR = "MIP"


@dataclass
class LineageTrace:
    """
    Fixed and live data of the same samples, and the links between their cells.

    The image size depends on stitching parameters, but all frames and
    channels should have the same size in the live data, and all channels in
    the fixed data should have the same image size based on the stitching
    approach (or (1024, 1024) if not stitched). Position indices are 0-based.

    Attributes
    ----------
    live_position : list of Position
        positions from time-lapse data
    fixed_position : list of Position
        positions from fixed cell data, in the same order
    liveMeta, fixedMeta : Metadata or None
        live and fixed image metadata
    histories : list
        per position, the signaling histories with fate markers of the cells
        in the fixed image (see ``makeHistories``), None until made
    liveSize, fixedSize : tuple of int or None
        size in pixels of the live and fixed images of the last aligned position
    dataDir : pathlib.Path or None
        base folder containing the data; only used to help locate liveDir and
        fixedDir
    liveDir, fixedDir : pathlib.Path or None
        folders containing the raw live and fixed data
    mapped_idxs : list or None
        per position, the 0-based index of the live cell mapped to each cell
        in the fixed data, -1 for no corresponding cell; None before
        ``mapPoints`` (MATLAB ``[]``)
    shiftyx : list
        per position, the shift found between live and fixed images, as
        (shifty, shiftx)
    """

    live_position: list[Position] = field(default_factory=list)
    fixed_position: list[Position] = field(default_factory=list)
    liveMeta: Metadata | None = None
    fixedMeta: Metadata | None = None
    histories: list[list[dict[str, NDArray[Any]]] | None] = field(default_factory=list)
    liveSize: tuple[int, ...] | None = None
    fixedSize: tuple[int, ...] | None = None
    dataDir: Path | None = None
    liveDir: Path | None = None
    fixedDir: Path | None = None
    mapped_idxs: list[NDArray[np.int64] | None] | None = None
    shiftyx: list[NDArray[np.float64] | None] = field(default_factory=list)

    @classmethod
    def from_dirs(cls, liveDir: str | Path, fixedDir: str | Path) -> LineageTrace:
        """
        Load the live and fixed positions and metadata from their folders.

        Parameters
        ----------
        liveDir, fixedDir : str or pathlib.Path
            folders holding ``positions.mat`` and ``meta.mat``
        """
        liveDir, fixedDir = Path(liveDir), Path(fixedDir)
        return cls.from_positions(
            live_position=Position.load(filename=liveDir / "positions.mat"),
            fixed_position=Position.load(filename=fixedDir / "positions.mat"),
            liveDir=liveDir,
            fixedDir=fixedDir,
        )

    @classmethod
    def from_positions(
        cls,
        live_position: Sequence[Position],
        fixed_position: Sequence[Position],
        liveDir: str | Path,
        fixedDir: str | Path,
        liveMeta: Metadata | None = None,
        fixedMeta: Metadata | None = None,
    ) -> LineageTrace:
        """
        Combine live and fixed positions with the folders of their raw data.

        Parameters
        ----------
        live_position, fixed_position : sequence of Position
        liveDir, fixedDir : str or pathlib.Path
            folders containing the raw live and fixed data
        liveMeta, fixedMeta : Metadata, optional
            give both, or neither to load ``meta.mat`` from liveDir and fixedDir
        """
        liveDir, fixedDir = Path(liveDir), Path(fixedDir)
        if liveMeta is None or fixedMeta is None:
            liveMeta = Metadata.load(filename=liveDir / "meta.mat")
            fixedMeta = Metadata.load(filename=fixedDir / "meta.mat")
        this = cls(
            live_position=list(live_position),
            fixed_position=list(fixed_position),
            liveMeta=liveMeta,
            fixedMeta=fixedMeta,
            liveDir=liveDir,
            fixedDir=fixedDir,
        )
        n = len(this.live_position)
        this.histories = [None] * n
        this.mapped_idxs = None
        this.shiftyx = [None] * n
        return this

    def selectLiveDir(self) -> None:
        """
        Manually select live cell data folder.

        Raises
        ------
        NotImplementedError
            MATLAB opens a folder dialog (``uigetdir``); set ``liveDir`` instead
        """
        raise NotImplementedError("folder dialogs are not ported; set liveDir")

    def selectFixedDir(self) -> None:
        """
        Manually select fixed data folder.

        Raises
        ------
        NotImplementedError
            MATLAB opens a folder dialog (``uigetdir``); set ``fixedDir`` instead
        """
        raise NotImplementedError("folder dialogs are not ported; set fixedDir")

    def _loadNuclearImages(self, pidx: int) -> tuple[NDArray[Any], NDArray[Any]]:
        """Load the last live and the fixed nuclear image, max-projected over z."""
        p_live = self.live_position[pidx]
        p_fixed = self.fixed_position[pidx]
        assert self.liveDir is not None and self.fixedDir is not None
        live = _loadImageOrMIP(p_live, self.liveDir, p_live.nTime - 1)
        fixed = _loadImageOrMIP(p_fixed, self.fixedDir, 0)
        return live, fixed

    def align_positions(self, pidx: int, alignmentMethod: str) -> NDArray[np.float64]:
        """
        Find the shift between live and fixed images and shift the fixed cells.

        Mostly called from within ``mapPoints``. Sets ``liveSize``,
        ``fixedSize`` and ``shiftyx[pidx]``.

        ``colonyCenter`` shifts by the rounded difference between the fixed colony
        center and the live colony center of the last time point, the frame the
        images are aligned to. MATLAB subtracts the whole live center array and takes
        its first two elements, the x shifts of the first two time points when the
        live colony has more than one.

        Parameters
        ----------
        pidx : int
            0-based index of the position whose images are aligned
        alignmentMethod : str
            how images from subsequent imaging rounds are aligned:
            'automatic' - cross correlation to rigidly register nuclear images;
            'colonyCenter' - for micropatterns, align the colony centroids;
            'manual' - align interactively (not ported)

        Returns
        -------
        numpy.ndarray
            ncells x 2 adjusted cell locations in the fixed image, 0-based

        Raises
        ------
        NotImplementedError
            for an unset liveDir or fixedDir (MATLAB opens a folder dialog), and
            for 'manual'
        ValueError
            for 'colonyCenter' on positions that are not Colony objects, and
            for an unknown method
        """
        from ..micropattern.Colony import Colony

        # if the fixed or live directory is not set, set it
        if self.fixedDir is None:
            self.selectFixedDir()
        if self.liveDir is None:
            self.selectLiveDir()

        p_live = self.live_position[pidx]
        p_fixed = self.fixed_position[pidx]
        # load images for image-based alignment
        live, fixed = self._loadNuclearImages(pidx)
        # make images the same size
        self.liveSize = live.shape
        self.fixedSize = fixed.shape
        m, n = min(live.shape[0], fixed.shape[0]), min(live.shape[1], fixed.shape[1])
        live = live[:m, :n]
        fixed = fixed[:m, :n]

        match alignmentMethod:
            case "automatic":
                # automatically determine shift between fixed and live images
                shiftx, shifty, _, _ = xcorr2fft(live, fixed)
            case "colonyCenter":
                # alignment by colony center
                if not isinstance(p_live, Colony) or not isinstance(p_fixed, Colony):
                    raise ValueError(
                        "colony centers can only be used for data of Colony type"
                    )
                assert p_live.center is not None and p_fixed.center is not None
                shift = matlabRound(p_fixed.center[0] - p_live.center[-1])
                shifty, shiftx = float(shift[0]), float(shift[1])
            case "manual":
                raise NotImplementedError(
                    "manual alignment is interactive in MATLAB and not ported"
                )
            case _:
                # MATLAB errors on the undefined shift
                raise ValueError(f"unknown alignmentMethod {alignmentMethod!r}")
        self.shiftyx[pidx] = np.array([shifty, shiftx], dtype=np.float64)
        # shift the XY positions of cells in the fixed frame accordingly
        fixed_XY = p_fixed.cellData[0].XY if p_fixed.cellData else None
        if fixed_XY is None or fixed_XY.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        return fixed_XY - np.array([shifty, shiftx])

    def mapPoints(
        self,
        max_distance: float,
        positionIdx: Sequence[int] | None = None,
        alignmentMethod: str = "automatic",
        useZ: bool = False,
    ) -> None:
        """
        Map the cells of the fixed data to cells at the end of the live data.

        For every position, aligns the images, then links cells as a linear
        assignment problem (``livefixedlinker``). Resets ``mapped_idxs`` and
        sets it for the positions in positionIdx.

        Parameters
        ----------
        max_distance : float
            maximum expected cell movement distance in pixels; typical
            max_distance for 40x images = 30 (half for 20x)
        positionIdx : sequence of int, optional
            0-based positions to map, default all
        alignmentMethod : str, optional
            see ``align_positions``, default 'automatic'
        useZ : bool, optional
            link on xyz positions in microns

        Raises
        ------
        NotImplementedError
            for useZ: ``LiveFixedLinkerWithZ_v2.m`` is not in the MATLAB
            repository
        """
        if positionIdx is None:
            positionIdx = range(len(self.live_position))
        if useZ:
            raise NotImplementedError(
                "useZ needs LiveFixedLinkerWithZ_v2, which is not in the MATLAB repository"
            )

        mapped: list[NDArray[np.int64] | None] = [None] * len(self.live_position)
        self.mapped_idxs = mapped
        for pidx in positionIdx:
            print(f"position {pidx}")
            p_live = self.live_position[pidx]
            p_fixed = self.fixed_position[pidx]
            # get information for frame-frame cell linking
            nSource = 0 if p_live.ncells is None else int(p_live.ncells[-1])
            nTarget = 0 if p_fixed.ncells is None else int(p_fixed.ncells[0])
            source_info = np.ones((nSource, 4), dtype=np.float64)
            target_info = np.ones((nTarget, 4), dtype=np.float64)
            liveXY = p_live.cellData[-1].XY
            if liveXY is not None and liveXY.size:
                source_info[:, 0:2] = liveXY

            # align images to get cell positions for target_info
            print("Aligning positions")
            targetXY = self.align_positions(pidx=pidx, alignmentMethod=alignmentMethod)
            if targetXY.size:
                target_info[:, 0:2] = targetXY
            assert self.liveSize is not None and self.fixedSize is not None
            imsize = np.minimum(self.liveSize, self.fixedSize)

            # do the linking as a linear assignment problem
            print("Linking cells from live to fixed data")
            if target_info.shape[0] == 0 or source_info.shape[0] == 0:
                source_indices = np.full(target_info.shape[0], -1, dtype=np.int64)
            else:
                _, source_indices, _ = livefixedlinker(
                    source_info=source_info,
                    target_info=target_info,
                    imsize=imsize,
                    max_distance=max_distance,
                )
            mapped[pidx] = source_indices
            print(f"Number of links = {int(np.sum(source_indices >= 0))}")

    def checkAlignment(
        self, pidx: int, markersize: float = 10, linewidth: float = 2
    ) -> None:
        """
        Overlay the shifted images and show the links between fixed and live cells.

        Run after ``mapPoints``. Draws on the current matplotlib axes: the
        contrast-stretched live image in green and the shifted fixed image in
        magenta (``imshowpair`` false color), fixed cells as black dots, and an
        arrow from each linked fixed cell to its live cell.

        Parameters
        ----------
        pidx : int
            0-based position
        markersize : float, optional
            fixed cell marker size, default 10
        linewidth : float, optional
            arrow line width, default 2
        """
        import matplotlib.pyplot as plt

        assert self.mapped_idxs is not None
        shift = self.shiftyx[pidx]
        mapped = self.mapped_idxs[pidx]
        assert shift is not None and mapped is not None
        p_live = self.live_position[pidx]
        p_fixed = self.fixed_position[pidx]
        liveIm, fixedIm = self._loadNuclearImages(pidx)

        mn = (
            min(liveIm.shape[0], fixedIm.shape[0]),
            min(liveIm.shape[1], fixedIm.shape[1]),
        )
        m, n = mn
        liveIm = liveIm[:m, :n]
        fixedIm = fixedIm[:m, :n]

        shifty, shiftx = int(shift[0]), int(shift[1])
        # MATLAB's 1-based ranges; shiftx is the row shift (see xcorr2fft)
        xinrange = np.arange(max(1, 1 + shiftx), min(m, m + shiftx) + 1) - 1
        xoutrange = np.arange(max(1, 1 - shiftx), min(m, m - shiftx) + 1) - 1
        yinrange = np.arange(max(1, 1 + shifty), min(n, n + shifty) + 1) - 1
        youtrange = np.arange(max(1, 1 - shifty), min(n, n - shifty) + 1) - 1

        aligned = np.zeros(mn, dtype=np.uint16)
        aligned[np.ix_(xoutrange, youtrange)] = fixedIm[np.ix_(xinrange, yinrange)]

        ax = plt.gca()
        ax.imshow(
            _imshowpair(
                imadjust(liveIm, stitchedlim(liveIm)),
                imadjust(aligned, stitchedlim(aligned)),
            )
        )
        ax.set_axis_off()

        fixedXY = p_fixed.cellData[0].XY
        liveXY = p_live.cellData[-1].XY
        if fixedXY is not None and fixedXY.size and liveXY is not None and liveXY.size:
            XYfixed = fixedXY - np.array([shifty, shiftx])
            XYlive = liveXY

            mappedSourceIdx = np.flatnonzero(mapped >= 0)
            mappedTargetIdx = mapped[mappedSourceIdx]
            dXY = XYlive[mappedTargetIdx] - XYfixed[mappedSourceIdx]

            # MATLAB scatter size is the marker area in points^2, as in matplotlib
            ax.scatter(XYfixed[:, 0], XYfixed[:, 1], s=markersize, c="k")
            # scale 0 in MATLAB: arrows drawn at data length
            ax.quiver(
                XYfixed[mappedSourceIdx, 0],
                XYfixed[mappedSourceIdx, 1],
                dXY[:, 0],
                dXY[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1,
                color="k",
                width=linewidth / 1000,
            )

    def makeHistories(self, pidx: int, max_distance: float = 30) -> None:
        """
        Build signaling histories of the fixed cells from the live data.

        Uses the alignment of the nuclear image in the fixed data to the last
        frame of the live data and the nearest-neighbor linking from
        ``mapPoints``, which establish correspondence between each cell (or
        most of them) in the fixed data and a cell in the live data, and walks
        the live tracking graph ``Position.G`` back from each linked cell.
        Each history gets the fixed cell's ``nucLevel`` as ``fateMarkers``.

        If ``mapPoints`` has not mapped pidx, this maps it first (which resets the
        other positions' mappings, as ``mapPoints`` does). With no linked cell the
        histories are empty. MATLAB passes pidx as ``mapPoints``' options struct
        and errors, and errors on an empty history list.

        Parameters
        ----------
        pidx : int
            0-based position
        max_distance : float, optional
            maximum linking distance in pixels, default 30, for mapPoints
        """
        mapped = None if self.mapped_idxs is None else self.mapped_idxs[pidx]
        if mapped is None or mapped.size == 0:
            self.mapPoints(max_distance, positionIdx=[pidx])
            assert self.mapped_idxs is not None
            mapped = self.mapped_idxs[pidx]
            assert mapped is not None

        fixedIdxs = np.flatnonzero(mapped >= 0)
        liveIdxs = mapped[fixedIdxs]

        G = self.live_position[pidx].G
        # build tracks from digraph
        histories = graphSignalingHistories(
            P=self.live_position[pidx], G=G, fields=_HISTORY_FIELDS, idxs=liveIdxs
        )
        # assign fate markers
        nucLevel = self.fixed_position[pidx].cellData[0].nucLevel
        assert nucLevel is not None
        fm = nucLevel[fixedIdxs, :]
        for ii, history in enumerate(histories):
            history["fateMarkers"] = fm[ii, :]
        self.histories[pidx] = histories

    def histories2mats(self, positionIdx: Sequence[int] | None = None) -> None:
        """
        Combine the histories of all positions into one matrix per field.

        Raises
        ------
        NotImplementedError
            always: it calls ``cleanHistory_v2.m``, which is not in the MATLAB
            repository
        """
        raise NotImplementedError(
            "histories2mats needs cleanHistory_v2, which is not in the MATLAB repository"
        )


def _loadImageOrMIP(position: Position, dataDir: Path, time: int) -> NDArray[Any]:
    """
    Load the nuclear channel at time from dataDir, else from dataDir/MIP; max over z.

    MATLAB catches any error of the first load; the port catches file errors.
    """
    try:
        image = position.loadImage(dataDir, position.nucChannel, time)
    except OSError:
        image = position.loadImage(dataDir / _MIP_DIR, position.nucChannel, time)
    # take MIP in case of z-slices
    return image.max(axis=2) if image.ndim == 3 else image


def _imshowpair(A: NDArray[Any], B: NDArray[Any]) -> NDArray[np.uint8]:
    """
    Green-magenta false color overlay of two images, as ``imshowpair(A, B)``.

    Each image is scaled to [0, 1] on its own range (MATLAB's default 'independent'
    scaling) and converted to uint8 as ``imfuse`` does; A goes to green, B to red and
    blue.
    """

    def scale(im: NDArray[Any]) -> NDArray[np.float64]:
        x = im.astype(np.float64)
        low, high = float(x.min()), float(x.max())
        return np.zeros_like(x) if high == low else (x - low) / (high - low)

    a, b = scale(A), scale(B)
    return np.floor(np.stack([b, a, b], axis=2) * 255 + 0.5).astype(np.uint8)
