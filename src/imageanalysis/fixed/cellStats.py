"""Class to compare cell fate statistics."""

from __future__ import annotations

import csv
import time
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.colormaps import orderedcolors
from imageanalysis.general.histForBarlikePlot import histForBarlikePlot
from imageanalysis.general.shared import (
    histc,
    linspace,
    mat2gray,
    matlabSum,
    nanmean,
    stretchlim,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.general.Position import CellData, Position

# getThresholds: largest number of Gaussian components tried
_KMAX = 6
# plot font size, as the MATLAB figures
_FONT_SIZE = 20


@dataclass
class cellStats:
    """
    Combined single-cell measurements per condition, with histograms and thresholds.

    source: ``cellStats`` class in imageanalysis/fixed/cellStats.m

    Construct with ``from_positions``. Per-condition data are nested lists
    indexed ``[well][time]``, MATLAB's ``{wellnr, ti}`` cells. Methods that
    MATLAB indexes linearly (``this.nucLevel{i}``) walk them column-major, wells
    first. Channels, wells and positions are 0-based.

    Attributes
    ----------
    area : float or None
        imaged area in cm^2
    conditions : list of str
    channelLabel : list of str or None
    markerChannels : numpy.ndarray
        columns of nucLevel to threshold, 0-based
    normalizeChannel : int or None
        column nucLevel is divided by (think DAPI), 0-based
    radiusPixel, radiusMicron : list
        colony radius per well (Colony input only)
    nucLevel, cytLevel : list of list of numpy.ndarray
        background-subtracted levels, cells x channels; cytLevel is empty when the
        cellData has no cytLevel
    XY : list of list of numpy.ndarray or None
        Colony input: X, Y relative to the colony center, and Z; None otherwise
    sample : list of list of numpy.ndarray
        position index of each cell, 0-based
    lim : list of numpy.ndarray
        (low, high) intensity limits per channel
    scale, offset : numpy.ndarray or None
        max - min and min of the levels per channel
    bins : list of numpy.ndarray
        histogram bin edges per channel
    histograms : numpy.ndarray or None
        object array [condition, channel, nuclear (0) or cytoplasmic (1), time]
        of counts, None where MATLAB leaves []
    othercelldata : list of list of dict
        the other cellData fields, concatenated over the positions of a well
    clustermodel, clusters, nClusters, clusterHistograms, cutoff
        Gaussian mixture of the normalized marker levels (sklearn
        GaussianMixture), per-condition labels, probabilities, means and standard
        deviations, and the cluster settings, from makeClusters
    thresholds : numpy.ndarray or None
        threshold per channel from getThresholds, 0 for non-marker channels
    """

    # meta
    area: float | None = None
    conditions: list[str] = field(default_factory=list)
    channelLabel: list[str] | None = None
    markerChannels: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    normalizeChannel: int | None = None
    # meta for Colony objects
    radiusPixel: list[Any] = field(default_factory=list)
    radiusMicron: list[Any] = field(default_factory=list)
    # basic stats
    nucLevel: list[list[NDArray[np.float64]]] = field(default_factory=list)
    cytLevel: list[list[NDArray[np.float64]]] = field(default_factory=list)
    XY: list[list[NDArray[np.float64] | None]] = field(default_factory=list)
    sample: list[list[NDArray[np.int64]]] = field(default_factory=list)
    lim: list[NDArray[np.float64]] = field(default_factory=list)
    scale: NDArray[np.float64] | None = None
    offset: NDArray[np.float64] | None = None
    bins: list[NDArray[np.float64]] = field(default_factory=list)
    histograms: NDArray[Any] | None = None
    othercelldata: list[list[dict[str, Any]]] = field(default_factory=list)
    # clusters
    clustermodel: Any = None
    clusters: list[dict[str, Any]] = field(default_factory=list)
    thresholds: NDArray[np.float64] | None = None
    nClusters: int | None = None
    clusterHistograms: NDArray[Any] | None = None
    cutoff: float | None = None

    @classmethod
    def from_cell(
        cls,
        allPositions: Sequence[Position],
        meta: Metadata,
        markerChannels: Sequence[int],
        normalizeChannel: int | None = None,
    ) -> cellStats:
        """
        Construct from one position per condition.

        source: constructor, ``iscell(allPositions)`` route

        Levels have the background subtracted; XY and sample stay empty. MATLAB
        compares ``numel(allPositions)`` with the cell array ``meta.conditions``,
        which always errors; this compares with the number of conditions.

        Parameters
        ----------
        allPositions : sequence of Position
            one position per condition
        meta : Metadata
            conditions, channelLabel, nTime and the image size and resolution for the
            area
        markerChannels : sequence of int
            0-based nucLevel columns
        normalizeChannel : int or None, optional
            0-based nucLevel column to divide all levels by

        Raises
        ------
        ValueError
            when the number of positions differs from the number of conditions
        """
        this = cls._withMeta(
            meta=meta, markerChannels=markerChannels, normalizeChannel=normalizeChannel
        )
        positions = list(allPositions)
        if len(positions) != len(this.conditions):
            raise ValueError("allData elements dont match number of conditions")

        # make table of nuclear values
        nTime = meta.nTime or 0
        for position in positions:
            cells = [position.cellData[ti] for ti in range(nTime)]
            this.nucLevel.append(
                [_subtractBackground(c.nucLevel, c.background) for c in cells]
            )
            if "cytLevel" in _presentFields(position.cellData):
                this.cytLevel.append(
                    [_subtractBackground(c.cytLevel, c.background) for c in cells]
                )
        this._normalize()
        return this

    @classmethod
    def _withMeta(
        cls,
        meta: Metadata,
        markerChannels: Sequence[int],
        normalizeChannel: int | None,
    ) -> cellStats:
        """Start the constructor routes: options and meta fields, area in cm^2."""
        this = cls()
        this.normalizeChannel = normalizeChannel
        # a plate layout grid in MATLAB's linear order, as conditions{fi}
        this.conditions = meta.conditionsLinear
        this.channelLabel = meta.channelLabel
        this.markerChannels = np.asarray(markerChannels, dtype=np.int64).ravel()

        # area in cm^2
        xSize, ySize, xres, yres = meta.xSize, meta.ySize, meta.xres, meta.yres
        if xSize is None or ySize is None or xres is None or yres is None:
            raise ValueError("meta needs xSize, ySize, xres and yres for the area")
        this.area = xSize * ySize * xres * yres / 10**8
        return this

    def _normalize(self) -> None:
        """Divide the nuclear levels by the normalizeChannel column (think DAPI)."""
        if self.normalizeChannel is not None:
            nc = self.normalizeChannel
            for row in self.nucLevel:
                for ti, levels in enumerate(row):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        row[ti] = levels / levels[:, nc : nc + 1]

    @classmethod
    def from_positions(
        cls,
        allPositions: Sequence[Position],
        meta: Metadata,
        markerChannels: Sequence[int],
        normalizeChannel: int | None = None,
    ) -> cellStats:
        """
        Combine the cells of the positions of each condition.

        source: constructor, ``isa(allPositions, 'Colony')`` and
        ``isa(allPositions, 'Position')`` routes

        Positions are grouped by well with meta.posPerCondition (or the loop4well
        order). Levels have the background subtracted. A Colony array also
        stores the radius per well and, in XY, the cell positions relative to the
        colony center with the cellData field Z appended where cellData has it.

        Parameters
        ----------
        allPositions : sequence of Position
            all positions, Colony objects for the Colony route
        meta : Metadata
            conditions, channelLabel, posPerCondition, loop4well, nTime and the
            image size and resolution for the area
        markerChannels : sequence of int
            0-based nucLevel columns
        normalizeChannel : int or None, optional
            0-based nucLevel column to divide all levels by
        """
        from imageanalysis.micropattern.Colony import Colony

        this = cls._withMeta(
            meta=meta, markerChannels=markerChannels, normalizeChannel=normalizeChannel
        )
        positions = list(allPositions)
        isColony = len(positions) > 0 and all(isinstance(p, Colony) for p in positions)
        nTime = meta.nTime or 0
        nWells = meta.nWells
        cytPresent = len(positions) > 0 and "cytLevel" in _presentFields(
            positions[0].cellData
        )
        # all the other properties
        propnames = (
            sorted(
                set(_presentFields(positions[0].cellData))
                - {"cytLevel", "nucLevel", "XY"}
            )
            if positions
            else []
        )

        # combine data from the same condition
        for wellnr in range(nWells):
            conditionPositions = _conditionPositions(meta=meta, wellnr=wellnr)
            if isColony:
                first = positions[conditionPositions[0]]
                assert isinstance(first, Colony)
                this.radiusPixel.append(first.radiusPixel)
                this.radiusMicron.append(first.radiusMicron)

            nucRow: list[NDArray[np.float64]] = []
            XYRow: list[NDArray[np.float64] | None] = []
            sampleRow: list[NDArray[np.int64]] = []
            cytRow: list[NDArray[np.float64]] = []
            for ti in range(nTime):
                nucLevels = []
                XYs = []
                samples = []
                for i in conditionPositions:
                    position = positions[i]
                    cell = position.cellData[ti]
                    nucLevels.append(
                        _subtractBackground(cell.nucLevel, cell.background)
                    )
                    if isColony:
                        assert isinstance(position, Colony)
                        XYs.append(_relativeXYZ(colony=position, cell=cell, ti=ti))
                    ncells = 0 if position.ncells is None else int(position.ncells[ti])
                    samples.append(np.full(ncells, i, dtype=np.int64))
                nucRow.append(_cat(nucLevels))
                XYRow.append(_cat(XYs) if isColony and XYs else None)
                sampleRow.append(np.concatenate(samples).astype(np.int64))
                if cytPresent:
                    cytRow.append(
                        _cat(
                            [
                                _subtractBackground(
                                    positions[i].cellData[ti].cytLevel,
                                    positions[i].cellData[ti].background,
                                )
                                for i in conditionPositions
                            ]
                        )
                    )
            this.nucLevel.append(nucRow)
            this.XY.append(XYRow)
            this.sample.append(sampleRow)
            if cytPresent:
                this.cytLevel.append(cytRow)

            otherRow: list[dict[str, Any]] = []
            for ti in range(nTime):
                otherRow.append(
                    {
                        name: _catField(
                            name,
                            [
                                _fieldValue(positions[i].cellData[ti], name)
                                for i in conditionPositions
                            ],
                        )
                        for name in propnames
                    }
                )
            this.othercelldata.append(otherRow)

        # optional normalization by some channel (think DAPI)
        this._normalize()
        return this

    def setLimits(self, tol: float | Sequence[float]) -> None:
        """
        Determine intensity limits for distributions and plots.

        source: method setLimits

        Per channel, over the nuclear (and cytoplasmic) levels of all conditions
        and times: ``lim`` from stretchlim with tol, its lower end raised to
        max(min, 0); ``scale`` = max - min and ``offset`` = min.

        Parameters
        ----------
        tol : float or sequence of float
            stretchlim saturation fractions
        """
        nucLevelAll = _cat(_linear(self.nucLevel))
        cytLevelAll = (
            _cat(_linear(self.cytLevel)) if self.cytLevel else np.zeros((0, 0))
        )
        self.lim = []
        scale = np.zeros(4, dtype=np.float64)
        offset = np.zeros(4, dtype=np.float64)
        for i in range(nucLevelAll.shape[1]):
            if cytLevelAll.size > 0:
                A = np.concatenate([nucLevelAll[:, i], cytLevelAll[:, i]])
            else:
                A = nucLevelAll[:, i]
            if A.size == 0:
                raise ValueError(f"no levels in channel {i}")
            # MATLAB's max and min skip NaN
            Amax = float(np.nanmax(A)) if not np.all(np.isnan(A)) else float("nan")
            Amin = float(np.nanmin(A)) if not np.all(np.isnan(A)) else float("nan")
            if i >= scale.size:
                # MATLAB grows scale and offset past 4 channels
                scale = np.pad(scale, (0, i + 1 - scale.size))
                offset = np.pad(offset, (0, i + 1 - offset.size))
            scale[i] = Amax - Amin
            offset[i] = Amin
            lim = stretchlim(mat2gray(A), tol) * (Amax - Amin) + Amin
            lim[0] = max(Amin, 0.0)
            self.lim.append(lim)
            if Amin < 0:
                warnings.warn(
                    f"{int(np.sum(A < 0))} out of {A.size} values below background found",
                    UserWarning,
                    stacklevel=2,
                )
        self.scale = scale
        self.offset = offset

    def makeHistograms(self, nBins: int, tolerance: float | Sequence[float]) -> None:
        """
        Make histograms of the levels per condition, channel and time.

        source: method makeHistograms

        Sets the limits with setLimits(tolerance), then counts with histc on
        nBins edges from lim[0] to lim[1]. Cytoplasmic histograms are made for a
        condition only if its cytLevel at the first time point is not empty.

        Parameters
        ----------
        nBins : int
            number of bin edges
        tolerance : float or sequence of float
            stretchlim saturation fractions
        """
        # set intensity limits
        self.setLimits(tol=tolerance)

        self.bins = [np.zeros(0) for _ in self.lim]
        counts: dict[tuple[int, ...], NDArray[np.float64]] = {}
        nConditions = len(self.nucLevel)
        nTime = len(self.nucLevel[0]) if self.nucLevel else 0
        for ti in range(nTime):
            for fi in range(nConditions):
                for channelIndex, lim in enumerate(self.lim):
                    self.bins[channelIndex] = linspace(lim[0], lim[1], nBins)
                    edges = self.bins[channelIndex]
                    counts[fi, channelIndex, 0, ti] = histc(
                        self.nucLevel[fi][ti][:, channelIndex], edges
                    )
                    # per time point (MATLAB checks this.cytLevel{fi}, the first
                    # time point)
                    if self.cytLevel and self.cytLevel[fi][ti].size > 0:
                        counts[fi, channelIndex, 1, ti] = histc(
                            self.cytLevel[fi][ti][:, channelIndex], edges
                        )
        self.histograms = _objectArray(counts)

    def exportCSV(self, meta: Metadata, dataDir: str | Path) -> None:
        """
        Write one CSV of levels, positions and sample per condition.

        source: method exportCSV

        Deviation: MATLAB writes to ``fullfile(dataDir, fname)`` with dataDir
        undefined in the method, so it always errors; here dataDir is an
        argument. Columns are nucLevel per channel, XY (Colony input) and the
        0-based sample, named by the first meta.channelLabel entries, X, Y and Z
        as present, and sample (MATLAB names them channelLabel, X, Y, sample
        whatever the columns, which errors unless the counts match).
        Files are named ``<condition>_<channelLabel[1:] joined>.csv``.

        Parameters
        ----------
        meta : Metadata
            conditions and channelLabel
        dataDir : str or pathlib.Path
            output directory
        """
        conditions = meta.conditionsLinear
        channelLabel = list(meta.channelLabel or [])
        nucLinear = _linear(self.nucLevel)
        XYLinear = _linear(self.XY)
        sampleLinear = _linear(self.sample)
        for condi, condition in enumerate(conditions):
            print(condition)
            columns = [nucLinear[condi]]
            if XYLinear[condi] is not None:
                columns.append(XYLinear[condi])
            columns.append(sampleLinear[condi].reshape(-1, 1).astype(np.float64))
            M = np.hstack(columns)
            nXY = 0 if XYLinear[condi] is None else XYLinear[condi].shape[1]
            names = [
                *channelLabel[: nucLinear[condi].shape[1]],
                *["X", "Y", "Z"][:nXY],
                "sample",
            ]
            fname = f"{condition}_{''.join(channelLabel[1:])}.csv"
            with (Path(dataDir) / fname).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(names)
                for row in M:
                    writer.writerow(
                        ["NaN" if np.isnan(v) else f"{v:.15g}" for v in row]
                    )

    def getThresholds(
        self,
        confidence: float = 0.95,
        conditions: Sequence[int] | None = None,
        whichthreshold: Sequence[int] | None = None,
        seed: int = 0,
    ) -> NDArray[np.float64]:
        """
        Determine a positive threshold per marker channel from Gaussian mixtures.

        source: method getThresholds

        Fits 1 to 6 component Gaussian mixtures to log(1 + X/mean(X)) of each
        marker channel, levels below background set to 0. For each k the
        threshold is the largest level with probability > 1 - confidence of
        belonging to the negative cluster: by default the cluster with the
        second highest mean (the lowest for k = 1). ``thresholds`` takes the
        smallest k whose BIC is within 10% of its range above the minimum.

        Deviation: MATLAB's fitgmdist is replaced by sklearn's GaussianMixture
        (full covariance, no regularization, 500 iterations, tolerance 1e-6, one
        start from the random generator with seed). Both start from random
        k-means++ seeds, so mixtures with more components than the data has
        modes can differ from MATLAB's; see D22 in docs/design.md.

        Parameters
        ----------
        confidence : float, optional
            default 0.95
        conditions : sequence of int or None, optional
            0-based linear indices into nucLevel (wells first); all by default
        whichthreshold : sequence of int or None, optional
            per channel, the 0-based rank by mean of the negative cluster
        seed : int, optional
            random state of the mixture initialization

        Returns
        -------
        numpy.ndarray
            thresholds per k (rows, k = 1..6) and channel (columns)
        """
        from sklearn.exceptions import ConvergenceWarning

        nucLinear = _linear(self.nucLevel)
        if conditions is None:
            conditions = range(len(nucLinear))
        whichthreshold = (
            None
            if whichthreshold is None or len(whichthreshold) == 0
            else whichthreshold
        )

        print("determining thresholds")
        tic = time.perf_counter()
        # fit Gaussian mixture model to each channel separately
        nMax = int(self.markerChannels.max()) + 1
        BIC = np.zeros((_KMAX, nMax), dtype=np.float64)
        thresh = np.zeros((_KMAX, nMax), dtype=np.float64)

        X = _cat([nucLinear[c] for c in conditions]).copy()
        print("setting vals below background to background")
        X[X < 0] = 0
        meanX = np.array([nanmean(X[:, ci]) for ci in range(X.shape[1])])
        nucInorm = np.log(1 + X / meanX)

        for k in range(1, _KMAX + 1):
            for ci in self.markerChannels:
                values = nucInorm[:, ci]
                # fitgmdist and cluster ignore rows with NaN
                valid = ~np.isnan(values)
                data = values[valid].reshape(-1, 1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    try:
                        model = _fitMixture(
                            data=data, k=k, covarianceType="full", seed=seed
                        )
                    except ValueError:
                        model = _fitMixture(
                            data=data, k=k, covarianceType="tied", seed=seed
                        )
                        warnings.warn(
                            "Ill-conditioned covariance created, use SharedCovariance",
                            UserWarning,
                            stacklevel=2,
                        )
                clusterProb = np.full((values.size, k), np.nan)
                clusterProb[valid] = model.predict_proba(data)
                clusterLabels = np.full(values.size, -1, dtype=np.int64)
                clusterLabels[valid] = np.argmax(clusterProb[valid], axis=1)
                BIC[k - 1, ci] = model.bic(data)

                meanvec = np.array(
                    [_mean(X[clusterLabels == clusti, ci]) for clusti in range(k)]
                )
                # the negative cluster label (one with the smaller mean); MATLAB's
                # sort is stable and puts NaN last
                clusteridx = np.argsort(meanvec, kind="stable")
                if whichthreshold is None and k > 1:
                    # by default only the highest mean cluster is positive
                    negcluster = clusteridx[-2]
                elif whichthreshold is not None and whichthreshold[ci] < k:
                    negcluster = clusteridx[whichthreshold[ci]]
                else:
                    negcluster = clusteridx[0]
                idx = clusterProb[:, negcluster] > 1 - confidence
                candidates = X[idx, ci]
                if candidates.size == 0 or np.all(np.isnan(candidates)):
                    raise ValueError(
                        f"no cell in the negative cluster of channel {ci} for k = {k}"
                    )
                thresh[k - 1, ci] = np.nanmax(candidates)

        with np.errstate(divide="ignore", invalid="ignore"):
            BICnorm = (BIC - BIC.min(axis=0)) / (BIC.max(axis=0) - BIC.min(axis=0))
        # this determines the smallest k for which the BIC is within 10% of its
        # minimum; MATLAB's min skips NaN and returns index 1 for all NaN
        scored = BICnorm * (BICnorm > 0.1)
        kvals = np.array(
            [
                0
                if np.all(np.isnan(scored[:, ci]))
                else int(np.nanargmin(scored[:, ci]))
                for ci in range(nMax)
            ],
            dtype=np.int64,
        )
        print("k : " + "  ".join(str(k + 1) for k in kvals))

        finalthresh = np.zeros(nMax, dtype=np.float64)
        for ci in self.markerChannels:
            finalthresh[ci] = thresh[kvals[ci], ci]
        self.thresholds = finalthresh
        print(f"Elapsed time is {time.perf_counter() - tic:.6f} seconds.")
        return thresh

    def makeClustersManual(self, *args: Any) -> None:
        """
        Draw clusters by hand on a scatter plot.

        source: method makeClustersManual

        Not ported: MATLAB marks it "OLD NEEDS REVISIONS" and draws the clusters
        with impoly.
        """
        raise NotImplementedError(
            "makeClustersManual (interactive impoly) is not ported"
        )

    def _clusterLevels(
        self,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.bool_],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """
        Marker levels of all conditions as makeClusters normalizes them.

        source: the first block of method makeClusters

        Returns
        -------
        condIdx : numpy.ndarray
            0-based condition of each cell
        nucInorm : numpy.ndarray
            cells x marker channels, (level - lim low) / the largest of that over the
            cells within lim high of the channel
        outliers : numpy.ndarray
            cells above lim high in any marker channel
        offset, scale : numpy.ndarray
            per marker channel, level = nucInorm * scale + offset
        """
        mc = self.markerChannels
        # combine nuclear values of all conditions: MATLAB's this.nucLevel{fi} for
        # fi = 1:numel(conditions), the first time point of each well
        nucLinear = _linear(self.nucLevel)[: len(self.conditions)]
        nucI = np.concatenate([n[:, mc] for n in nucLinear], axis=0)
        condIdx = np.concatenate(
            [np.full(n.shape[0], fi, dtype=np.int64) for fi, n in enumerate(nucLinear)]
        )
        # remove outliers and normalize the values; MATLAB overwrites outliers per
        # channel and leaves out only the last channel's (docs/issues.md)
        nucInorm = nucI.copy()
        outliers = np.zeros(nucI.shape[0], dtype=bool)
        offset = np.array([self.lim[c][0] for c in mc], dtype=np.float64)
        scale = np.zeros(mc.size, dtype=np.float64)
        for i, c in enumerate(mc):
            channelOutliers = nucI[:, i] > self.lim[c][1]
            outliers |= channelOutliers
            nucInorm[:, i] = nucInorm[:, i] - offset[i]
            scale[i] = np.nanmax(nucInorm[~channelOutliers, i])  # max skips NaN
            nucInorm[:, i] = nucInorm[:, i] / scale[i]
        return condIdx, nucInorm, outliers, offset, scale

    def makeClusters(
        self, k: int, regularizationVal: float, cutoff: float, seed: int = 0
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """
        Cluster the marker levels of all conditions with a Gaussian mixture.

        source: method makeClusters

        The marker levels of the cells within the intensity limits, normalized per
        channel (``_clusterLevels``), are fit with a k-component Gaussian mixture
        (full covariances, regularizationVal added to their diagonals). Every cell
        gets the component of highest posterior probability as its label, 1 to k;
        cells above an upper limit get 0. ``clusters`` holds per condition the
        labels, the probabilities and the mean and standard deviation of the levels
        of each cluster (cells with probability above cutoff).

        sklearn's GaussianMixture replaces fitgmdist (D22): both start EM from
        random k-means++ seeds, so the fit matches MATLAB's when the data has one
        solution with k components.

        Parameters
        ----------
        k : int
            number of clusters
        regularizationVal : float
            added to the diagonal of each covariance (MATLAB's RegularizationValue)
        cutoff : float
            probability a cell needs to count in a cluster
        seed : int, optional
            seed of the random start

        Returns
        -------
        clusterLabels : numpy.ndarray
            label of every cell, conditions concatenated
        nucInorm : numpy.ndarray
            normalized marker levels of every cell
        """
        from sklearn.mixture import GaussianMixture

        self.cutoff = cutoff
        self.nClusters = k
        condIdx, nucInorm, outliers, _, _ = self._clusterLevels()

        # fit Gaussian mixture model to all data; fitgmdist leaves out rows with NaN
        # and cluster gives them no label (here 0)
        valid = ~np.isnan(nucInorm).any(axis=1)
        self.clustermodel = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=regularizationVal,
            max_iter=100,
            tol=1e-10,
            init_params="k-means++",
            random_state=seed,
        ).fit(nucInorm[~outliers & valid])

        # cluster all
        clusterProb = np.full((nucInorm.shape[0], k), np.nan)
        clusterProb[valid] = self.clustermodel.predict_proba(nucInorm[valid])
        clusterLabels = np.zeros(nucInorm.shape[0], dtype=np.int64)
        clusterLabels[valid] = np.argmax(clusterProb[valid], axis=1) + 1
        clusterLabels[outliers] = 0

        # cluster every individual condition
        nucLinear = _linear(self.nucLevel)
        self.clusters = []
        for fi in range(len(self.conditions)):
            idx = condIdx == fi
            C: dict[str, Any] = {
                "clusterLabels": clusterLabels[idx],
                "clusterProb": clusterProb[idx, :],
                "mean": [],
                "std": [],
            }
            self.clusters.append(C)
            # add mean and std; column statistics also for a single cell (MATLAB
            # averages that cell's row, docs/issues.md)
            for clusterLabel in range(1, k + 1):
                levels = nucLinear[fi][
                    self.getClusterIdx(conditionIdx=fi, clusterLabel=clusterLabel)
                ]
                if levels.shape[0] == 0:
                    C["mean"].append(np.full(levels.shape[1], np.nan))
                    C["std"].append(np.full(levels.shape[1], np.nan))
                else:
                    C["mean"].append(levels.mean(axis=0))
                    C["std"].append(
                        levels.std(axis=0, ddof=1)
                        if levels.shape[0] > 1
                        else np.zeros(levels.shape[1])
                    )
        return clusterLabels, nucInorm

    def getClusterIdx(self, conditionIdx: int, clusterLabel: int) -> NDArray[np.bool_]:
        """
        Select the cells of a condition in a cluster with probability above cutoff.

        source: method getClusterIdx

        Parameters
        ----------
        conditionIdx : int
            0-based
        clusterLabel : int
            label as stored in clusters
        """
        C = self.clusters[conditionIdx]
        clusterIdx = np.asarray(C["clusterLabels"]).ravel() == clusterLabel
        goodIdx = np.max(np.asarray(C["clusterProb"]), axis=1) > (self.cutoff or 0.0)
        return clusterIdx & goodIdx

    def makeClusterHistograms(self) -> None:
        """
        Make histograms of the levels of each cluster per condition and channel.

        source: method makeClusterHistograms

        A histogram with fewer than 10 cells is set to zeros.
        """
        counts: dict[tuple[int, ...], NDArray[np.float64]] = {}
        nucLinear = _linear(self.nucLevel)
        for clusterLabel in range(1, (self.nClusters or 0) + 1):
            for fi in range(len(self.conditions)):
                clusterIdx = self.getClusterIdx(
                    conditionIdx=fi, clusterLabel=clusterLabel
                )
                for channelIndex in range(len(self.lim)):
                    n = histc(
                        nucLinear[fi][clusterIdx, channelIndex], self.bins[channelIndex]
                    )
                    if np.sum(n) < 10:
                        n = np.zeros(self.bins[channelIndex].size, dtype=np.float64)
                    counts[fi, channelIndex, clusterLabel - 1] = n
        self.clusterHistograms = _objectArray(counts)

    def printSummary(self) -> None:
        """
        Print mean (std) marker levels per condition, and cluster fractions.

        source: method printSummary

        MATLAB pads columns with strpad, whose source is not in the repository;
        here strings are padded on the right with spaces.
        """
        self._intensitySummary(clusterLabel=None)

        if not self.clusters:
            return
        for clusterLabel in range(1, (self.nClusters or 0) + 1):
            self._intensitySummary(clusterLabel=clusterLabel)

        width = 12
        conditionstr = [c.ljust(len(c) + 6) for c in self.conditions]
        t = " " * width + "".join(conditionstr)
        print(" ")
        print(t)
        print("-" * len(t))
        nucLinear = _linear(self.nucLevel)

        # cell numbers
        valstr = "".join(
            f"{nucLinear[fi].shape[0]}".ljust(len(conditionstr[fi]))
            for fi in range(len(self.conditions))
        )
        print("Ncells ".ljust(width) + valstr)

        # density
        valstr = "".join(
            _sprintfE(nucLinear[fi].shape[0] / (self.area or float("nan"))).ljust(
                len(conditionstr[fi])
            )
            for fi in range(len(self.conditions))
        )
        print("cells/cm^2".ljust(width) + valstr)

        # fractions in cluster
        for clusterLabel in range(1, (self.nClusters or 0) + 1):
            values = []
            for fi in range(len(self.conditions)):
                Nt = np.asarray(self.clusters[fi]["clusterLabels"]).shape[0]
                Nc = int(
                    np.sum(
                        self.getClusterIdx(conditionIdx=fi, clusterLabel=clusterLabel)
                    )
                )
                values.append(f"{Nc / Nt:.2f}".ljust(len(conditionstr[fi])))
            print(f"cluster {clusterLabel}".ljust(width) + "".join(values))

    def _intensitySummary(self, clusterLabel: int | None) -> None:
        """Print mean (std) per condition and marker channel (printSummary)."""
        width = 16
        N = max(len(c) for c in self.conditions) + 5
        channelLabel = self.channelLabel or []
        labels = "".join(channelLabel[c].ljust(width) for c in self.markerChannels)
        head = "" if clusterLabel is None else f"cluster {clusterLabel}"
        t = head.ljust(N) + labels
        print(" ")
        print(t)
        print("-" * len(t))
        nucLinear = _linear(self.nucLevel)
        for fj, condition in enumerate(self.conditions):
            levels = nucLinear[fj]
            if clusterLabel is None:
                idx = np.ones(levels.shape[0], dtype=np.bool_)
            else:
                idx = self.getClusterIdx(conditionIdx=fj, clusterLabel=clusterLabel)
            if np.sum(idx) < 10:
                idx = np.zeros_like(idx)
            valstr = ""
            for c in self.markerChannels:
                values = levels[idx, c]
                meanval = _mean(values)
                stdval = _std(values)
                valstr += f"{_fmt0(meanval)} ({_fmt0(stdval)})".ljust(width)
            print(condition.ljust(N) + valstr)

    def makeScatterPlot(
        self,
        conditionIdx: int,
        channelIdx: Sequence[int],
        showClusters: bool = False,
        cytoplasmic: Sequence[bool] = (False, False),
    ) -> None:
        """
        Scatter two channels of one condition on the current axes.

        source: method makeScatterPlot

        Parameters
        ----------
        conditionIdx : int
            0-based linear index into nucLevel
        channelIdx : sequence of int
            the x and y channel, 0-based
        showClusters : bool, optional
            color cells by cluster (needs clusters)
        cytoplasmic : sequence of bool, optional
            plot cytLevel instead of nucLevel, per axis
        """
        import matplotlib.pyplot as plt

        s = 50
        c1, c2 = channelIdx[0], channelIdx[1]
        channelLabel = self.channelLabel or []
        source1 = _linear(self.cytLevel if cytoplasmic[0] else self.nucLevel)
        source2 = _linear(self.cytLevel if cytoplasmic[1] else self.nucLevel)
        A = source1[conditionIdx][:, c1]
        B = source2[conditionIdx][:, c2]
        xlabelstr = channelLabel[c1] + (" cytoplasmic" if cytoplasmic[0] else "")
        ylabelstr = channelLabel[c2] + (" cytoplasmic" if cytoplasmic[1] else "")

        fig = plt.gcf()
        ax = plt.gca()
        if not showClusters:
            ax.scatter(A, B, s=s, marker=".")
            print("no clusters")
        else:
            cluster = self.clusters[conditionIdx]
            clusterLabels = np.asarray(cluster["clusterLabels"]).ravel()
            idx = np.max(np.asarray(cluster["clusterProb"]), axis=1) > (
                self.cutoff or 0.0
            )
            ax.scatter(A, B, s=s, marker=".", color=(0.6, 0.6, 0.6))
            scatterlegend = ["unassigned"]
            colors = _palette(self.nClusters or 1)
            for i in range(1, int(clusterLabels.max()) + 1):
                idxx = (clusterLabels == i) & idx
                ax.scatter(
                    A[idxx],
                    B[idxx],
                    s=s,
                    marker=".",
                    color=colors[(i - 1) % len(colors)],
                )
                scatterlegend.append(f"cluster {i}")
            ax.legend(scatterlegend)

        ax.set_xlabel(xlabelstr, fontsize=_FONT_SIZE, fontweight="bold")
        ax.set_ylabel(ylabelstr, fontsize=_FONT_SIZE, fontweight="bold")
        ax.set_title(
            f"{self.conditions[conditionIdx]} (corr {_corr2(A, B):.2g})",
            fontsize=_FONT_SIZE,
            fontweight="bold",
        )
        _styleAxes(fig=fig, ax=ax)

    def plotDistributionComparison(self, options: Mapping[str, Any]) -> None:
        """
        Plot the level distribution of one channel per condition on the current axes.

        source: method plotDistributionComparison

        Colors follow the lab's categorical palettes (12 colors, then tab20, then
        glasbey) instead of MATLAB's lines (up to 7) and hsv.

        Parameters
        ----------
        options : mapping
            - channelIndex: one channel, 0-based (required)
            - cumulative: plot the cumulative distribution, default False
            - clusterLabel: plot the histograms of one cluster
            - conditionIdx: 0-based conditions, default all
            - time: 0-based time point, default 0
            - titlestr: title, default the channel label
            - cytoplasmic: plot cytoplasmic levels, default False
        """
        import matplotlib.pyplot as plt

        if "channelIndex" not in options:
            raise ValueError("please specify options.channelIndex")
        channelIndices = np.atleast_1d(options["channelIndex"])
        if channelIndices.size > 1:
            raise ValueError("please specify only one channel in options.channelIndex")
        channelIndex = int(channelIndices[0])
        cumulative = bool(options.get("cumulative", False))
        clusterLabel = options.get("clusterLabel")
        if self.histograms is None:
            raise ValueError("run makeHistograms first")
        conditionIdx = list(
            options.get("conditionIdx", range(self.histograms.shape[0]))
        )
        ti = int(options.get("time", 0))

        if "titlestr" in options:
            titlestr = str(options["titlestr"])
        elif self.channelLabel:
            titlestr = self.channelLabel[channelIndex]
        else:
            titlestr = f"channel {channelIndex}"

        if not options.get("cytoplasmic", False):
            j = 0
        else:
            j = 1
            titlestr += " cytoplasmic"

        if clusterLabel is not None:
            if self.clusterHistograms is None:
                raise ValueError("run makeClusterHistograms first")
            columns = list(self.clusterHistograms[:, channelIndex, clusterLabel - 1])
            titlestr += f";  cluster {clusterLabel}"
        else:
            columns = [self.histograms[fi, channelIndex, j, ti] for fi in conditionIdx]
        nall = np.column_stack(columns).astype(np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            dist = nall / nall.sum(axis=0)
        if cumulative:
            dist = np.cumsum(dist, axis=0)

        nConditions = nall.shape[1]
        colors = _palette(nConditions)
        x, y = histForBarlikePlot(bins=self.bins[channelIndex], n=dist)

        fig = plt.gcf()
        ax = plt.gca()
        for i in range(nConditions):
            ax.plot(x, y[:, i], linewidth=2, color=colors[i])
        ax.set_title(titlestr, fontsize=_FONT_SIZE, fontweight="bold")
        ax.set_xlabel("Intensity", fontsize=_FONT_SIZE, fontweight="bold")
        ax.set_ylabel("Frequency", fontsize=_FONT_SIZE, fontweight="bold")
        _styleAxes(fig=fig, ax=ax)
        ax.set_xlim(*self.lim[channelIndex])
        legend = [self.conditions[fi] for fi in conditionIdx]
        if cumulative:
            ax.legend(legend, loc="lower right", fontsize=_FONT_SIZE / 2)
            ax.set_ylim(0, 1.05)
        else:
            ax.legend(legend, loc="upper right", fontsize=_FONT_SIZE / 2)

    def showClusters(self, channelIdx: Sequence[int]) -> None:
        """
        Draw each cluster's Gaussian as a one-standard-deviation ellipse.

        source: method showClusters

        Plots on the current axes, over a scatter plot of the two channels'
        levels (``makeScatterPlot``), with the cluster number at the mean. MATLAB
        marks the method unfinished: it draws the ellipses in the normalized
        coordinates of the fit and from the eigenvectors of the whole covariance.
        The port scales the mean and covariance back to levels and takes the 2 x 2
        block of the two channels (docs/issues.md).

        Parameters
        ----------
        channelIdx : sequence of int
            the x and y channel, 0-based; both must be marker channels
        """
        import matplotlib.pyplot as plt

        ax = plt.gca()
        fs = 15
        gmfit = self.clustermodel
        mc = list(self.markerChannels)
        pair = [mc.index(channelIdx[0]), mc.index(channelIdx[1])]
        _, _, _, offset, scale = self._clusterLevels()
        for i in range(self.nClusters or 0):
            mu = np.asarray(gmfit.means_[i], dtype=np.float64)[pair]
            Sigma = np.asarray(gmfit.covariances_[i], dtype=np.float64)[
                np.ix_(pair, pair)
            ]
            mu = mu * scale[pair] + offset[pair]
            Sigma = Sigma * np.outer(scale[pair], scale[pair])
            # covariance ellipse and cluster labels
            ax.text(mu[0], mu[1], str(i + 1), fontsize=fs, fontweight="bold")
            Xp, Yp = _clusterEllipse(mu=mu, Sigma=Sigma)
            ax.plot(Xp, Yp, linewidth=2, color="k")


def _clusterEllipse(
    mu: NDArray[np.float64], Sigma: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Ellipse of a 2-D Gaussian at one standard deviation, as showClusters draws it.

    The axes are the square roots of the eigenvalues of Sigma along its eigenvectors;
    100 points from angle 0 to 2 pi.
    """
    t = linspace(0, 2 * np.pi, 100)
    D, V = np.linalg.eigh(Sigma)  # ascending, as MATLAB's eig
    # major and minor axis length
    lmin, lmaj = np.sqrt(D[0]), np.sqrt(D[1])
    majV = V[:, 1]
    phi = np.arctan(majV[1] / majV[0])
    X = lmaj * np.cos(t)
    Y = lmin * np.sin(t)
    Xp = np.cos(phi) * X - np.sin(phi) * Y + mu[0]
    Yp = np.sin(phi) * X + np.cos(phi) * Y + mu[1]
    return Xp, Yp


def _fitMixture(
    data: NDArray[np.float64],
    k: int,
    covarianceType: Literal["full", "tied"],
    seed: int,
) -> Any:
    """Fit a mixture with the settings of getThresholds' fitgmdist call."""
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(
        n_components=k,
        covariance_type=covarianceType,
        reg_covar=0.0,
        max_iter=500,
        tol=1e-6,
        n_init=1,
        random_state=seed,
    ).fit(data)


def _conditionPositions(meta: Metadata, wellnr: int) -> list[int]:
    """0-based indices of the positions of well wellnr (0-based)."""
    posPerCondition = np.atleast_1d(np.asarray(meta.posPerCondition, dtype=np.float64))
    if meta.loop4well:
        # MATLAB's colon takes the first element of a vector posPerCondition
        half = posPerCondition[0] / 2
        w = wellnr + 1
        flipwell = 9 - w
        first = np.arange(half * (w - 1) + 1, half * w + 1e-9)
        second = np.arange(half * (flipwell - 1) + 1, half * flipwell + 1e-9)
        warnings.warn(
            "loop4well will not work for unequal number of positions per condition",
            UserWarning,
            stacklevel=3,
        )
        return [int(p) - 1 for p in np.concatenate([first, second])]
    start = int(meta.conditionStartPos[wellnr])
    # a scalar posPerCondition holds for every well; MATLAB indexes past it
    return list(
        range(
            start, start + int(posPerCondition[min(wellnr, posPerCondition.size - 1)])
        )
    )


def _presentFields(cellData: Sequence[CellData]) -> list[str]:
    """MATLAB's fieldnames of a cellData struct array: fields set at any time point."""
    from imageanalysis.general.Position import CellData

    names = [f.name for f in fields(CellData) if f.name != "extra"]
    present = [n for n in names if any(getattr(c, n) is not None for c in cellData)]
    extra = [n for c in cellData for n in c.extra]
    return list(dict.fromkeys([*present, *extra]))


def _fieldValue(cell: CellData, name: str) -> Any:
    """Return a cellData field from the dataclass or extra; None for MATLAB's []."""
    if name in cell.extra:
        return cell.extra[name]
    return getattr(cell, name, None)


def _subtractBackground(
    levels: NDArray[np.float64] | None, background: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    """MATLAB's level - background; [] minus a 1 x n row is 0 x n."""
    bg = np.zeros(0) if background is None else np.asarray(background, dtype=np.float64)
    if levels is None or levels.size == 0:
        return np.zeros((0, bg.size), dtype=np.float64)
    return np.asarray(levels, dtype=np.float64) - bg


def _relativeXYZ(colony: Any, cell: CellData, ti: int) -> NDArray[np.float64]:
    """
    XY relative to the colony center, with the cellData field Z appended if present.

    MATLAB appends Z without checking, which errors when extractData did not set it.
    """
    XY = np.asarray(cell.XY, dtype=np.float64).reshape(-1, 2)
    # 1-based, as MATLAB rounds the difference
    XYrel = (XY + 1) - (np.asarray(colony.center[ti], dtype=np.float64) + 1)
    if "Z" not in cell.extra:
        return XYrel
    Z = np.asarray(cell.extra["Z"], dtype=np.float64).reshape(XY.shape[0], -1)
    return np.hstack([XYrel, Z])


def _cat(arrays: Sequence[NDArray[Any] | None]) -> NDArray[np.float64]:
    """MATLAB's cat(1, ...) of 2-D arrays, skipping [] (None)."""
    parts = [np.asarray(a, dtype=np.float64) for a in arrays if a is not None]
    parts = [p.reshape(-1, 1) if p.ndim == 1 else p for p in parts]
    nonEmpty = [p for p in parts if p.size > 0]
    if nonEmpty:
        return np.concatenate(nonEmpty, axis=0)
    if parts:
        return np.zeros((0, max(p.shape[1] for p in parts)), dtype=np.float64)
    return np.zeros((0, 0), dtype=np.float64)


def _catField(name: str, values: Sequence[Any]) -> Any:
    """
    MATLAB's cat(1, ...) of one cellData field over positions.

    background is a row per position; other 1-D fields are columns. Per-cell pixel lists
    (MATLAB 1 x n cells) become one row per position and must have the same length, as
    cat requires. None for all [].
    """
    present = [v for v in values if v is not None]
    if not present:
        return None
    if isinstance(present[0], list):
        if len({len(v) for v in present}) > 1:
            raise ValueError(
                f"Dimensions of arrays being concatenated are not consistent ({name})."
            )
        return [list(v) for v in present]
    arrays = [np.asarray(v) for v in present]
    if name == "background":
        return np.vstack([a.reshape(1, -1) for a in arrays])
    return np.concatenate(arrays, axis=0)


def _linear(grid: Sequence[Sequence[Any]]) -> list[Any]:
    """MATLAB's linear (column-major) order of a [well][time] grid."""
    if not grid:
        return []
    return [grid[w][ti] for ti in range(len(grid[0])) for w in range(len(grid))]


def _objectArray(entries: Mapping[tuple[int, ...], Any]) -> NDArray[Any]:
    """Build a MATLAB cell grown by indexed assignment: None where nothing was set."""
    if not entries:
        return np.empty((0, 0), dtype=object)
    shape = tuple(
        max(key[d] for key in entries) + 1 for d in range(len(next(iter(entries))))
    )
    out = np.empty(shape, dtype=object)
    for key, value in entries.items():
        out[key] = value
    return out


def _mean(values: NDArray[Any]) -> float:
    """MATLAB's mean of a vector: NaN when empty."""
    values = np.asarray(values, dtype=np.float64).ravel()
    return float("nan") if values.size == 0 else matlabSum(values) / values.size


def _std(values: NDArray[Any]) -> float:
    """MATLAB's std of a vector (N - 1): 0 for one value, NaN when empty."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return float("nan")
    if values.size == 1:
        return 0.0
    mu = matlabSum(values) / values.size
    return float(np.sqrt(matlabSum(np.abs(values - mu) ** 2) / (values.size - 1)))


def _fmt0(value: float) -> str:
    """MATLAB's sprintf('%.0f'), which prints NaN as NaN."""
    return "NaN" if np.isnan(value) else f"{value:.0f}"


def _sprintfE(value: float) -> str:
    """MATLAB's sprintf('%.1e'): a two-digit exponent at least, NaN as NaN."""
    return "NaN" if np.isnan(value) else f"{value:.1e}"


def _corr2(A: NDArray[Any], B: NDArray[Any]) -> float:
    """MATLAB's corr2: Pearson correlation of two vectors."""
    a = np.asarray(A, dtype=np.float64) - np.mean(A)
    b = np.asarray(B, dtype=np.float64) - np.mean(B)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def _palette(n: int) -> list[Any]:
    """Categorical colors: MATLAB gem12, then tab20, then glasbey."""
    import matplotlib as mpl

    gem12 = orderedcolors(palettename="gem12")
    if n <= len(gem12):
        return [tuple(color) for color in gem12[:n]]
    if n <= 20:
        return [mpl.colormaps["tab20"](i) for i in range(n)]
    import glasbey

    return list(glasbey.create_palette(palette_size=n))


def _styleAxes(fig: Any, ax: Any) -> None:
    """MATLAB's white figure, 2-point bold axes at font size 20."""
    fig.set_facecolor("w")
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.tick_params(width=2, labelsize=_FONT_SIZE)
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontweight("bold")
