from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.lapjv import lapjv
from imageanalysis.general.Position import CellData
from imageanalysis.general.shared import knnsearch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from imageanalysis.general.Metadata import Metadata

# candidate neighbours per nucleus in the next slice
_K_NEIGHBOURS = 3
# per-slice fields that are not carried over per cell
_SKIPPED = ("PixelIdxList", "background")
# CellData fields of one column, stored 1-D
_VECTOR_FIELDS = (
    "cytMaskArea",
    "nucArea",
    "nucOrientation",
    "nucMajorAxis",
    "nucMinorAxis",
    "nucCircularity",
    "nucZ",
)


def _argmax(values: NDArray[np.float64]) -> int:
    """First maximum ignoring NaN, as MATLAB's ``max``; the first entry if all NaN."""
    values = np.where(np.isnan(values), -np.inf, values)
    return int(np.argmax(values))


def _overlapCost(list1: NDArray[np.int64], list2: NDArray[np.int64]) -> float:
    """Smaller area over the overlap; Inf without overlap."""
    shared = np.intersect1d(list1, list2).size
    smaller = min(list1.size, list2.size)
    return smaller / shared if shared else math.inf


def _columns(values: Any, nRows: int) -> NDArray[Any]:
    """Return a per-cell field as an nRows x k array."""
    return np.asarray(values).reshape(nRows, -1)


def combineZsegmentation(
    cellData: list[dict[str, Any]], meta: Metadata, opts: Mapping[str, Any]
) -> tuple[CellData, list[NDArray[np.float64]]]:
    """
    Merge the per-slice cell data of a z stack into one entry per nucleus.

    source: combineZsegmentation.m

    Nuclei in adjacent slices are linked by a linear assignment (lapjv) on the
    ratio of the smaller area to the overlap, for the 3 nearest centroids within
    ``maxCentroidDistance`` (micron) both ways; a link costing more than ``1/IoU``
    is rejected. Chains longer than ``maxZsize`` (micron) are split at the largest
    second difference of their areas; chains shorter than ``minZsize`` are
    dropped. Each cell takes its data from the slice where its nuclear-channel
    level is highest. With ``Zmethod`` 'old' each channel's nuclear level is its
    maximum over the slices; with 'new' each channel's nuclear and cytoplasmic
    levels and N:C ratio come from the slice where that channel's nuclear level is
    highest.

    Parameters
    ----------
    cellData : list of dict
        per z slice: 'cytMaskArea', 'cytLevel', 'NCratio', 'XY' (0-based), 'nucArea',
        'nucOrientation', 'nucMajorAxis', 'nucMinorAxis', 'nucCircularity',
        'PixelIdxList' (0-based column-major), 'nucLevel', 'nucZ' (0-based) and
        'background'; arrays have one row per cell
    meta : Metadata
        nZslices, nucChannel, xres and zres
    opts : mapping
        IoU, maxZsize, maxCentroidDistance; optional minZsize (default 1) and
        Zmethod (default 'useNuclearMarker')

    Returns
    -------
    tuple
        CellData with one row per cell (nucZ 0-based, background the mean over the
        slices), and the chains: per cell an array of rows [z slice, cell index,
        nuclear marker level, nuclear area] with 0-based z and cell index
    """
    Zmethod = opts.get("Zmethod", "useNuclearMarker")
    minZsize = opts.get("minZsize", 1)
    if Zmethod != "useNuclearMarker":
        warnings.warn(
            "z option: using maximum nuclear intensity separately in each channel\\n"
            " change if not using dragonfly water objective",
            UserWarning,
            stacklevel=2,
        )
    # IoU = intersection over union threshold (sort of)
    IoU = opts["IoU"]
    zres, xres = float(meta.zres or 0), float(meta.xres or 0)
    # convert microns to pixels or frames for other options
    maxZslices = max(math.floor(opts["maxZsize"] / zres), 1)
    minZslices = math.floor(minZsize / zres)
    print(f"Max z slices = {maxZslices} slices = {maxZslices * zres:g} um")
    print(f"Min z slices = {minZslices} slices = {minZslices * zres:g} um")
    maxCentroidDistance = opts["maxCentroidDistance"] / xres
    print(
        f"max centroid distance = {maxCentroidDistance * xres:g} um = "
        f"{maxCentroidDistance:g} pixels"
    )

    # match nuclei between frames
    nucChannel = meta.nucChannel or 0
    nz = meta.nZslices or 0
    nRows = [np.asarray(cellData[zi]["XY"]).reshape(-1, 2).shape[0] for zi in range(nz)]

    # first non-empty slice; nei = non-empty index (0-based)
    nonEmpty = [zi for zi in range(nz) if nRows[zi] > 0]
    if not nonEmpty:
        # MATLAB errors indexing cellData with an empty index
        raise ValueError("no z slice has cells")
    nei = nonEmpty[0]
    print(f"First non-empty z index = {nei}")

    def _row(zi: int, ci: int) -> NDArray[np.float64]:
        """[z slice, cell index, nuclear marker level, nuclear area]."""
        nucLevel = cellData[zi]["nucLevel"][ci, nucChannel]
        nucArea = np.asarray(cellData[zi]["nucArea"]).ravel()[ci]
        return np.array([[zi, ci, nucLevel, nucArea]], dtype=np.float64)

    # chains of linked nuclear masks; the first non-empty slice starts one per cell
    chain = [_row(nei, jj) for jj in range(nRows[nei])]
    # per slice, the chain each cell is assigned to
    cidxs: list[NDArray[np.int64]] = [np.zeros(0, dtype=np.int64)] * nz
    cidxs[nei] = np.arange(nRows[nei], dtype=np.int64)

    # linear assignment between adjacent z slices, with costs from the overlap
    for ii in range(nei, nz - 1):
        nc1, nc2 = nRows[ii], nRows[ii + 1]
        # don't try to link if one or both frames have no cells
        if nc1 > 0 and nc2 > 0:
            XY1 = np.asarray(cellData[ii]["XY"], dtype=np.float64)
            XY2 = np.asarray(cellData[ii + 1]["XY"], dtype=np.float64)
            lists1 = cellData[ii]["PixelIdxList"]
            lists2 = cellData[ii + 1]["PixelIdxList"]
            k = min(nc1, nc2, _K_NEIGHBOURS)
            A11 = np.full((nc1, nc2), np.inf)
            # overlap for a few candidates per nucleus, both ways
            Idx, D = knnsearch(XY1, XY2, K=k)
            for jj in range(nc2):
                for ki in range(k):
                    ll = int(Idx[jj, ki])
                    if D[jj, ki] < maxCentroidDistance:
                        A11[ll, jj] = _overlapCost(lists1[ll], lists2[jj])
            Idx, D = knnsearch(XY2, XY1, K=k)
            for jj in range(nc1):
                for ki in range(k):
                    ll = int(Idx[jj, ki])
                    if D[jj, ki] < maxCentroidDistance:
                        A11[jj, ll] = _overlapCost(lists1[jj], lists2[ll])
            # alternative costs to reject links using the IoU threshold
            A12 = np.full((nc1, nc1), np.inf)
            np.fill_diagonal(A12, 1 / IoU)
            A21 = np.full((nc2, nc2), np.inf)
            np.fill_diagonal(A21, 1 / IoU)
            CM = np.block([[A11, A12], [A21, A11.T]])
            CM_indices = lapjv(CM)[0]
            # link rejection is denoted by index -1
            target_indices = CM_indices[:nc1].copy()
            target_indices[target_indices >= nc2] = -1
            source_indices = CM_indices[nc1 : nc1 + nc2] - nc2
            source_indices[source_indices < 0] = -1

            # cells in slice ii+1 assigned to a cell in slice ii join its chain
            C = np.full(nc2, -1, dtype=np.int64)
            for jj in range(nc1):
                tidx = int(target_indices[jj])
                cidx = int(cidxs[ii][jj])
                if tidx >= 0:
                    chain[cidx] = np.vstack([chain[cidx], _row(ii + 1, tidx)])
                    C[tidx] = cidx
            # nuclei in slice ii+1 without a link start new chains
            for tidx in np.flatnonzero(source_indices < 0):
                chain.append(_row(ii + 1, int(tidx)))
                C[tidx] = len(chain) - 1
            cidxs[ii + 1] = C
        else:
            # every cell in slice ii+1 gets a new chain
            cidxs[ii + 1] = np.arange(len(chain), len(chain) + nc2, dtype=np.int64)
            chain.extend(_row(ii + 1, jj) for jj in range(nc2))

    # split chains with more than maxZslices components
    long = [i for i, c in enumerate(chain) if c.shape[0] > maxZslices]
    while long:
        for i in long:
            areas = chain[i][:, 3]
            areaDiffs = areas[1:] - areas[:-1]
            secondDiffs = np.zeros(areas.size)
            secondDiffs[1:-1] = areaDiffs[1:] - areaDiffs[:-1]
            secondDiffs[[0, -1]] = secondDiffs.min() - 1
            Idx = int(np.argmax(secondDiffs))
            chain.append(chain[i][Idx + 1 :])
            chain[i] = chain[i][: Idx + 1]
        long = [i for i, c in enumerate(chain) if c.shape[0] > maxZslices]
    # filter out chains with less than minZslices components
    chain = [c for c in chain if c.shape[0] >= minZslices]

    # one set of data per cell, from the slice where its nucleus is brightest in
    # the nuclear channel
    nCells = len(chain)
    fields = [f for f in cellData[nei] if f not in _SKIPPED]
    newCellData = {
        f: np.zeros((nCells, _columns(cellData[nei][f], nRows[nei]).shape[1]))
        for f in fields
    }
    for jj, cellinfo in enumerate(chain):
        I = _argmax(cellinfo[:, 2])  # row of cellinfo with highest nuclear level
        zi, ci = int(cellinfo[I, 0]), int(cellinfo[I, 1])
        for f in fields:
            # per-slice arrays can have more rows than nuclei (cytoplasm labels)
            values = np.asarray(cellData[zi][f])
            newCellData[f][jj, :] = values.reshape(values.shape[0], -1)[ci, :]
        newCellData["nucZ"][jj] = zi

        if Zmethod != "useNuclearMarker":
            # nuclear level in each channel and z slice of this cell
            rows = [(int(z), int(c)) for z, c in cellinfo[:, :2]]
            nucLevel = np.array([cellData[z]["nucLevel"][c, :] for z, c in rows])
            cytLevel = np.array([cellData[z]["cytLevel"][c, :] for z, c in rows])
            NCratio = np.array([cellData[z]["NCratio"][c, :] for z, c in rows])
            Imax = [_argmax(nucLevel[:, chan]) for chan in range(nucLevel.shape[1])]
            for chan in range(nucLevel.shape[1]):
                if Zmethod == "old":
                    # the maximum nuclear intensity across z slices
                    newCellData["nucLevel"][jj, chan] = nucLevel[Imax[chan], chan]
                elif Zmethod == "new":
                    # the levels in the slice where this channel's nuclear
                    # intensity is highest
                    newCellData["nucLevel"][jj, chan] = nucLevel[Imax[chan], chan]
                    newCellData["cytLevel"][jj, chan] = cytLevel[Imax[chan], chan]
                    newCellData["NCratio"][jj, chan] = NCratio[Imax[chan], chan]

    background = np.array(
        [np.asarray(cellData[zi]["background"], dtype=np.float64) for zi in range(nz)]
    )
    data = CellData(background=background.mean(axis=0))
    for f, values in newCellData.items():
        value: NDArray[Any] = values.ravel() if f in _VECTOR_FIELDS else values
        if f == "nucZ":
            value = value.astype(np.int64)
        if f != "extra" and hasattr(data, f):
            setattr(data, f, value)
        else:
            data.extra[f] = value
    return data, chain
