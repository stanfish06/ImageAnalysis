from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.lapjv import lapjv
from imageanalysis.general.shared import knnsearch, matlabSum
from imageanalysis.sixi.computeLabelOverlap import computeLabelOverlap

if TYPE_CHECKING:
    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.sixi.makeNucCytMasks import NucCytMasks

# candidate neighbours per nucleus in the next slice
_K_NEIGHBOURS = 3


def _labelImage(
    cells: list[NDArray[np.int64]], shape: tuple[int, int]
) -> NDArray[np.float64]:
    """Label image with cell k (0-based) as k + 1."""
    mask = np.zeros(shape[0] * shape[1])
    for jj, cell in enumerate(cells):
        mask[cell] = jj + 1
    return mask.reshape(shape, order="F")


def linkMasksInZ(
    allmasks: list[NucCytMasks], meta: Metadata, opts: dict[str, Any]
) -> tuple[
    list[dict[str, NDArray[np.int64]]],
    dict[str, NDArray[np.float64]],
    list[NDArray[np.int64]],
]:
    """
    Link the 2-D nuclear masks of the z slices of a stack into 3-D cells.

    Nuclei in adjacent slices are linked by a linear assignment on the ratio of
    the smaller area to the overlap (a link costs more than ``1/IoU`` is
    rejected), or with ``opts['onlyIoU']`` by the largest intersection over union
    as cellpose's stitch3D does. Chains longer than ``maxZsize`` are split at the
    largest second difference of their areas; chains shorter than ``minZsize``
    are dropped. Each cell takes its data from the slice of its largest nuclear
    area.

    ``allmasks[z].cytmask`` is read from its first foreground slice; MATLAB indexes
    the cell array linearly, which picks another cell's mask when the masks were
    made with several foreground slices. MATLAB fails without cytoplasmic masks; the
    port leaves them empty.

    Parameters
    ----------
    allmasks : list of NucCytMasks
        masks per z slice, from ``makeNucCytMasks``
    meta : Metadata
        'xres', 'zres', 'xSize', 'ySize'
    opts : dict
        'IoU': overlap threshold; 'maxZsize', 'minZsize' (1): nucleus height limits
        in microns; 'maxCentroidDistance': in microns; 'cytoMode' ('singleSlice' or
        '3D'); 'onlyIoU' (False); 'min3DPixelsize' (0): smallest 3-D object kept;
        'suppressOutput' (False)

    Returns
    -------
    masks : list of dict
        per cell 'nucmask' and 'cytmask': 0-based column-major indices into the
        ySize x xSize x nz stack
    cellData : dict
        per cell 'XY' (0-based), 'nucArea', 'nucVolume', 'nucZ' (0-based slice of
        the largest area), 'Z' (0-based centroid in z) and the ``nucstats`` fields
    chain : list of numpy.ndarray
        per cell its (z slice, cell index, nuclear area) rows, 0-based
    """
    opts = dict(opts)
    opts.setdefault("minZsize", 1)
    # read out cytoplasmic levels from one z slice or from the whole 3D mask
    cytoMode = opts.get("cytoMode", "singleSlice")
    if cytoMode == "singleSlice":
        print("reading cytoplasmic levels from a single z slice")
    else:
        print("using 3D cytoplasmic masks")
    suppressOutput = opts.get("suppressOutput", False)
    # cellpose's stitch3D algorithm is applied if this is set
    doOnlyIoU = opts.get("onlyIoU", False)
    # remove 3D objects smaller than this when the 3D masks are created
    min3Dsize = opts.get("min3DPixelsize", 0)

    if (
        meta.zres is None
        or meta.xres is None
        or meta.xSize is None
        or meta.ySize is None
    ):
        raise ValueError("meta needs xres, zres, xSize and ySize")
    IoU = opts["IoU"]
    # convert microns to pixels or frames for other options
    maxZslices = max(math.floor(opts["maxZsize"] / meta.zres), 1)
    minZslices = math.floor(opts["minZsize"] / meta.zres)
    maxCentroidDistance = opts["maxCentroidDistance"] / meta.xres

    # match nuclei between frames
    nz = len(allmasks)
    # first non-empty slice; nei = non-empty index
    nonEmpty = [z for z, masks in enumerate(allmasks) if masks.nucmask]
    if not nonEmpty:
        raise ValueError("no nuclei in any z slice")
    nei = nonEmpty[0]

    if not suppressOutput:
        print(f"Max z slices = {maxZslices} slices = {maxZslices * meta.zres:g} um")
        print(f"Min z slices = {minZslices} slices = {minZslices * meta.zres:g} um")
        print(
            f"max centroid distance = {maxCentroidDistance * meta.xres:g} um = "
            f"{maxCentroidDistance:g} pixels"
        )
        print(f"First non-empty z index = {nei}")

    # chains of linked nuclear masks: rows of [z slice, cell index, nuclear area]
    chain: list[NDArray[np.int64]] = [
        np.array([[nei, jj, cell.size]], dtype=np.int64)
        for jj, cell in enumerate(allmasks[nei].nucmask)
    ]
    # for each slice, the chain to which each cell is assigned; in the first slice
    # each cell starts its own chain
    cidxs: list[NDArray[np.int64]] = [np.zeros(0, dtype=np.int64)] * nz
    cidxs[nei] = np.arange(len(chain), dtype=np.int64)

    # do the assignment as a linear assignment problem between adjacent z slices
    # with costs based on how closely objects overlap
    for ii in range(nei, nz - 1):
        cells1, cells2 = allmasks[ii].nucmask, allmasks[ii + 1].nucmask
        nc1, nc2 = len(cells1), len(cells2)
        # don't try to link if one or both frames have no cells
        if nc1 > 0 and nc2 > 0:
            if doOnlyIoU:
                shape = (meta.ySize, meta.xSize)
                overlap = computeLabelOverlap(
                    _labelImage(cells1, shape), _labelImage(cells2, shape)
                )
                areas1 = np.array([c.size for c in cells1], dtype=np.float64)[:, None]
                areas2 = np.array([c.size for c in cells2], dtype=np.float64)[None, :]
                IoU_mat = overlap / (areas1 + areas2 - overlap)
                IoU_mat[IoU_mat < IoU] = 0
                IoU_mat[IoU_mat < IoU_mat.max(axis=0)] = 0
                target_indices = IoU_mat.argmax(axis=1).astype(np.int64)
                target_indices[IoU_mat.max(axis=1) == 0] = -1
                # -1 for cells no cell links to, 0 or more otherwise
                source_indices = np.full(nc2, -1, dtype=np.int64)
                for jj in target_indices:
                    if jj >= 0:
                        source_indices[jj] += 1
            else:
                k = min(nc1, nc2, _K_NEIGHBOURS)
                A11 = np.full((nc1, nc2), np.inf)
                # overlap cost for a few candidates per nucleus, both ways
                XY1, XY2 = allmasks[ii].XY, allmasks[ii + 1].XY
                Idx, D = knnsearch(XY1, XY2, K=k)
                for jj in range(nc2):
                    for ki in range(k):
                        ll = Idx[jj, ki]
                        if D[jj, ki] < maxCentroidDistance:
                            A11[ll, jj] = _overlapCost(cells1[ll], cells2[jj])
                Idx, D = knnsearch(XY2, XY1, K=k)
                for jj in range(nc1):
                    for ki in range(k):
                        ll = Idx[jj, ki]
                        if D[jj, ki] < maxCentroidDistance:
                            A11[jj, ll] = _overlapCost(cells1[jj], cells2[ll])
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
                tidx = target_indices[jj]
                cidx = cidxs[ii][jj]
                if tidx >= 0:
                    row = np.array([[ii + 1, tidx, cells2[tidx].size]], dtype=np.int64)
                    chain[cidx] = np.vstack([chain[cidx], row])
                    C[tidx] = cidx
            # nuclei in slice ii+1 without a link start new chains
            for tidx in np.flatnonzero(source_indices < 0):
                chain.append(
                    np.array([[ii + 1, tidx, cells2[tidx].size]], dtype=np.int64)
                )
                C[tidx] = len(chain) - 1
            cidxs[ii + 1] = C
        else:
            # every cell in slice ii+1 gets a new chain
            cidxs[ii + 1] = np.arange(len(chain), len(chain) + nc2, dtype=np.int64)
            for jj in range(nc2):
                chain.append(np.array([[ii + 1, jj, cells2[jj].size]], dtype=np.int64))

    # split chains with more than maxZslices components
    long = [i for i, c in enumerate(chain) if c.shape[0] > maxZslices]
    while long:
        for i in long:
            areas = chain[i][:, 2].astype(np.float64)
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

    # one set of data per cell, from the slice of its largest nuclear area
    nCells = len(chain)
    m, n = meta.ySize, meta.xSize
    fields = list(allmasks[nei].nucstats[0]) if allmasks[nei].nucstats else []
    cellData: dict[str, NDArray[np.float64]] = {
        "XY": np.full((nCells, 2), np.nan),
        "nucArea": np.full(nCells, np.nan),
        "nucVolume": np.full(nCells, np.nan),
        "nucZ": np.full(nCells, np.nan),  # z slice of largest nuclear area
        "Z": np.full(nCells, np.nan),  # centroid in z
    }
    for name in fields:
        cellData[name] = np.full(nCells, np.nan)
    masks: list[dict[str, NDArray[np.int64]]] = []
    cellsKeep = np.ones(nCells, dtype=np.bool_)
    for jj, cellinfo in enumerate(chain):
        # linear indices of the voxels of the cell in 3D
        pixelindices = [allmasks[z].nucmask[ci] + z * m * n for z, ci, _ in cellinfo]
        pixelindicesArr = np.concatenate(pixelindices)
        if pixelindicesArr.size < min3Dsize:
            cellsKeep[jj] = False
            masks.append({})
            continue
        # centroid in z, in MATLAB's 1-based slices so the division rounds the same
        npixels = np.array([p.size for p in pixelindices], dtype=np.float64)
        cellData["Z"][jj] = (
            matlabSum(npixels * (cellinfo[:, 0] + 1)) / matlabSum(npixels) - 1
        )
        cellData["nucVolume"][jj] = matlabSum(npixels)

        # slice and cell index of the largest nuclear area
        I = int(np.argmax(cellinfo[:, 2]))
        zi, ci = int(cellinfo[I, 0]), int(cellinfo[I, 1])
        cytmask = np.zeros(0, dtype=np.int64)
        if allmasks[zi].cytmask:
            if cytoMode == "singleSlice":
                cytmask = allmasks[zi].cytmask[0][ci] + zi * m * n
            elif cytoMode == "3D":
                cytmask = np.concatenate(
                    [allmasks[z].cytmask[0][c] + z * m * n for z, c, _ in cellinfo]
                )
            else:
                raise ValueError("invalid cytoMode option")
        masks.append({"nucmask": pixelindicesArr, "cytmask": cytmask})
        cellData["nucZ"][jj] = zi
        cellData["nucArea"][jj] = cellinfo[I, 2]
        for name in fields:
            cellData[name][jj] = allmasks[zi].nucstats[ci][name]
        cellData["XY"][jj] = allmasks[zi].XY[ci]
    # remove small 3D objects from masks and cellData
    masks = [mk for mk, keep in zip(masks, cellsKeep, strict=True) if keep]
    cellData = {name: value[cellsKeep] for name, value in cellData.items()}
    chain = [c for c, keep in zip(chain, cellsKeep, strict=True) if keep]
    return masks, cellData, chain


def _overlapCost(list1: NDArray[np.int64], list2: NDArray[np.int64]) -> float:
    """Smaller area over the overlap; Inf without overlap."""
    shared = np.intersect1d(list1, list2).size
    smaller = min(list1.size, list2.size)
    return smaller / shared if shared else math.inf
