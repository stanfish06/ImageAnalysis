"""Signaling histories of tracked cells from the graph of tracking links."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..general.digraph import digraph

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..general.Position import Position


def graphSignalingHistories(
    P: Position, G: object, fields: Sequence[str], idxs: NDArray[Any]
) -> list[dict[str, NDArray[Any]]]:
    """
    Trace cells in the last frame back through the tracking graph.

    idxs gives the indices of cells in the final frame of the live data that
    were matched to cells in the fixed data; the order should be according to
    the order of the fixed cells (idxs[ii] = index of live cell matched to the
    ii-th fixed cell). This can also be used to remove any other cells for
    which we don't want signaling histories, like cells that are dividing in
    the last frame, or to only make histories for those cells for which
    tracking has been manually validated.

    Graph nodes are the cells of all time points in cellData order, so node k
    is row k of each cellData field concatenated over time.

    Parameters
    ----------
    P : Position
        live position
    G : digraph
        directed acyclic graph holding tracking links for the live data
    fields : sequence of str
        cellData fields to copy into the histories
    idxs : numpy.ndarray
        0-based indices of cells in the last frame

    Returns
    -------
    list of dict
        one history per entry of idxs: ``CellIdxs`` and ``Time`` (0-based,
        from the node table columns ``cellidx`` and ``frame``) and the rows of
        each field, first time point first

    Raises
    ------
    TypeError
        if G is not a digraph
    ValueError
        if a node has more than one predecessor
    """
    if not isinstance(G, digraph):
        raise TypeError("G must be a digraph; track the live data first")
    idxs = np.asarray(idxs, dtype=np.int64).ravel()
    n = idxs.size
    if n == 0:
        # no history (MATLAB's histories(n) = struct errors for n = 0)
        return []

    # get the IDs of nodes in the graph from indices of cells in the last frame
    ncells = 0 if P.ncells is None else int(P.ncells[-1])
    nodeIDs = np.arange(G.numnodes, dtype=np.int64)
    nodeIDs = nodeIDs[G.numnodes - ncells :]
    nodeIDs = nodeIDs[idxs]

    # concatenate cell data for each field into a single matrix across time points
    cellData: dict[str, NDArray[Any]] = {}
    for name in fields:
        values = [
            cell.extra[name] if name in cell.extra else getattr(cell, name)
            for cell in P.cellData
        ]
        present = [np.asarray(v) for v in values if v is not None]
        cellData[name] = np.concatenate(present, axis=0) if present else np.zeros(0)

    histories: list[dict[str, NDArray[Any]]] = []
    for ii in range(n):
        # iterate backwards through the graph to build the signaling history
        nodeID = int(nodeIDs[ii])
        cidxs = [nodeID]
        while True:
            prevID = G.predecessors(nodeID)
            if prevID.size == 0:
                break
            if prevID.size > 1:
                # MATLAB continues with a vector of nodes and errors in predecessors
                raise ValueError(f"node {nodeID} has more than one predecessor")
            nodeID = int(prevID[0])
            cidxs.append(nodeID)
        # reverse order
        order = np.asarray(cidxs[::-1], dtype=np.int64)
        # add info for these nodes to the signaling history
        history = {
            "CellIdxs": G.Nodes["cellidx"][order],
            "Time": G.Nodes["frame"][order],
        }
        for name in fields:
            history[name] = cellData[name][order]
        histories.append(history)
    return histories
