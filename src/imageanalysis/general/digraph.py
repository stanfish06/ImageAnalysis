"""
Directed graph of cell links, the parts of MATLAB's ``digraph`` that tracking code uses.

Replaces MATLAB's builtin ``digraph`` class for ``Position.G``, the graph
``live/graphTracking`` builds: one node per cell per time point, with the node table
columns ``frame`` and ``cellidx``, and an edge from each cell to its match in the next
frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Mapping

# node table columns that hold MATLAB indices (shifted at the .mat boundary)
INDEX_NODE_COLUMNS = ("frame", "cellidx")


@dataclass
class digraph:
    """
    Directed graph with node and edge tables.

    source: MATLAB builtin ``digraph``

    Node indices are 0-based. Edges are sorted by source node, then target
    node, as MATLAB keeps ``G.Edges``. Only the methods the port uses exist.

    Attributes
    ----------
    numnodes : int
        number of nodes
    EndNodes : numpy.ndarray
        m x 2 source and target node of each edge, 0-based
    Nodes : dict
        node table: column name -> array with one row per node; ``frame``
        and ``cellidx`` are 0-based
    Edges : dict
        edge table columns other than ``EndNodes`` (``Weight``, ``Cost``),
        one row per edge in ``EndNodes`` order
    """

    numnodes: int = 0
    EndNodes: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int64)
    )
    Nodes: dict[str, NDArray[Any]] = field(default_factory=dict)
    Edges: dict[str, NDArray[Any]] = field(default_factory=dict)

    @classmethod
    def from_edges(
        cls,
        s: NDArray[Any],
        t: NDArray[Any],
        numnodes: int,
        Nodes: Mapping[str, NDArray[Any]] | None = None,
        Edges: Mapping[str, NDArray[Any]] | None = None,
    ) -> digraph:
        """
        Build a graph from source and target node lists.

        source: ``digraph(s, t, ...)`` followed by assignments to ``G.Nodes``

        Parameters
        ----------
        s, t : numpy.ndarray
            0-based source and target node of each edge
        numnodes : int
            number of nodes
        Nodes : mapping, optional
            node table columns, one row per node
        Edges : mapping, optional
            edge table columns, one row per edge in the order of s and t

        Raises
        ------
        ValueError
            for a node index outside 0..numnodes-1
        """
        source = np.asarray(s, dtype=np.int64).ravel()
        target = np.asarray(t, dtype=np.int64).ravel()
        if source.size != target.size:
            raise ValueError("s and t must have the same number of elements.")
        for nodes in (source, target):
            if nodes.size and (nodes.min() < 0 or nodes.max() >= numnodes):
                raise ValueError("Node index out of range.")
        # MATLAB sorts edges by source, then target
        order = np.lexsort((target, source))
        return cls(
            numnodes=numnodes,
            EndNodes=np.column_stack([source[order], target[order]]),
            Nodes={name: np.asarray(v) for name, v in (Nodes or {}).items()},
            Edges={name: np.asarray(v)[order] for name, v in (Edges or {}).items()},
        )

    def numedges(self) -> int:
        """
        Return the number of edges.

        source: method numedges
        """
        return int(self.EndNodes.shape[0])

    def predecessors(self, nodeID: int) -> NDArray[np.int64]:
        """
        Return the nodes with an edge into nodeID, ascending.

        source: method predecessors

        Parameters
        ----------
        nodeID : int
            0-based node index

        Raises
        ------
        ValueError
            for a node index outside the graph
        """
        if not 0 <= nodeID < self.numnodes:
            raise ValueError("Node index out of range.")
        return np.sort(self.EndNodes[self.EndNodes[:, 1] == nodeID, 0])
