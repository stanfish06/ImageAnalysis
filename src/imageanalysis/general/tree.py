"""
Tree of tracks, the methods of the vendored MATLAB ``tree`` class that Position uses.

Jean-Yves Tinevez <tinevez@pasteur.fr> March 2012

Python port of HeemskerkLab/external/matlab-tree-master/@tree/tree.m
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class tree:
    """
    A tree whose nodes store any data; each node has one parent.

    Nodes are accessed by index, the order of addition. Indices are 0-based:
    the root is node 0 and its parent is -1 (MATLAB: node 1, parent 0). Only
    the methods ``Position.makeTimeTraces`` and its tests need are ported.

    Attributes
    ----------
    Node : list
        data at each node; the root holds None unless set (MATLAB ``{ [] }``)
    Parent : numpy.ndarray
        index of the parent of each node, -1 for the root
    """

    Node: list[Any] = field(default_factory=lambda: [None])
    Parent: NDArray[np.int64] = field(
        default_factory=lambda: np.array([-1], dtype=np.int64)
    )

    def addnode(self, parent: int, data: Any) -> int:
        """
        Attach a new node with content data to a parent node.

        MATLAB returns the modified tree; this modifies the tree in place.

        Parameters
        ----------
        parent : int
            index of the parent node; -1 replaces the whole tree by a root
            holding data
        data : Any
            node content

        Returns
        -------
        int
            index of the new node
        """
        if parent < -1 or parent >= self.Parent.size:
            raise ValueError(f"Cannot add to unknown parent with index {parent}.")
        if parent == -1:
            # replace the whole tree by overriding the root
            self.Node = [data]
            self.Parent = np.array([-1], dtype=np.int64)
            return 0
        self.Node.append(data)
        self.Parent = np.append(self.Parent, np.int64(parent))
        return len(self.Node) - 1

    def findleaves(self) -> NDArray[np.int64]:
        """
        Return the indices of all the leaves of the tree, ascending.

        source: method findleaves
        """
        # all IDs minus those marked as parent, as setdiff does
        return np.setdiff1d(
            np.arange(self.Parent.size, dtype=np.int64), self.Parent
        ).astype(np.int64)

    def get(self, ID: int) -> Any:
        """
        Return the content of node ID.

        source: method get
        """
        return self.Node[ID]

    def getparent(self, ID: int) -> int:
        """
        Return the index of the parent of node ID, -1 for the root.

        source: method getparent
        """
        if not 0 <= ID < self.Parent.size:
            raise ValueError(f"No node with ID {ID}.")
        return int(self.Parent[ID])

    def nnodes(self) -> int:
        """
        Return the number of nodes in the tree.

        source: method nnodes
        """
        return self.Parent.size
