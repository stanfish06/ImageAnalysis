"""
Yi Cao, Cranfield University, 2010-2013, from the C++ code of Roy Jonker, 1996.

Python port of imageanalysis/external/lapjv/lapjv.m
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabSum


def lapjv(
    costMat: NDArray[Any], resolution: float | None = None
) -> tuple[
    NDArray[np.int64],
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Solve the linear assignment problem with the Jonker-Volgenant algorithm.

    source: lapjv.m

    Follows MATLAB step by step, including its tie handling, so the assignment is
    the one MATLAB picks when several have the same cost. Costs that differ by no
    more than ``resolution`` count as equal in the augmenting row reduction; the
    default is ``eps(min(1e16, max(costMat)))``, which is 2 for a matrix holding Inf.
    NaN and Inf costs are replaced by a cost above any finite assignment.

    Parameters
    ----------
    costMat : numpy.ndarray
        cost of assigning column j to row i
    resolution : float, optional
        smallest cost difference that counts

    Returns
    -------
    rowsol : numpy.ndarray
        0-based column assigned to each row; for a matrix with more rows than
        columns, the row assigned to each column
    cost : float
        total cost, Inf when the assignment needs a replaced Inf
    v, u : numpy.ndarray
        dual variables of the columns and rows
    costMat : numpy.ndarray
        reduced cost matrix
    """
    costMat = np.array(costMat, dtype=np.float64)
    if resolution is None:
        maxcost = min(1e16, float(np.nanmax(costMat)))
        # eps(x) is the spacing above |x|
        resolution = float(np.spacing(abs(maxcost)))
    # Prepare working data
    rdim, cdim = costMat.shape
    M = float(np.nanmin(costMat))
    swapf = rdim > cdim
    if swapf:
        costMat = costMat.T
        rdim, cdim = costMat.shape
    dim = cdim
    costMat = np.vstack([costMat, 2 * M + np.zeros((cdim - rdim, cdim))])
    costMat[np.isnan(costMat)] = np.inf
    finite = costMat[costMat < np.inf]
    maxcost = float(finite.max()) * dim + 1 if finite.size else np.inf
    costMat[costMat == np.inf] = maxcost
    v = np.zeros(dim)  # dual variables, column reduction numbers
    rowsol = np.full(dim, -1, dtype=np.int64)  # column assigned to row in solution
    colsol = np.full(dim, -1, dtype=np.int64)  # row assigned to column in solution

    numfree = 0
    free = np.zeros(dim, dtype=np.int64)  # list of unassigned rows
    matches = np.zeros(
        dim, dtype=np.int64
    )  # counts how many times a row could be assigned
    # The Initialization Phase
    # column reduction
    for j in range(dim - 1, -1, -1):  # reverse order gives better results
        # find minimum cost over rows
        imin = int(np.argmin(costMat[:, j]))
        v[j] = costMat[imin, j]
        if not matches[imin]:
            # init assignment if minimum row assigned for first time
            rowsol[imin] = j
            colsol[j] = imin
        elif v[j] < v[rowsol[imin]]:
            j1 = rowsol[imin]
            rowsol[imin] = j
            colsol[j] = imin
            colsol[j1] = -1
        else:
            colsol[j] = -1  # row already assigned, column not assigned
        matches[imin] += 1

    # Reduction transfer from unassigned to assigned rows
    for i in range(dim):
        if not matches[i]:  # fill list of unassigned 'free' rows
            free[numfree] = i
            numfree += 1
        elif matches[i] == 1:  # transfer reduction from rows that are assigned once
            j1 = rowsol[i]
            x = costMat[i] - v
            x[j1] = maxcost
            v[j1] = v[j1] - x.min()

    # Augmenting reduction of unassigned rows
    loopcnt = 0
    while loopcnt < 2:
        loopcnt += 1
        # scan all free rows; in some cases, a free row may be replaced with another
        # one to be scanned next
        k = 0
        prvnumfree = numfree
        numfree = 0  # start list of rows still free after augmenting row reduction
        while k < prvnumfree:
            i = int(free[k])
            k += 1
            # find minimum and second minimum reduced cost over columns
            x = costMat[i] - v
            j1 = int(np.argmin(x))
            umin = x[j1]
            x[j1] = maxcost
            j2 = int(np.argmin(x))
            usubmin = x[j2]
            i0 = colsol[j1]
            if usubmin - umin > resolution:
                # change the reduction of the minimum column to increase the minimum
                # reduced cost in the row to the subminimum
                v[j1] = v[j1] - (usubmin - umin)
            elif i0 >= 0:  # minimum and subminimum equal, minimum column j1 assigned
                # swap columns j1 and j2, as j2 may be unassigned
                j1 = j2
                i0 = colsol[j2]
            # reassign i to j1, possibly de-assigning an i0
            rowsol[i] = j1
            colsol[j1] = i
            if i0 >= 0:  # minimum column j1 assigned earlier
                if usubmin - umin > resolution:
                    # put in current k, and go back to that k; continue augmenting
                    # path i - j1 with i0
                    k -= 1
                    free[k] = i0
                else:
                    # no further augmenting reduction possible; store i0 in list of
                    # free rows for next phase
                    free[numfree] = i0
                    numfree += 1

    # Augmentation Phase: augment solution for each free row
    for f in range(numfree):
        freerow = int(free[f])  # start row of augmenting path
        # Dijkstra shortest path algorithm; runs until unassigned column added to
        # shortest path tree
        d = costMat[freerow] - v
        pred = np.full(dim, freerow, dtype=np.int64)
        collist = np.arange(dim, dtype=np.int64)
        low = 0  # columns in 0...low-1 are ready, now none
        up = 0  # columns in low...up-1 are to be scanned for current minimum, now none
        # columns in up...dim-1 are to be considered later to find new minimum
        last = 0
        minh = 0.0
        endofpath = -1
        unassignedfound = False
        while not unassignedfound:
            if up == low:  # no more columns to be scanned for current minimum
                last = low  # MATLAB's last + 1: ready columns plus the next one
                # scan columns for up...dim-1 to find all indices for which new
                # minimum occurs; store these indices between low...up-1
                minh = d[collist[up]]
                up += 1
                for k in range(up, dim):
                    j = collist[k]
                    h = d[j]
                    if h <= minh:
                        if h < minh:
                            up = low
                            minh = h
                        # new index with same minimum, put on index up, extend list
                        collist[k] = collist[up]
                        collist[up] = j
                        up += 1
                # check if any of the minimum columns happens to be unassigned; if
                # so, we have an augmenting path right away
                for k in range(low, up):
                    if colsol[collist[k]] < 0:
                        endofpath = int(collist[k])
                        unassignedfound = True
                        break
            if not unassignedfound:
                # update 'distances' between freerow and all unscanned columns, via
                # next scanned column
                j1 = int(collist[low])
                low += 1
                i = int(colsol[j1])
                x = costMat[i] - v
                h = x[j1] - minh
                xh = x - h
                ks = np.arange(up, dim)
                js = collist[ks]
                vf = (xh < d)[js]
                vj = js[vf]
                vk = ks[vf]
                pred[vj] = i
                v2 = xh[vj]
                d[vj] = v2
                vf = v2 == minh  # new column found at same minimum value
                j2 = vj[vf]
                k2 = vk[vf]
                cf = colsol[j2] < 0
                if cf.any():  # unassigned, shortest augmenting path is complete
                    i2 = int(np.argmax(cf))
                    endofpath = int(j2[i2])
                    unassignedfound = True
                else:
                    i2 = cf.size
                # add to list to be scanned right away
                for kk in range(i2):
                    collist[k2[kk]] = collist[up]
                    collist[up] = j2[kk]
                    up += 1
        # update column prices
        j1s = collist[: last + 1]
        v[j1s] = v[j1s] + d[j1s] - minh
        # reset row and column assignments along the alternating path
        while True:
            i = int(pred[endofpath])
            colsol[endofpath] = i
            j1 = endofpath
            endofpath = int(rowsol[i])
            rowsol[i] = j1
            if i == freerow:
                break
    rowsol = rowsol[:rdim]
    u = costMat[np.arange(rdim), rowsol] - v[rowsol]
    v = v[:cdim]
    # MATLAB's summation order: numpy's pairwise sum differs by 1 ulp
    cost = matlabSum(u) + matlabSum(v[rowsol])
    costMat = costMat[:rdim, :cdim] - u[:, None] - v[None, :]
    if swapf:
        costMat = costMat.T
        u, v = v, u
    if cost > maxcost:
        cost = np.inf
    return rowsol, cost, v, u, costMat
