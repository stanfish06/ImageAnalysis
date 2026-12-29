from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray


def correctContours(coords: NDArray[Any]) -> NDArray[np.float64]:
    """
    Separate the repeated points of a closed contour.

    source: correctContours.m

    Resolves self-intersecting and overlapping contours: each visit of a repeated
    point moves half a pixel towards the middle of its incoming and outgoing
    neighbours, rotated by half the angle between neighbouring visits. Repeats are
    handled in the order in which they occur. Works for contours from
    ``bwboundaries``, not necessarily for modified contours.

    MATLAB plots the contour and pauses when a moved point is NaN; the port warns
    and puts each such point back where it was (MATLAB puts all of them on the
    last repeated point).

    Parameters
    ----------
    coords : numpy.ndarray
        closed contour, n x 2, the first point repeated at the end

    Returns
    -------
    numpy.ndarray
        open contour, (n - 1) x 2
    """
    coords = np.asarray(coords, dtype=np.float64)[:-1]
    npoints = coords.shape[0]
    # next point of each point
    after = np.r_[1:npoints, 0]
    # unique rows in order of first occurrence; ic maps each point to its row
    _, ia, ic = np.unique(coords, axis=0, return_index=True, return_inverse=True)
    ic = ic.ravel()
    # repeated points are the ones in the original array but not the unique one
    repeats = np.setdiff1d(np.arange(npoints), ia)
    newcoords = coords.copy()
    badidx = np.zeros(npoints, dtype=np.bool_)
    for repeat in repeats:
        # indices of repeated points
        idxs = np.flatnonzero(ic == ic[repeat])
        # coordinates of the repeated point
        xy = coords[idxs[0]]
        nidxs = idxs.size
        # points before and after each visit
        bf = coords[(idxs - 1) % npoints]
        af = coords[after[idxs]]
        us = np.zeros((nidxs, 2))
        for ti in range(nidxs):
            prev = af[nidxs - 1] if ti == 0 else af[ti - 1]
            us[ti] = (bf[ti] + prev) / 2 - xy
            if _norm(us[ti]) == 0:
                us[ti] = bf[ti] - xy
            us[ti] = 0.5 * us[ti] / _norm(us[ti])
        for ti in range(nidxs):
            nxt = us[0] if ti == nidxs - 1 else us[ti + 1]
            # MATLAB's acos of the dot product of the half-length vectors
            theta = math.acos(float(us[ti, 0] * nxt[0] + us[ti, 1] * nxt[1])) / 2
            c, s = math.cos(theta), math.sin(theta)
            # [cos sin; -sin cos] * us'
            newcoords[idxs[ti]] = xy + np.array(
                [c * us[ti, 0] + s * us[ti, 1], -s * us[ti, 0] + c * us[ti, 1]]
            )
            if np.isnan(newcoords[idxs[ti]]).any():
                warnings.warn("why are there nans", UserWarning, stacklevel=2)
                badidx[idxs[ti]] = True
                newcoords[idxs[ti]] = xy
    return newcoords


def _norm(v: NDArray[np.float64]) -> float:
    """Euclidean norm of a 2-vector."""
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1]))
