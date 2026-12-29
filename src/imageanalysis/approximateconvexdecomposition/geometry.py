from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def orientation(p: NDArray[Any], q: NDArray[Any], r: NDArray[Any]) -> int:
    """
    Orientation of an ordered triplet of points.

    source: orientation.m

    Returns
    -------
    int
        1 clockwise, 2 counterclockwise, 0 collinear
    """
    test = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if test > 0:
        return 1
    if test < 0:
        return 2
    return 0


def onSegment(p: NDArray[Any], q: NDArray[Any], r: NDArray[Any]) -> bool:
    """
    For three collinear points, whether q lies between p and r.

    source: onSegment.m
    """
    return bool(
        min(p[0], r[0]) <= q[0] <= max(p[0], r[0])
        and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])
    )


def doIntersect(
    p1: NDArray[Any], q1: NDArray[Any], p2: NDArray[Any], q2: NDArray[Any]
) -> bool:
    """
    Whether the line segments p1-q1 and p2-q2 intersect.

    source: doIntersect.m
    """
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and onSegment(p1, p2, q1):
        return True
    if o2 == 0 and onSegment(p1, q2, q1):
        return True
    if o3 == 0 and onSegment(p2, p1, q2):
        return True
    return o4 == 0 and onSegment(p2, q1, q2)


def pointsAreCollinear(xy: NDArray[Any]) -> bool:
    """
    Whether the rows of an n x 2 array of points are collinear.

    source: pointsAreCollinear.m (John D'Errico, MATLAB Answers, 6 January 2019):
    ``rank(xy(2:end,:) - xy(1,:)) == 1``

    The rank uses MATLAB's tolerance ``max(size(A)) * eps(max(s))``.
    """
    A = np.asarray(xy, dtype=np.float64)
    A = A[1:] - A[0]
    if A.size == 0:
        return False
    s = np.linalg.svd(A, compute_uv=False)
    tol = max(A.shape) * np.spacing(s.max())
    return int(np.count_nonzero(s > tol)) == 1
