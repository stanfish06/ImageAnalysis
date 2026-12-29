"""Link cells at the end of live imaging to cells in the fixed images."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

# factor by which difference in area contributes to weight
_AREA_WEIGHT = 1.5
# buffer so costs at the edge are less dramatically low
_EDGE_BUFFER = 50
# weights to adjust the cost for disappearance and appearance
_WD = 3
_WB = 3


def livefixedlinker(
    source_info: NDArray[Any],
    target_info: NDArray[Any],
    imsize: NDArray[Any] | tuple[int, ...],
    max_distance: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64], float]:
    """
    Assign each source point to a target point or to nothing.

    The linker constructs a cost function for assigning each point in the
    source set to a point in the target set, or to nothing, and solves the
    linear assignment problem. Linking costs are squared distances weighted
    by the relative difference in area; links longer than max_distance are
    forbidden. Disappearance and appearance cost less near the image edges.

    Coordinates are 0-based; the edge costs are computed on MATLAB's 1-based
    coordinates so they match. MATLAB solves with ``lapjv``, the port with
    ``scipy.optimize.linear_sum_assignment`` (D24 in docs/design.md).

    The distance to the edges compares x with the number of columns and y with the
    number of rows. MATLAB compares x with imsize(1) (rows) and y with imsize(2), and
    the appearance cost takes the y distance from the target's x coordinate.

    Parameters
    ----------
    source_info, target_info : numpy.ndarray
        n x 4 columns x, y, area, intensity of each point in the source and
        target frames; intensity is unused
    imsize : array-like
        image size (rows, columns)
    max_distance : float
        maximum linking distance in pixels

    Returns
    -------
    target_indices : numpy.ndarray
        0-based target linked to each source point, -1 for none
    source_indices : numpy.ndarray
        0-based source linked to each target point, -1 for none
    total_cost : float
        cost of the assignment

    Raises
    ------
    ValueError
        if no link is shorter than max_distance and a point needs the
        alternative cost; MATLAB then deletes elements of the cost vector and
        builds a wrong or inconsistent cost matrix
    """
    source_info = np.asarray(source_info, dtype=np.float64)
    target_info = np.asarray(target_info, dtype=np.float64)
    # MATLAB 1-based pixel coordinates for the edge costs
    source = source_info[:, 0:2] + 1
    target = target_info[:, 0:2] + 1
    source_a = source_info[:, 2]
    target_a = target_info[:, 2]
    size = np.asarray(imsize, dtype=np.float64).ravel()

    n_source_points = source.shape[0]
    n_target_points = target.shape[0]

    # build distance matrix: squared distance times relative difference in area
    square_dist = np.sum(
        (target[np.newaxis, :, :] - source[:, np.newaxis, :]) ** 2, axis=2
    )
    diff_a = (
        2
        * np.abs(target_a[np.newaxis, :] - source_a[:, np.newaxis])
        / (target_a[np.newaxis, :] + source_a[:, np.newaxis])
    )
    A1 = square_dist * (1 + _AREA_WEIGHT * diff_a)

    # deal with maximal linking distance: mark these links so that they can
    # never generate a link
    A1[max_distance * max_distance < A1] = np.inf

    # alternative cost ~110% of maximum cell-cell linking cost
    linking_costs = A1[~np.isinf(A1)]
    thresh = 1.1 * float(np.max(linking_costs)) if linking_costs.size else None

    def alternative(tempcost: float) -> float:
        if tempcost <= max_distance**2:
            return tempcost
        if thresh is None:
            raise ValueError(
                "no link is shorter than max_distance; MATLAB builds an invalid "
                "cost matrix here"
            )
        return thresh

    # weight for disappearance of each source point from distance to the edges
    ds = np.full(n_source_points, np.inf)
    for i in range(n_source_points):
        dx = min(source[i, 0], size[1] - source[i, 0]) + _EDGE_BUFFER
        dy = min(source[i, 1], size[0] - source[i, 1]) + _EDGE_BUFFER
        ds[i] = alternative(_WD * (dx * dy / (dx + dy)) ** 2)

    # weight for appearance of each target point from distance to the edges
    bs = np.full(n_target_points, np.inf)
    for i in range(n_target_points):
        dx = min(target[i, 0], size[1] - target[i, 0]) + _EDGE_BUFFER
        dy = min(target[i, 1], size[0] - target[i, 1]) + _EDGE_BUFFER
        bs[i] = alternative(_WB * (dx * dy / (dx + dy)) ** 2)

    A2 = np.full((n_source_points, n_source_points), np.inf)
    np.fill_diagonal(A2, ds)
    A3 = np.full((n_target_points, n_target_points), np.inf)
    np.fill_diagonal(A3, bs)
    A4 = A1.T
    CM = np.block([[A1, A2], [A3, A4]])

    # optimal assignment; every row and column of CM has a finite entry on the
    # diagonal blocks, so one exists
    rows, CM_indices = linear_sum_assignment(CM)
    total_cost = float(CM[rows, CM_indices].sum())

    target_indices = CM_indices[:n_source_points].astype(np.int64)
    source_indices = (
        CM_indices[n_source_points : n_source_points + n_target_points]
        - n_target_points
    ).astype(np.int64)

    target_indices[target_indices >= n_target_points] = -1
    source_indices[source_indices < 0] = -1
    return target_indices, source_indices, total_cost
