"""Python port of imageanalysis/approximateconvexdecomposition/separate_fused.m."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.approximateconvexdecomposition.correctContours import correctContours
from imageanalysis.approximateconvexdecomposition.geometry import pointsAreCollinear
from imageanalysis.approximateconvexdecomposition.make_cuts_v2 import (
    Component,
    make_cuts_v2,
)
from imageanalysis.general.shared import bwboundaries, colon, matlabRound, polyarea

# MATLAB errors when the decomposition loop runs longer
_MAX_REPS = 10000
# holes with this many boundary points or fewer are ignored
_MIN_HOLE_POINTS = 5


def _usable(b: NDArray[np.float64]) -> bool:
    """More than three unique vertices, not all collinear."""
    return np.unique(b, axis=0).shape[0] > 3 and not pointsAreCollinear(b)


def separate_fused(
    seg: NDArray[Any], tau1: float, tau2: float, opts: dict[str, Any] | None = None
) -> NDArray[np.bool_]:
    """
    Split fused objects of a segmentation by approximate convex decomposition.

    source: separate_fused.m

    Each object boundary (holes included) is cut repeatedly with ``make_cuts_v2``
    until no cut meets the concavity thresholds; the cuts are then drawn into the
    segmentation as background lines three pixels wide.

    Objects nested in holes are treated as holes of the enclosing object, as in
    MATLAB. MATLAB's parameter-tuning diagnostics and plots (``opts.flag``,
    ``opts.diagnostics``) are not ported.

    Parameters
    ----------
    seg : numpy.ndarray
        2-D binary segmentation
    tau1 : float
        relative concavity threshold (dimensionless)
    tau2 : float
        absolute concavity threshold (pixels)
    opts : dict, optional
        'suppressOutput' (False): do not print the number of cuts;
        'useMinArea' (False) and 'minArea': skip objects of smaller polygon area;
        'ignoreholes' (False): cut objects as if they had no holes;
        'tau3': passed to ``make_cuts_v2``

    Returns
    -------
    numpy.ndarray
        segmentation with the cuts set to background
    """
    opts = dict(opts or {})
    opts.setdefault("suppressOutput", False)
    # option to ignore objects under a given area
    opts.setdefault("useMinArea", False)
    if opts["useMinArea"] and "minArea" not in opts:
        opts["useMinArea"] = False
        print("No minimum area specified, no minimum area threshold will be applied")
    if opts["useMinArea"] and not opts["suppressOutput"]:
        print(f"Ignoring objects of area less than {opts['minArea']:g}")
    # option to ignore holes in objects
    opts.setdefault("ignoreholes", False)

    seg = np.asarray(seg) != 0
    # get boundaries and dependencies from the image; MATLAB's 1-based coordinates,
    # so the geometry rounds as in MATLAB
    B0, _, _, A = bwboundaries(seg)
    B = [b.astype(np.float64) + 1 for b in B0]
    n = len(B)
    bad = np.zeros(n, dtype=np.bool_)
    # simplify boundary contours and prevent self-intersections
    for bi in range(n):
        if _usable(B[bi]):
            B[bi] = correctContours(B[bi])
        else:
            bad[bi] = True
    good = ~bad
    # holes are objects nested inside of other objects
    holes = np.flatnonzero(A.sum(axis=1) > 0)
    # parents (cells) are boundaries that are not children of other objects
    parents = np.setdiff1d(np.arange(n), holes)
    bad = bad[parents]

    # each cell: its boundary and the boundaries of its holes
    cells: list[Component] = []
    for parent in parents:
        if opts["ignoreholes"]:
            cells.append((B[parent], []))
        else:
            hidxs = np.flatnonzero((A[:, parent] > 0) & good)
            cells.append((B[parent], [B[h] for h in hidxs]))
    # empty: make_cuts_v2 computes the values
    concavecell: list[NDArray[np.float64]] = [np.zeros(0) for _ in cells]
    curvecell: list[NDArray[np.float64]] = [np.zeros(0) for _ in cells]
    veccell: list[NDArray[np.float64]] = [np.zeros((0, 2)) for _ in cells]

    allcuts: list[NDArray[np.float64]] = []
    count = 1
    reps = 0
    criterion = True
    while criterion:
        reps += 1
        newcells: list[Component] = []
        newconcave: list[NDArray[np.float64]] = []
        newcurve: list[NDArray[np.float64]] = []
        newvec: list[NDArray[np.float64]] = []
        for bi, (b, children) in enumerate(cells):
            # get rid of holes with only a few points
            children = [c for c in children if c.shape[0] > _MIN_HOLE_POINTS]
            # only cut objects with three or more unique, non-collinear vertices
            test = not bad[bi] if count == 1 else _usable(b)
            if opts["useMinArea"] and polyarea(b[:, 0], b[:, 1]) < opts["minArea"]:
                test = False
            if test:
                components, cut, concaves, curves, vecs, _ = make_cuts_v2(
                    coords=b,
                    holes=children,
                    concave=concavecell[bi],
                    curve=curvecell[bi],
                    vecs=veccell[bi],
                    tau1=tau1,
                    tau2=tau2,
                    opts=opts,
                )
                if len(components) == 2:
                    # cut was made
                    newcells += components
                    newconcave += concaves
                    newcurve += curves
                    newvec += vecs
                allcuts.append(cut)
        if reps > _MAX_REPS:
            raise RuntimeError("why is the while loop not terminating")
        count += 1
        if newcells:
            cells = newcells
            concavecell = list(newconcave)
            curvecell = list(newcurve)
            veccell = list(newvec)
        else:
            criterion = False

    # apply the cuts by changing pixels along those line segments from white to black
    cutArray = np.vstack(allcuts) if allcuts else np.zeros((0, 2))
    newseg = seg.copy()
    nRows, nCols = seg.shape
    for li in range(cutArray.shape[0] // 2):
        (X0, Y0), (X1, Y1) = cutArray[2 * li], cutArray[2 * li + 1]
        # two more lines, offset by one pixel across the main direction of the cut
        if X1 - X0 > Y1 - Y0:
            xs = np.array([[X0, X1], [X0, X1], [X0, X1]])
            ys = np.array([[Y0, Y1], [Y0 + 1, Y1 + 1], [Y0 - 1, Y1 - 1]])
        else:
            xs = np.array([[X0, X1], [X0 + 1, X1 + 1], [X0 - 1, X1 - 1]])
            ys = np.array([[Y0, Y1], [Y0, Y1], [Y0, Y1]])
        xs = np.minimum(np.maximum(xs, 1), nRows)
        ys = np.minimum(np.maximum(ys, 1), nCols)
        for idx in range(3):
            length = math.sqrt(
                (xs[idx, 1] - xs[idx, 0]) ** 2 + (ys[idx, 1] - ys[idx, 0]) ** 2
            )
            steps = float(matlabRound(np.array(length)))
            # MATLAB's 1/0 is Inf, and 0:Inf:1 is 0
            ns = colon(0.0, 1 / steps if steps else math.inf, 1.0)
            xn = matlabRound(xs[idx, 0] + (xs[idx, 1] - xs[idx, 0]) * ns).astype(
                np.int64
            )
            yn = matlabRound(ys[idx, 0] + (ys[idx, 1] - ys[idx, 0]) * ns).astype(
                np.int64
            )
            # 1-based subscripts
            newseg[xn - 1, yn - 1] = False

    if not opts["suppressOutput"]:
        print(f"Number of cuts = {cutArray.shape[0] // 2}")
    return newseg
