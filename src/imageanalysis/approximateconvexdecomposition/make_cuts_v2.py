from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from imageanalysis.approximateconvexdecomposition.geometry import (
    doIntersect,
    orientation,
)
from imageanalysis.general.shared import convhull, inpolygon

# default of opts.tau3: if both cut points exceed this (large) absolute concavity, cut
_TAU3 = 20
# MATLAB errors out of these loops
_MAX_SREPS = 1000
_MAX_CUTREPS = 100

Contour = NDArray[np.float64]
Component = tuple[Contour, list[Contour]]


def _norm(v: NDArray[np.float64]) -> float:
    """Euclidean norm of a 2-vector."""
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1]))


def _dot(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Dot product of two 2-vectors, summed in MATLAB's order."""
    return float(a[0] * b[0] + a[1] * b[1])


def _argmax(x: NDArray[np.float64]) -> int:
    """MATLAB ``[~, i] = max(x)``: first maximum, NaN ignored, 0 when all are NaN."""
    if np.isnan(x).all():
        return 0
    return int(np.nanargmax(x))


def _neighbours(p: int, n: int) -> tuple[int, int, int, int]:
    """
    Points one and two before and after point p of a closed contour of n points.

    MATLAB skips the first point when wrapping past the end and the second-to-last when
    wrapping past the start (bwboundaries contours repeat their first point at the end);
    kept as is.
    """
    if p == n - 1:
        after1, after2 = 1, 2
    elif p == n - 2:
        after1, after2 = n - 1, 1
    else:
        after1, after2 = p + 1, p + 2
    if p == 0:
        before1, before2 = n - 2, n - 3
    elif p == 1:
        before1, before2 = 0, n - 2
    else:
        before1, before2 = p - 1, p - 2
    return before1, before2, after1, after2


def _unit(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return v / _norm(v)


def _acos(x: float) -> float:
    """Acos with arguments rounded past +-1 clipped (MATLAB returns complex there)."""
    if math.isnan(x):
        return math.nan
    return math.acos(min(1.0, max(-1.0, x)))


def _initial(
    values: NDArray[np.float64], shape: tuple[int, ...]
) -> NDArray[np.float64]:
    """Copy of per-point values from the previous step, or NaN (to compute) if empty."""
    if values.size == 0:
        return np.full(shape, np.nan)
    return np.array(values, dtype=np.float64)


def make_cuts_v2(
    coords: NDArray[Any],
    holes: list[Contour],
    concave: NDArray[np.float64],
    curve: NDArray[np.float64],
    vecs: NDArray[np.float64],
    tau1: float,
    tau2: float,
    opts: dict[str, Any],
) -> tuple[
    list[Component],
    NDArray[np.float64],
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    dict[str, Any],
]:
    """
    One step of the approximate convex decomposition of a contour with holes.

    source: make_cuts_v2.m

    Finds the most concave point (largest concavity over curvature), and the best
    second point for a cut from it (closest, in the direction of the point's
    normal, not crossing the contour). A cut to a hole merges the hole into the
    contour and the search goes on; a cut to the contour that meets the thresholds
    splits it in two and ends the step. Concavities, curvatures and normals of the
    points are kept between steps; NaN marks the ones to recompute.

    MATLAB's plotting of each step (``opts.flag``, ``opts.img``) is not ported.
    MATLAB's acos of a dot product just above 1 is complex; the port clips it to 1.

    Parameters
    ----------
    coords : numpy.ndarray
        ordered n x 2 contour (row, column), not closed, in MATLAB's 1-based
        coordinates
    holes : list of numpy.ndarray
        contours of the holes inside
    concave, curve : numpy.ndarray
        per-point concavity and curvature from the previous step, NaN or empty to
        compute
    vecs : numpy.ndarray
        per-point unit normal, n x 2
    tau1 : float
        maximal allowable relative concavity
    tau2 : float
        maximal allowable absolute concavity
    opts : dict
        'tau3' (default 20): absolute concavity above which a cut is made regardless
        of tau1

    Returns
    -------
    components : list of tuple
        two (contour, holes) pairs if the contour was cut, else the input pair
    cuts : numpy.ndarray
        2k x 2 end points of the cuts made, hole cuts included
    concaves, curves, vecss : list of numpy.ndarray
        per-point values of the two components, empty if not cut
    diagnostics : dict
        'cutpoints', 'relconcave' and 'absconcaves' of the last candidate cut
    """
    tau3 = opts.get("tau3", _TAU3)
    coords = np.asarray(coords, dtype=np.float64)
    npoints = coords.shape[0]
    # K holds indices of points on the convex hull
    K = convhull(coords[:, 0], coords[:, 1])
    # if no existing values are provided, all of them should be computed
    concave = _initial(values=concave, shape=(npoints,))
    curve = _initial(values=curve, shape=(npoints,))
    vecs = _initial(values=vecs, shape=(npoints, 2))
    if coords.shape[0] != concave.shape[0]:
        raise ValueError("Check this")

    # give each pocket on the contour its own index; hull points have pocket 0
    pockets = np.zeros(npoints, dtype=np.int64)
    hullSorted = np.unique(K)
    pocketidx = 1
    for ki in range(hullSorted.size - 1):
        if hullSorted[ki + 1] - hullSorted[ki] > 1:
            pockets[hullSorted[ki] + 1 : hullSorted[ki + 1]] = pocketidx
            pocketidx += 1
    # deal with wraparound pocket
    if hullSorted[-1] < npoints - 1:
        pockets[hullSorted[-1] + 1 :] = pocketidx
    if hullSorted[0] > 0:
        pockets[: hullSorted[0]] = pocketidx

    # points on convex hull get (arbitrary) angle measure of pi
    curve[K] = math.pi
    # concavities on convex hull are zero
    concave[K] = 0
    # directions on convex hull are arbitrary
    vecs[K] = (1, 0)

    # do cutting: if a cut is made to a hole, incorporate the hole into the
    # boundary of the object and calculate corresponding concavities/curvatures, and
    # if a cut is made to the external boundary, output the newly cut boundaries and
    # cut coordinates and stop iterating; if a potential cut was rejected, stop
    # iterating and output the current boundary along with cut coordinates
    criterion = True
    cuts: list[NDArray[np.float64]] = []
    components: list[Component] = []
    concaves: list[NDArray[np.float64]] = []
    curves: list[NDArray[np.float64]] = []
    vecss: list[NDArray[np.float64]] = []
    diagnostics: dict[str, Any] = {}
    while criterion:
        nholes = len(holes)
        # coordinates of all points on the boundary and on hole boundaries
        allcoords = np.vstack([coords, *holes])
        # Lines: index of the next vertex of each vertex in polygon formation
        nextIdx = np.zeros(allcoords.shape[0], dtype=np.int64)
        nextIdx[:npoints] = np.r_[1:npoints, 0]
        # pointidxs: (hole number, 0 for the boundary; point index in it)
        pointidxs = np.zeros((allcoords.shape[0], 2), dtype=np.int64)
        pointidxs[:npoints, 1] = np.arange(npoints)
        indx = npoints
        for hi, hole in enumerate(holes, start=1):
            nhpoints = hole.shape[0]
            nextIdx[indx : indx + nhpoints] = np.r_[indx + 1 : indx + nhpoints, indx]
            pointidxs[indx : indx + nhpoints, 0] = hi
            pointidxs[indx : indx + nhpoints, 1] = np.arange(nhpoints)
            indx += nhpoints
        # previous vertex of each vertex
        prevIdx = np.empty_like(nextIdx)
        prevIdx[nextIdx] = np.arange(nextIdx.size)

        # points needing concavity/curvature to be computed
        for pidx in np.flatnonzero(np.isnan(concave)):
            x0, y0 = coords[pidx]
            # k1 is the point on the convex hull preceding the current pocket
            before = K[pidx > K]
            k1 = before.max() if before.size else K.max()
            x1, y1 = coords[k1]
            # k2 is the point on the convex hull following the current pocket
            later = K[pidx < K]
            k2 = later.min() if later.size else K.min()
            x2, y2 = coords[k2]

            # measure straight-line distance to convex hull as concavity
            v = np.array([x2 - x1, y2 - y1])
            u1 = np.array([x0 - x1, y0 - y1])
            u2 = np.array([x0 - x2, y0 - y2])
            cos1 = _dot(v, u1) / (_norm(v) * _norm(u1))
            cos2 = _dot(-v, u2) / (_norm(v) * _norm(u2))
            if cos1 < 0 or cos2 < 0:
                # not perpendicularly visible to the segment k1-k2: distance to the
                # nearer end
                concave[pidx] = min(_norm(u1), _norm(u2))
            else:
                # perpendicular distance to the segment k1-k2
                concave[pidx] = abs(v[1] * x0 - v[0] * y0 + x2 * y1 - y2 * x1) / _norm(
                    v
                )

            # measure local angle/curvature at each point
            before1, before2, after1, after2 = _neighbours(int(pidx), npoints)
            bvec1 = _unit(coords[before1] - coords[pidx])
            bvec2 = _unit(coords[before2] - coords[pidx])
            avec1 = _unit(coords[after1] - coords[pidx])
            avec2 = _unit(coords[after2] - coords[pidx])
            dots = np.array([_dot(bvec1, avec1), _dot(bvec2, avec2)])
            I = _argmax(dots)
            curve[pidx] = _acos(float(dots[I]))
            if orientation(coords[before1], coords[pidx], coords[after1]) == 1:
                # if points are oriented clockwise, the angle is towards the convex
                # hull, not inwards towards the polygon interior
                curve[pidx] = 2 * math.pi - curve[pidx]
            # set normal direction at this point
            if I == 0:
                vecs[pidx] = -avec1 / 2 - bvec1 / 2
            else:
                vecs[pidx] = -avec2 / 2 - bvec2 / 2
            if _norm(vecs[pidx]) == 0:
                # the points before and after average to this point: rotate the
                # contour direction by 90 degrees clockwise instead
                d = coords[after1] - coords[before1]
                vecs[pidx] = (d[1], -d[0])
            vecs[pidx] = vecs[pidx] / _norm(vecs[pidx])

        # find the first cut point and its concavity
        crit3 = True
        sreps = 0
        mfun = concave / (1 + curve)
        r1 = allidx = hidx = r2 = 0
        val = cutlen = 0.0
        cut = np.zeros((2, 2))
        while crit3:
            sreps += 1
            r1 = _argmax(mfun)
            val = float(concave[r1])
            # remove disallowable points for cutting to: points in the same pocket
            # and points with absolute concavity of zero; all hole points are allowed
            allowed = np.ones(allcoords.shape[0], dtype=np.bool_)
            allowed[:npoints][pockets == pockets[r1]] = False
            allowed[:npoints][concave == 0] = False
            ncandidates = int(np.count_nonzero(allowed))
            crit2 = True
            cutreps = 0
            # pick a cut point, check for intersections with nearby contours, and if
            # there are any try again with a different cut point
            while crit2:
                cutreps += 1
                diffcoords = allcoords - coords[r1]
                dists = diffcoords[:, 0] ** 2 + diffcoords[:, 1] ** 2
                # normalized vectors in direction of all other points
                with np.errstate(invalid="ignore", divide="ignore"):
                    dirs = diffcoords / np.sqrt(dists)[:, None]
                vec = vecs[r1]
                # similarity in direction with the normal at r1, between 0.1
                # (antiparallel) and 2.1 (parallel)
                dirweight = 1.1 + (dirs[:, 0] * vec[0] + dirs[:, 1] * vec[1])
                # get rid of NaN at r1 because of trying to normalize zero vector
                dirweight[r1] = 1e-3
                # cut lengths to disallowed points are set to infinity
                dists[~allowed] = np.inf
                # pick best point for given criteria
                if nholes > 0:
                    f = (dirweight**2) / (1 + dists)
                else:
                    f = concave / ((1 + curve) * (1 + dists)) * dirweight**2
                f[~allowed] = 0
                allidx = _argmax(f)
                cutlen = math.sqrt(dists[allidx])  # cut length
                hidx = int(pointidxs[allidx, 0])  # hole number (0 if not in a hole)
                r2 = int(pointidxs[allidx, 1])  # index of point in hole or boundary

                # check for intersections with lines between nearby vertices
                cut = np.vstack([coords[r1], allcoords[allidx]])
                near = np.minimum(
                    ((allcoords - cut[0]) ** 2).sum(axis=1),
                    ((allcoords - cut[1]) ** 2).sum(axis=1),
                )
                tests = np.flatnonzero(near < cutlen**2)
                excluded = [
                    r1,
                    allidx,
                    nextIdx[r1],
                    nextIdx[allidx],
                    prevIdx[r1],
                    prevIdx[allidx],
                ]
                tests = tests[~np.isin(tests, excluded)]
                intersects = False
                for testidx in tests:
                    segment = allcoords[[testidx, nextIdx[testidx]]]
                    sharesPoint = any(
                        np.array_equal(c, s) for c in cut for s in segment
                    )
                    if (
                        doIntersect(cut[0], cut[1], segment[0], segment[1])
                        and not sharesPoint
                    ):
                        intersects = True
                        break

                if intersects:
                    allowed[allidx] = False
                else:
                    crit2 = False
                    crit3 = False
                if cutreps >= min(_MAX_CUTREPS, ncandidates - 1):
                    # try a new initial cut point
                    mfun[r1] = 0
                    crit2 = False
                if val < tau2 or ncandidates == 0:
                    # the first point is not concave enough anyway
                    crit2 = False
                    crit3 = False
                if ncandidates == 0:
                    val = 0.0
            if sreps > _MAX_SREPS:
                raise RuntimeError("what now")

        holecut = hidx > 0
        b = holes[hidx - 1] if holecut else coords
        holecurve = 0.0
        if holecut:
            # measure curvature at this point in the hole
            before1, before2, after1, after2 = _neighbours(r2, b.shape[0])
            bvec1 = _unit(b[before1] - b[r2])
            bvec2 = _unit(b[before2] - b[r2])
            avec1 = _unit(b[after1] - b[r2])
            avec2 = _unit(b[after2] - b[r2])
            # MATLAB's max of two scalars ignores NaN
            dots = np.array([_dot(bvec1, avec1), _dot(bvec2, avec2)])
            holecurve = _acos(float(dots[_argmax(dots)]))

        coord1 = np.zeros(0, dtype=np.int64)
        b1 = np.zeros(0, dtype=np.int64)
        newcoords = coords
        newholes = holes
        if holecut:
            testval = 2 * val / cutlen
            # if the cut is in a hole and meets the thresholds cut to the hole,
            # calculate new concavities for the points added to the object boundary,
            # and keep looking for potential cuts
            if val > tau2 and (
                testval > tau1
                or np.count_nonzero(np.array([curve[r1], holecurve]) < math.pi / 2) > 0
            ):
                nhpoints = b.shape[0]
                # two new points half a pixel apart from each cut point
                v1 = coords[prevIdx[r1]] - coords[r1]
                v1 = 0.5 * v1 / max(1.0, _norm(v1))
                v2 = coords[nextIdx[r1]] - coords[r1]
                v2 = 0.5 * v2 / max(1.0, _norm(v2))
                u1 = allcoords[prevIdx[allidx]] - allcoords[allidx]
                u1 = 0.5 * u1 / max(1.0, _norm(u1))
                u2 = allcoords[nextIdx[allidx]] - allcoords[allidx]
                u2 = 0.5 * u2 / max(1.0, _norm(u2))

                coord1 = np.r_[r1 + 1 : npoints, 0:r1]
                b1 = np.r_[r2 - 1 : -1 : -1, nhpoints - 1 : r2 : -1]
                newcoords = np.vstack(
                    [
                        coords[r1] + v2,
                        coords[coord1],
                        coords[r1] + v1,
                        b[r2] + u1,
                        b[b1],
                        b[r2] + u2,
                    ]
                )
                cuts.append(np.vstack([coords[r1], b[r2]]))
                newholes = [h for i, h in enumerate(holes, start=1) if i != hidx]
            else:
                criterion = False
                # one component returned means cutting this contour is done
                components = [(coords, holes)]
                concaves, curves, vecss = [], [], []
                diagnostics = {
                    "cutpoints": np.vstack([coords[r1], b[r2]]),
                    "relconcave": testval,
                    "absconcaves": np.array([val, 0.0]),
                }
        else:
            # if the cut is to another boundary point and meets the threshold, cut
            # the object into two pieces, save the cut and exit the function
            testval = (val + concave[r2]) / cutlen
            if min(val, concave[r2]) > tau2 and (
                testval > tau1
                or np.count_nonzero(curve[[r1, r2]] < math.pi / 2) == 2
                or (concave[r1] > tau3 and concave[r2] > tau3)
            ):
                newconcave = concave.copy()
                newcurve = curve.copy()
                newvecs = vecs.copy()
                # values inside the two pockets cut between are recomputed at the
                # next iteration
                nanidxs = np.isin(pockets, [pockets[r1], pockets[r2]])
                newconcave[nanidxs] = np.nan
                newcurve[nanidxs] = np.nan
                newvecs[nanidxs] = np.nan
                # vertices of each new contour, in order
                lo, hi = min(r1, r2), max(r1, r2)
                part1 = np.arange(lo, hi + 1)
                part2 = np.r_[0 : lo + 1, hi:npoints]
                if part1.size < 3 or part2.size < 3:
                    raise RuntimeError("bad cut")
                cuts.append(cut)
                # assign each hole to the component holding its first point
                inFirst = [
                    bool(
                        inpolygon(
                            hole[0, 0], hole[0, 1], coords[part1, 0], coords[part1, 1]
                        )[0]
                    )
                    for hole in holes
                ]
                components = [
                    (
                        coords[part1],
                        [h for h, a in zip(holes, inFirst, strict=True) if a],
                    ),
                    (
                        coords[part2],
                        [h for h, a in zip(holes, inFirst, strict=True) if not a],
                    ),
                ]
                concaves = [newconcave[part1], newconcave[part2]]
                curves = [newcurve[part1], newcurve[part2]]
                vecss = [newvecs[part1], newvecs[part2]]
            else:
                # output the original boundary with holes included
                components = [(coords, holes)]
                concaves, curves, vecss = [], [], []
            criterion = False
            diagnostics = {
                "cutpoints": coords[[r1, r2]],
                "relconcave": testval,
                "absconcaves": np.array([val, concave[r2]]),
            }

        if criterion and holecut:
            # move previously computed features into the indices of the expanded
            # boundary
            nNew = b1.size + 3
            onHull = np.zeros(npoints)
            onHull[K] = 1
            onHull = np.r_[np.nan, onHull[coord1], np.full(nNew, np.nan)]
            K = np.flatnonzero(onHull == 1)
            concave = np.r_[np.nan, concave[coord1], np.full(nNew, np.nan)]
            curve = np.r_[np.nan, curve[coord1], np.full(nNew, np.nan)]
            vecs = np.vstack(
                [np.full((1, 2), np.nan), vecs[coord1], np.full((nNew, 2), np.nan)]
            )
            pockets = np.r_[pockets[r1], pockets[coord1], np.full(nNew, pockets[r1])]
            holes = newholes
            coords = newcoords
            npoints = coords.shape[0]

    cutArray = np.vstack(cuts) if cuts else np.zeros((0, 2))
    return components, cutArray, concaves, curves, vecss, diagnostics
