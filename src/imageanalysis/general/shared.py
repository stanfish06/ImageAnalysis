"""Shared helper functions."""

from __future__ import annotations

import heapq
import math
import re
import warnings
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from matplotlib import tri as mtri
from numba import njit, prange
from numpy.typing import NDArray
from scipy import ndimage as ndi
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator
from scipy.spatial import Delaunay
from skimage.measure import label
from skimage.morphology import local_maxima, local_minima, reconstruction
from skimage.util import invert

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

INT_SPEC = re.compile(r"%[-+ #0]*[0-9]*(?:\.[0-9]+)?d")

# periodic line offsets (row, column) per number of lines, from MakeDiskStrel in strel.m
_DISK_LINES = {
    4: ((1, 0), (1, 1), (0, 1), (-1, 1)),
    6: ((1, 0), (1, 2), (2, 1), (0, 1), (-1, 2), (-2, 1)),
    8: ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1)),
}


def sprintf(fmt: str, *args: int) -> str:
    """
    Mirror matlab sprintf for integers.

    example: sprintf("stitched_p%.4d_w%.4d.tif", 0, 1)

    Parameters
    ----------
    fmt : str
        Format string.
    *args : int
        Values substituted into the specifiers, in order.

    Returns
    -------
    str
        The formatted string.
    """
    if not INT_SPEC.search(fmt):
        return fmt

    out: list[str] = []
    pos = 0
    ai = 0
    while ai < len(args):
        for match in INT_SPEC.finditer(fmt):
            out.append(fmt[pos : match.start()])
            if ai == len(args):
                return "".join(out)
            out.append(match.group(0) % args[ai])
            pos = match.end()
            ai += 1
        out.append(fmt[pos:])
    return "".join(out)


def _minkowskiSum(
    offsets: set[tuple[int, int]], line: list[tuple[int, int]]
) -> set[tuple[int, int]]:
    """Dilate (row, column) offsets by a line, as ``imdilate(..., 'full')``."""
    return {(r + dr, c + dc) for r, c in offsets for dr, dc in line}


def strel(shape: str, r: float, n: float = 4) -> NDArray[np.bool_]:
    """
    Neighborhood of a MATLAB structuring element, for use as a scikit-image footprint.

    source: ``strel('disk', R, N)`` and ``getnhood`` (Image Processing Toolbox)

    MATLAB approximates a disk with N periodic lines when N > 0 (default 4), which
    gives a different shape from the Euclidean disk of ``skimage.morphology.disk``.
    Dilating with the decomposition equals dilating with this neighborhood.

    Parameters
    ----------
    shape : str
        only ``"disk"``
    r : int
        disk radius
    n : int, optional
        number of periodic lines: 0 (exact Euclidean disk), 4, 6, or 8

    Returns
    -------
    numpy.ndarray
        boolean neighborhood of odd size, centered on the origin
    """
    if shape != "disk":
        raise ValueError(f"unsupported strel shape: {shape}")
    # MATLAB passes integers as doubles, e.g. options read from .mat files
    r, n = int(r), int(n)
    if n not in (0, *_DISK_LINES):
        raise ValueError(f"n must be 0, 4, 6, or 8, got {n}")

    # Radius is too small to use decomposition, so force n=0.
    if r < 3:
        n = 0

    if n == 0:
        xx, yy = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
        return xx**2 + yy**2 <= r**2

    # radial decomposition with periodic lines (Rolf Adams 1993, Jones and Soille 1996)
    theta = math.pi / (2 * n)
    k = 2 * r / (1 / math.tan(theta) + 1 / math.sin(theta))
    offsets = {(0, 0)}
    for dr, dc in _DISK_LINES[n]:
        rp = math.floor(k / math.hypot(dr, dc))
        offsets = _minkowskiSum(
            offsets=offsets, line=[(p * dr, p * dc) for p in range(-rp, rp + 1)]
        )

    # add horizontal and vertical lines to compensate for the decomposition
    # falling short of the desired radius
    radialDifference = r - max(row for row, _ in offsets)
    length = 2 * (radialDifference - 1) + 1
    if length >= 3:
        half = (length - 1) // 2
        offsets = _minkowskiSum(
            offsets=offsets, line=[(0, c) for c in range(-half, half + 1)]
        )
        offsets = _minkowskiSum(
            offsets=offsets, line=[(row, 0) for row in range(-half, half + 1)]
        )

    radius = max(max(abs(row), abs(c)) for row, c in offsets)
    nhood = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.bool_)
    for row, c in offsets:
        nhood[row + radius, c + radius] = True
    return nhood


def imimposemin(I: NDArray[Any], BW: NDArray[Any]) -> NDArray[Any]:
    """
    Make the pixels in ``BW`` the only regional minima of ``I``.

    source: ``imimposemin(I, BW)`` (Image Processing Toolbox), with the default
    maximal connectivity (8 in 2-D)

    Parameters
    ----------
    I : numpy.ndarray
        grayscale image, integer or float
    BW : numpy.ndarray
        marker mask, same shape as ``I``; nonzero pixels become minima

    Returns
    -------
    numpy.ndarray
        image with the dtype of ``I``; float images hold ``-inf`` at the markers
    """
    BW = np.asarray(BW) != 0
    if BW.shape != I.shape:
        raise ValueError("I and BW must have the same size")
    if I.size == 0:
        return I.copy()

    if np.issubdtype(I.dtype, np.floating):
        fm = np.where(BW, -np.inf, np.inf).astype(I.dtype)
        valueRange = float(I.max()) - float(I.min())
        h = 0.1 if valueRange == 0 else valueRange * 0.001
        fpOne = I + np.asarray(h, dtype=I.dtype)
    else:
        info = np.iinfo(I.dtype)
        fm = np.where(BW, info.min, info.max).astype(I.dtype)
        # MATLAB integer arithmetic saturates instead of wrapping
        fpOne = np.minimum(I.astype(np.int64) + 1, info.max).astype(I.dtype)

    g = np.minimum(fpOne, fm)

    # imreconstruct computes in float64 here; its output values all come from the
    # seed, so casting back to I's dtype is exact
    seed = invert(fm).astype(np.float64)
    mask = invert(g).astype(np.float64)
    if I.ndim == 2:
        imrecOut = _reconstructDilation(seed, mask).astype(I.dtype)
    else:
        imrecOut = reconstruction(
            seed=seed,
            mask=mask,
            method="dilation",
            footprint=np.ones((3,) * I.ndim, dtype=np.bool_),
        ).astype(I.dtype)
    return invert(imrecOut)


@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _reconstructDilation(
    seed: NDArray[np.float64], mask: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Grayscale reconstruction by dilation of seed under mask, 8-connected (2-D).

    Vincent's fast hybrid algorithm (IEEE Trans. Image Process. 2, 1993), as MATLAB's
    imreconstruct: a raster scan and an anti-raster scan propagate the seed, then a FIFO
    queue finishes from the pixels the scans left unstable. The reconstruction is
    unique, so the result equals skimage's ``reconstruction``.
    """
    nr, nc = seed.shape
    J = np.minimum(seed, mask)
    # raster scan: neighbours above and to the left
    for r in range(nr):
        for c in range(nc):
            v = J[r, c]
            for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < nr and 0 <= cc < nc and J[rr, cc] > v:
                    v = J[rr, cc]
            J[r, c] = min(v, mask[r, c])
    # anti-raster scan: neighbours below and to the right; queue the pixels whose
    # neighbour there can still grow
    queue = np.empty(nr * nc, dtype=np.int64)
    head, tail, size = 0, 0, 0
    for r in range(nr - 1, -1, -1):
        for c in range(nc - 1, -1, -1):
            v = J[r, c]
            for dr, dc in ((1, 1), (1, 0), (1, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < nr and 0 <= cc < nc and J[rr, cc] > v:
                    v = J[rr, cc]
            v = min(v, mask[r, c])
            J[r, c] = v
            for dr, dc in ((1, 1), (1, 0), (1, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if (
                    0 <= rr < nr
                    and 0 <= cc < nc
                    and J[rr, cc] < v
                    and J[rr, cc] < mask[rr, cc]
                ):
                    queue[tail] = r * nc + c
                    tail = (tail + 1) % queue.size
                    size += 1
                    break
    # propagation; a pixel can be queued again, so the ring buffer grows when full
    while size > 0:
        p = queue[head]
        head = (head + 1) % queue.size
        size -= 1
        r, c = p // nc, p % nc
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, c + dc
                if (dr == 0 and dc == 0) or not (0 <= rr < nr and 0 <= cc < nc):
                    continue
                if J[rr, cc] < J[r, c] and J[rr, cc] != mask[rr, cc]:
                    J[rr, cc] = min(J[r, c], mask[rr, cc])
                    if size == queue.size:
                        grown = np.empty(2 * queue.size, dtype=np.int64)
                        for i in range(size):
                            grown[i] = queue[(head + i) % queue.size]
                        queue = grown
                        head, tail = 0, size
                    queue[tail] = rr * nc + cc
                    tail = (tail + 1) % queue.size
                    size += 1
    return J


# 8-connected neighbor offsets (row, column) in MATLAB's column-major order
_NEIGHBORS_8 = np.array(
    [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)],
    dtype=np.int64,
)


@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _meyerFlood(A: NDArray[np.float64], L: NDArray[np.int64]) -> None:
    """Flood ``L`` in place from its labeled minima, in MATLAB's visiting order."""
    nRows, nCols = A.shape
    queued = L != 0
    # heap entries (priority, push order, row, column): ties pop first in first out
    heap: list[tuple[float, int, int, int]] = [(0.0, 0, 0, 0)]
    heap.pop()
    order = 0

    # seed the queue from the minima, scanning pixels in column-major order
    for c in range(nCols):
        for r in range(nRows):
            if L[r, c] == 0:
                continue
            for k in range(_NEIGHBORS_8.shape[0]):
                rr, cc = r + _NEIGHBORS_8[k, 0], c + _NEIGHBORS_8[k, 1]
                if 0 <= rr < nRows and 0 <= cc < nCols and not queued[rr, cc]:
                    queued[rr, cc] = True
                    order += 1
                    heapq.heappush(heap, (float(A[rr, cc]), order, rr, cc))

    while heap:
        p, _, r, c = heapq.heappop(heap)
        # label from the first labeled neighbor; a second, different label makes
        # this pixel a watershed ridge, whose neighbors are not queued
        label_ = 0
        ridge = False
        for k in range(_NEIGHBORS_8.shape[0]):
            rr, cc = r + _NEIGHBORS_8[k, 0], c + _NEIGHBORS_8[k, 1]
            if 0 <= rr < nRows and 0 <= cc < nCols and L[rr, cc] != 0:
                if label_ != 0 and L[rr, cc] != label_:
                    ridge = True
                    break
                label_ = L[rr, cc]
        if ridge:
            continue
        L[r, c] = label_
        for k in range(_NEIGHBORS_8.shape[0]):
            rr, cc = r + _NEIGHBORS_8[k, 0], c + _NEIGHBORS_8[k, 1]
            if 0 <= rr < nRows and 0 <= cc < nCols and not queued[rr, cc]:
                queued[rr, cc] = True
                order += 1
                # a pixel is never flooded below the level it was reached from
                heapq.heappush(heap, (max(float(A[rr, cc]), p), order, rr, cc))


def watershed(A: NDArray[Any]) -> NDArray[np.int64]:
    """
    Watershed transform flooding from the regional minima of ``A``.

    source: ``watershed(A)`` (Image Processing Toolbox), with the default
    8-connectivity; the algorithm follows its MATLAB Coder version
    (toolbox/images/images/eml/watershed.m)

    Meyer flooding with a first-in first-out priority queue. Minima are numbered,
    and pixels visited, in MATLAB's column-major order, so ridge lines and label
    values match MATLAB's.

    Parameters
    ----------
    A : numpy.ndarray
        2-D grayscale image

    Returns
    -------
    numpy.ndarray
        int64 label matrix; 0 marks watershed ridge pixels. MATLAB returns the
        smallest unsigned integer class that holds the labels.
    """
    if A.ndim != 2:
        raise ValueError("watershed supports 2-D images only")
    minima = cast(
        "NDArray[np.bool_]", local_minima(A, connectivity=2, allow_borders=True)
    )
    # label the transposed array: its raster order is MATLAB's column-major order
    L = cast("NDArray[np.int64]", label(minima.T, connectivity=2)).T.astype(np.int64)
    _meyerFlood(A=np.asarray(A, dtype=np.float64), L=L)
    return L


def bwareaopen(BW: NDArray[Any], P: float) -> NDArray[np.bool_]:
    """
    Remove objects with fewer than ``P`` pixels.

    source: ``bwareaopen(BW, P)`` (Image Processing Toolbox), with the default
    maximal connectivity (8 in 2-D)

    Parameters
    ----------
    BW : numpy.ndarray
        binary image; nonzero pixels are foreground
    P : float
        minimum object size in pixels; a nonnegative integer, as MATLAB requires

    Returns
    -------
    numpy.ndarray
        binary image without the small objects
    """
    # MATLAB validates P as a nonnegative integer, e.g. rejects minArea/5 = 20.4
    if P < 0 or int(P) != P:
        raise ValueError(f"P must be a nonnegative integer, got {P}")
    BW = np.asarray(BW) != 0
    labels = cast("NDArray[np.int64]", label(BW, connectivity=BW.ndim))
    keep = np.bincount(labels.ravel()) >= P
    keep[0] = False
    return keep[labels]


def fspecial(type: str, hsize: float = 3, sigma: float = 0.5) -> NDArray[np.float64]:
    """
    Predefined 2-D filter kernel.

    source: ``fspecial(type, hsize, sigma)`` (Image Processing Toolbox); only the
    'gaussian' type with a scalar ``hsize``

    Parameters
    ----------
    type : str
        filter type; only 'gaussian'
    hsize : float
        kernel side length in pixels
    sigma : float
        standard deviation of the Gaussian

    Returns
    -------
    numpy.ndarray
        hsize x hsize kernel that sums to 1
    """
    if type != "gaussian":
        raise ValueError(f"unsupported filter type {type!r}, only 'gaussian'")
    n = int(hsize)
    siz = (n - 1) / 2
    # -siz:siz, as MATLAB's colon builds it
    x = -siz + np.arange(n, dtype=np.float64)
    xx, yy = np.meshgrid(x, x)
    h = np.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    h[h < np.finfo(np.float64).eps * h.max()] = 0
    sumh = h.sum()
    if sumh != 0:
        h = h / sumh
    return h


def matlabRound(x: NDArray[Any]) -> NDArray[np.float64]:
    """
    Round halves away from zero, as MATLAB's ``round``.

    source: ``round(x)`` (MATLAB builtin); numpy rounds halves to even (D5)
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.trunc(x)
    # x - t is exact; floor(|x| + 0.5) would round 0.49999999999999994 up to 1
    return t + np.sign(x) * (np.abs(x - t) >= 0.5)


def matlabCast(x: NDArray[np.float64], dtype: np.dtype[Any]) -> NDArray[Any]:
    """
    Convert doubles to a class as MATLAB's ``cast(x, class)``.

    source: ``cast(x, class)``, ``uint16(x)`` (MATLAB builtins)

    Integer classes round halves away from zero, saturate, and map NaN to 0.
    """
    if dtype == np.bool_:
        return matlabRound(np.abs(x)) != 0
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        x = np.where(np.isnan(x), 0, x)
        return np.clip(matlabRound(x), info.min, info.max).astype(dtype)
    return x.astype(dtype)


def imfilter(A: NDArray[Any], h: NDArray[Any], boundary: str = "zero") -> NDArray[Any]:
    """
    Filter an image with correlation and same-size output.

    source: ``imfilter(A, h)`` and ``imfilter(A, h, boundary)`` (Image Processing
    Toolbox) with the defaults 'corr' and 'same'; the separable branch follows its
    MATLAB Coder version (toolbox/images/images/eml/imfilter.m)

    The sum runs in double and is cast back to the class of ``A``, rounding
    integers. A rank-1 kernel with at least 49 elements (double ``A``) or 289
    elements (other classes) is applied as a row pass then a column pass, as
    MATLAB does.

    Parameters
    ----------
    A : numpy.ndarray
        image
    h : numpy.ndarray
        2-D correlation kernel; for even sizes the center is element
        ``(size - 1) // 2`` (0-based), as in MATLAB
    boundary : str, optional
        "zero" (MATLAB's default 0), "symmetric", "replicate" or "circular"

    Returns
    -------
    numpy.ndarray
        filtered image with the shape and dtype of ``A``
    """
    A = np.asarray(A)
    h = np.asarray(h, dtype=np.float64)
    a = A.astype(np.float64)
    # MATLAB's boundary options as scipy modes; scipy's "reflect" repeats the edge
    mode = {
        "zero": "constant",
        "symmetric": "reflect",
        "replicate": "nearest",
        "circular": "wrap",
    }[boundary]
    # scipy centers even kernels at size // 2, MATLAB at (size - 1) // 2
    origin: Any = [(s - 1) // 2 - s // 2 for s in h.shape]
    threshold = 49 if A.dtype == np.float64 else 289
    if (
        h.ndim == 2
        and h.size >= threshold
        and all(s != 1 for s in h.shape)
        and np.isfinite(h).all()
    ):
        u, s, vt = np.linalg.svd(h)
        if (s > max(h.shape) * s.max() * np.finfo(np.float64).eps).sum() == 1:
            hcol = u[:, 0] * np.sqrt(s[0])
            hrow = vt[0, :] * np.sqrt(s[0])
            b = ndi.correlate1d(a, hrow, axis=1, mode=mode, origin=origin[1])
            b = ndi.correlate1d(b, hcol, axis=0, mode=mode, origin=origin[0])
            return matlabCast(x=b, dtype=A.dtype)
    if a.ndim == 2 and h.ndim == 2:
        b = _correlate2d(a, h, mode)
    else:
        b = ndi.correlate(a, h, mode=mode, origin=origin)
    return matlabCast(x=b, dtype=A.dtype)


# scipy's correlate modes as numpy padding modes
_PAD_MODES: dict[str, Literal["constant", "symmetric", "edge", "wrap"]] = {
    "constant": "constant",
    "reflect": "symmetric",
    "nearest": "edge",
    "wrap": "wrap",
}


def _correlate2d(
    a: NDArray[np.float64], h: NDArray[np.float64], mode: str
) -> NDArray[np.float64]:
    """
    ``scipy.ndimage.correlate`` of a 2-D float64 image, centered as MATLAB's imfilter.

    The kernel center is at (size - 1) // 2 per axis. As scipy, taps with |h| <=
    DBL_EPSILON are left out and the rest are summed in float64 in the kernel's C
    order, so the values are scipy's; the sum runs in numba (``_correlateTaps``).
    """
    before = [(s - 1) // 2 for s in h.shape]
    widths = [(b, s - 1 - b) for b, s in zip(before, h.shape, strict=True)]
    padded = np.pad(a, widths, mode=_PAD_MODES[mode])
    keep = np.flatnonzero(np.abs(h.ravel()) > np.finfo(np.float64).eps)
    rows, cols = np.unravel_index(keep, h.shape)
    return _correlateTaps(
        np.ascontiguousarray(padded),
        rows.astype(np.int64),
        cols.astype(np.int64),
        h.ravel()[keep].astype(np.float64),
        a.shape[0],
        a.shape[1],
    )


# contract: fuse acc + p * w into one fused multiply-add, as scipy's C build does on arm64
@njit(cache=True, parallel=True, fastmath={"contract"})  # pyright: ignore[reportUntypedFunctionDecorator]
def _correlateTaps(
    P: NDArray[np.float64],
    rows: NDArray[np.int64],
    cols: NDArray[np.int64],
    weights: NDArray[np.float64],
    m: int,
    n: int,
) -> NDArray[np.float64]:
    """out[i, j] = sum over taps t of P[i + rows[t], j + cols[t]] * weights[t]."""
    out = np.zeros((m, n), dtype=np.float64)
    for i in prange(m):
        # taps outer, columns inner: each pixel still sums its taps in order
        for t in range(weights.size):
            src = P[i + rows[t], cols[t] : cols[t] + n]
            w = weights[t]
            for j in range(n):
                out[i, j] += src[j] * w
    return out


def imregionalmax(I: NDArray[Any]) -> NDArray[np.bool_]:
    """
    Regional maxima: connected plateaus whose outer neighbours are all lower.

    source: ``imregionalmax(I)`` (Image Processing Toolbox), with the default
    maximal connectivity (8 in 2-D); pixels outside the image do not count as
    neighbours, and a constant image is all maxima

    Parameters
    ----------
    I : numpy.ndarray
        grayscale image

    Returns
    -------
    numpy.ndarray
        binary mask of the regional maxima
    """
    I = np.asarray(I)
    # a constant image is one plateau with no lower neighbour: MATLAB marks it all,
    # skimage none
    if I.size > 0 and (I.flat[0] == I).all():
        return np.ones(I.shape, dtype=np.bool_)
    return cast(
        "NDArray[np.bool_]",
        local_maxima(I, connectivity=I.ndim, allow_borders=True),
    ).astype(np.bool_)


def bwdist(BW: NDArray[Any]) -> NDArray[np.float32]:
    """
    Euclidean distance from each pixel to the nearest nonzero pixel.

    source: ``bwdist(BW)`` (Image Processing Toolbox), default Euclidean metric

    Parameters
    ----------
    BW : numpy.ndarray
        binary image

    Returns
    -------
    numpy.ndarray
        single-precision distances, as MATLAB returns; Inf everywhere when ``BW``
        has no nonzero pixel
    """
    BW = np.asarray(BW) != 0
    if not BW.any():
        return np.full(BW.shape, np.inf, dtype=np.float32)
    if BW.ndim != 2:
        distance = cast("NDArray[np.float64]", ndi.distance_transform_edt(~BW))
        return distance.astype(np.float32)
    # exact squared distances, so the values are scipy's distance_transform_edt
    return np.sqrt(_squaredEDT(np.ascontiguousarray(BW)).astype(np.float64)).astype(
        np.float32
    )


@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _envelope1d(f: NDArray[np.int64], out: NDArray[np.int64], big: int) -> None:
    """
    Squared distance transform of one line: out[q] = min over p of (q - p)^2 + f[p].

    Felzenszwalb and Huttenlocher's lower envelope of parabolas (Theory Comput. 8,
    2012); f[p] = big marks no feature. Distances are exact integers.
    """
    n = f.size
    v = np.empty(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    k = -1
    for q in range(n):
        if f[q] >= big:
            continue
        while k >= 0:
            p = v[k]
            s = ((f[q] + q * q) - (f[p] + p * p)) / (2.0 * (q - p))
            if s <= z[k]:
                k -= 1
            else:
                break
        k += 1
        v[k] = q
        z[k] = (
            -np.inf
            if k == 0
            else ((f[q] + q * q) - (f[v[k - 1]] + v[k - 1] ** 2))
            / (2.0 * (q - v[k - 1]))
        )
        z[k + 1] = np.inf
    if k < 0:
        for q in range(n):
            out[q] = big
        return
    j = 0
    for q in range(n):
        while z[j + 1] < q:
            j += 1
        p = v[j]
        out[q] = (q - p) * (q - p) + f[p]


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _squaredEDT(BW: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Exact squared Euclidean distance of each pixel to the nearest True pixel."""
    nr, nc = BW.shape
    big = 1 << 60
    G = np.empty((nr, nc), dtype=np.int64)
    for c in prange(nc):
        f = np.empty(nr, dtype=np.int64)
        out = np.empty(nr, dtype=np.int64)
        for r in range(nr):
            f[r] = 0 if BW[r, c] else big
        _envelope1d(f, out, big)
        for r in range(nr):
            G[r, c] = out[r]
    D = np.empty((nr, nc), dtype=np.int64)
    for r in prange(nr):
        out = np.empty(nc, dtype=np.int64)
        _envelope1d(G[r].copy(), out, big)
        D[r] = out
    return D


def mat2gray(
    A: NDArray[Any], limits: tuple[float, float] | None = None
) -> NDArray[np.float64]:
    """
    Rescale an image linearly from its minimum and maximum to [0, 1].

    source: ``mat2gray(A)`` and ``mat2gray(A, [amin amax])`` (Image Processing
    Toolbox)

    Parameters
    ----------
    A : numpy.ndarray
        image
    limits : (float, float), optional
        values mapped to 0 and 1, default the minimum and maximum of A

    Returns
    -------
    numpy.ndarray
        double image in [0, 1]; a constant image is returned as double, clipped
        to [0, 1]
    """
    A = np.asarray(A)
    # MATLAB min/max skip NaN
    if limits is None:
        lo, hi = float(np.nanmin(A)), float(np.nanmax(A))
    else:
        lo, hi = limits[0], limits[1]
    if hi == lo:
        I = A.astype(np.float64)
    else:
        delta = 1 / (hi - lo)
        I = delta * A.astype(np.float64) + (-lo * delta)
    # max(0, min(I, 1)): MATLAB's min and max map NaN to 1
    return np.fmax(0, np.fmin(I, 1))


# lookup-table entries that are true in MATLAB's lutshrink.m (bwmorph 'shrink')
_LUT_SHRINK_TRUE = (
    17,
    18,
    19,
    20,
    22,
    23,
    24,
    25,
    26,
    27,
    30,
    31,
    48,
    50,
    51,
    52,
    54,
    55,
    58,
    59,
    62,
    63,
    80,
    88,
    89,
    90,
    91,
    94,
    95,
    122,
    123,
    126,
    127,
    144,
    152,
    153,
    154,
    155,
    158,
    159,
    176,
    178,
    179,
    180,
    182,
    183,
    184,
    185,
    188,
    189,
    208,
    216,
    217,
    218,
    219,
    222,
    223,
    240,
    242,
    243,
    244,
    246,
    247,
    248,
    249,
    252,
    253,
    272,
    304,
    306,
    307,
    308,
    310,
    311,
    314,
    315,
    318,
    319,
    378,
    379,
    382,
    383,
    400,
    408,
    409,
    410,
    411,
    414,
    415,
    432,
    434,
    435,
    436,
    438,
    439,
    440,
    441,
    444,
    445,
    464,
    472,
    473,
    474,
    475,
    478,
    479,
    496,
    498,
    499,
    500,
    502,
    503,
    504,
    505,
    508,
    509,
)


def bwlookup(BW: NDArray[Any], lut: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """
    Nonlinear filtering of a binary image with a 3x3 lookup table.

    source: ``bwlookup(BW, lut)`` (Image Processing Toolbox) with a 512-entry table;
    pixels outside the image are 0

    Parameters
    ----------
    BW : numpy.ndarray
        binary image
    lut : numpy.ndarray
        512 booleans, indexed by the weighted sum of the 3x3 neighbourhood

    Returns
    -------
    numpy.ndarray
        binary image
    """
    index = _bwlookupIndex(np.ascontiguousarray(np.asarray(BW) != 0))
    return np.asarray(lut, dtype=np.bool_)[index]


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _bwlookupIndex(BW: NDArray[np.bool_]) -> NDArray[np.int64]:
    """
    Lookup index of each 3x3 neighborhood, as MATLAB numbers it.

    Pixel (dr, dc) of the neighborhood weighs 2^(3 dc + dr), column-major: [[1, 8, 64],
    [2, 16, 128], [4, 32, 256]]; the index sums the weights of the set pixels, outside
    the image unset.
    """
    nr, nc = BW.shape
    index = np.zeros((nr, nc), dtype=np.int64)
    for r in prange(nr):
        for c in range(nc):
            s = 0
            for dr in range(3):
                for dc in range(3):
                    rr, cc = r + dr - 1, c + dc - 1
                    if 0 <= rr < nr and 0 <= cc < nc and BW[rr, cc]:
                        s += 1 << (3 * dc + dr)
            index[r, c] = s
    return index


def bwmorph(BW: NDArray[Any], operation: str, n: float = 1) -> NDArray[np.bool_]:
    """
    Morphological operation on a binary image, repeated ``n`` times.

    source: ``bwmorph(BW, operation, n)`` (Image Processing Toolbox), following
    toolbox/images/images/+images/+internal/algbwmorph.m; 'shrink' and 'thicken'

    Each 'shrink' pass applies the lookup table in four subiterations on the
    checkerboard subfields of the image. Each 'thicken' pass first grows isolated
    pixels, then thins the complement of the image padded with 2 foreground pixels
    and keeps the diagonal fill of the result. Repetition stops early once the image
    stops changing; ``n = inf`` repeats until then.

    Parameters
    ----------
    BW : numpy.ndarray
        binary image
    operation : str
        'shrink' or 'thicken'
    n : float
        number of repetitions

    Returns
    -------
    numpy.ndarray
        binary image
    """
    match operation:
        case "shrink":
            applyOnce = _shrinkOnce
        case "thicken":
            applyOnce = _thickenOnce
        case _:
            raise ValueError(
                f"unsupported operation {operation!r}, only 'shrink' and 'thicken'"
            )
    bw = np.asarray(BW) != 0
    iteration = 0
    while iteration < n:
        last = bw.copy()
        bw = applyOnce(bw)
        iteration += 1
        if np.array_equal(last, bw):
            break
    return bw


def _shrinkOnce(bw: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """One 'shrink' pass of ``bwmorph``."""
    lut = np.zeros(512, dtype=np.bool_)
    lut[list(_LUT_SHRINK_TRUE)] = True
    bw = bw.copy()
    # subfields in MATLAB's order: (1:2:end, 1:2:end), (2:2:end, 2:2:end),
    # (1:2:end, 2:2:end), (2:2:end, 1:2:end), 0-based here
    for rows, cols in ((0, 0), (1, 1), (0, 1), (1, 0)):
        sub = bw & ~bwlookup(BW=bw, lut=lut)
        bw[rows::2, cols::2] = sub[rows::2, cols::2]
    return bw


# bits of the 512-entry tables lutthin1, lutthin2 and lutdiag in
# toolbox/images/images/+images/+internal/, hex of numpy.packbits
_LUT_HEX = {
    "thin1": "0000fecc0000cccc0000ff8c0000ffcc0000ffff0000ffff0000ffff0000ffff"
    "0000ffff0000c4cc0000ffff0000ffff0000ffff000044ff0000ffff0000ffff",
    "thin2": "0000ffef0000ffff0000ffaf0000ffff0000ff2f000077370000ff2f00007737"
    "0000ffff0000f7ff0000ffff0000ffff0000ff2f0000773700007f2f00007737",
    "diag": "0022ffff3032ffff0022ffff3032ffff00ffffffffffffff0022ffffffffffff"
    "0022ffff3032ffff0022ffff3032ffff00ffffff30ffffff0022ffff3032ffff",
}


def _lut(name: str) -> NDArray[np.bool_]:
    """
    512-entry ``bwlookup`` table, as MATLAB's ``lut<name>.m``.

    'dilate' (any pixel set), 'iso' (only the center set) and 'single' (exactly one
    pixel set) follow from their rule; the others are read from ``_LUT_HEX``.
    """
    index = np.arange(512)
    match name:
        case "dilate":
            return index > 0
        case "iso":
            # weight 16 is the center pixel (bwlookup)
            return index == 16
        case "single":
            return (index > 0) & (index & (index - 1) == 0)
        case _:
            pass
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(_LUT_HEX[name]), dtype=np.uint8))
    return bits.astype(np.bool_)


def _thickenOnce(bw: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """One 'thicken' pass of ``bwmorph``, as ``algbwmorph.m``."""
    iso = bwlookup(BW=bw, lut=_lut("iso"))
    if iso.any():
        growMaybe = bwlookup(BW=iso, lut=_lut("dilate"))
        oneNeighbor = bwlookup(BW=bw, lut=_lut("single"))
        bw = bw | (oneNeighbor & growMaybe)
    # thin the complement, padded with 2 foreground pixels on each side
    c = np.ones((bw.shape[0] + 4, bw.shape[1] + 4), dtype=np.bool_)
    c[2:-2, 2:-2] = ~bw
    cc = bwlookup(BW=bwlookup(BW=c, lut=_lut("thin1")), lut=_lut("thin2"))
    d = bwlookup(BW=cc, lut=_lut("diag"))
    c = (c & ~cc & d) | cc
    c[:, :2] = c[:, -2:] = True
    c[:2, :] = c[-2:, :] = True
    return ~c[2:-2, 2:-2]


def bwconncomp(BW: NDArray[Any]) -> tuple[NDArray[np.int64], int]:
    """
    Label the 8-connected objects of a 2-D binary image.

    source: ``bwconncomp(BW)`` (Image Processing Toolbox); returned as a label
    matrix instead of a CC struct

    Objects are numbered in MATLAB's order, by their first pixel in column-major
    scan, so object k here is ``CC.PixelIdxList{k + 1}`` in MATLAB.

    Parameters
    ----------
    BW : numpy.ndarray
        2-D binary image

    Returns
    -------
    tuple of numpy.ndarray and int
        label matrix (0 background, objects 1..n) and the number of objects n
    """
    BW = np.asarray(BW) != 0
    # label the transpose: its raster order is MATLAB's column-major order
    L = cast("NDArray[np.int64]", label(BW.T, connectivity=2)).T.astype(np.int64)
    return L, int(L.max())


# 8-neighbour offsets (row, column), clockwise from north
_MOORE = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


# 4-neighbour offsets (row, column), clockwise from north
_VON_NEUMANN = ((-1, 0), (0, 1), (1, 0), (0, -1))


def _traceBoundary(mask: NDArray[np.bool_], conn: int = 8) -> NDArray[np.int64]:
    """
    Trace the closed outer boundary of the first object in column-major order.

    Moore-neighbour tracing (4-neighbour tracing for ``conn=4``), clockwise, from the
    topmost pixel of the leftmost column; it stops when it is back at the start pixel
    and about to repeat its first step. Returns (row, column) pairs with the start pixel
    at both ends, also for a single pixel, as MATLAB's ``bwboundaries``.
    """
    nRows, nCols = mask.shape
    cols = np.flatnonzero(mask.any(axis=0))
    start = (int(np.flatnonzero(mask[:, cols[0]])[0]), int(cols[0]))
    neighbours = _MOORE if conn == 8 else _VON_NEUMANN
    nn = len(neighbours)

    def step(pixel: tuple[int, int], back: int) -> tuple[tuple[int, int], int] | None:
        # first foreground neighbour clockwise after the backtrack direction
        for k in range(1, nn + 1):
            d = (back + k) % nn
            r, c = pixel[0] + neighbours[d][0], pixel[1] + neighbours[d][1]
            if 0 <= r < nRows and 0 <= c < nCols and mask[r, c]:
                if nn == 4:
                    # backtrack to the pixel the trace came from
                    return (r, c), neighbours.index((pixel[0] - r, pixel[1] - c))
                pr = pixel[0] + neighbours[(d - 1) % nn][0]
                pc = pixel[1] + neighbours[(d - 1) % nn][1]
                return (r, c), neighbours.index((pr - r, pc - c))
        return None

    # the pixel west of the start is background: the trace starts from there
    first = step(start, 6 if nn == 8 else 3)
    if first is None:
        return np.array([start, start], dtype=np.int64)
    boundary = [start, first[0]]
    pixel, back = first
    while True:
        nxt = step(pixel, back)
        assert nxt is not None
        if pixel == start and nxt[0] == boundary[1]:
            break
        boundary.append(nxt[0])
        pixel, back = nxt
    return np.array(boundary, dtype=np.int64)


def _perimeterFromBoundary(B: NDArray[np.int64]) -> float:
    """MATLAB computePerimeterFromBoundary: weighted even, odd and corner steps."""
    delta = np.diff(B, axis=0) ** 2
    if delta.shape[0] <= 1:
        return 0.0
    isCorner = np.any(np.diff(np.vstack([delta, delta[:1]]), axis=0) != 0, axis=1)
    isEven = np.any(delta == 0, axis=1)
    return isEven.sum() * 0.980 + (~isEven).sum() * 1.406 - isCorner.sum() * 0.091


# MATLAB sum of a double vector adds left to right below this length, and with
# four interleaved accumulators from it on (D13)
_MATLAB_SUM_BLOCKED = 44


@njit(cache=True)
def _matlabSum1d(values: NDArray[np.float64]) -> float:
    n = values.size
    if n < _MATLAB_SUM_BLOCKED:
        total = 0.0
        for v in values:
            total += v
        return total
    acc = np.zeros(4)
    for i in range(n):
        acc[i % 4] += values[i]
    return ((acc[0] + acc[1]) + acc[2]) + acc[3]


def matlabSum(values: NDArray[Any]) -> float:
    """
    Sum a double vector in MATLAB's order, so the rounding matches.

    Measured on MATLAB R2026a (macOS arm64) against random vectors of length
    1-400: below 44 elements MATLAB adds left to right; from 44 on, element i goes
    to accumulator i % 4 and the four are added in order. numpy's pairwise sum
    differs by about 1 ulp.
    """
    return _matlabSum1d(np.ascontiguousarray(values, dtype=np.float64).ravel())


def regionprops(L: NDArray[Any], properties: Sequence[str]) -> dict[str, list[Any]]:
    """
    Measure the objects of a 2-D label matrix.

    source: ``regionprops(L, properties)`` (Image Processing Toolbox), following
    toolbox/images/images/regionprops.m for 'Area', 'Centroid', 'PixelIdxList',
    'Orientation', 'MajorAxisLength', 'MinorAxisLength', 'Perimeter' and
    'Circularity'

    Coordinates are 0-based: 'Centroid' is (x, y) = (column, row) and
    'PixelIdxList' holds column-major flat indices, both MATLAB's minus 1. The moments are taken in MATLAB's 1-based coordinates so
    the floating-point results match. 'Perimeter' traces the outer boundary of
    each object as MATLAB does, not skimage's estimator.

    Parameters
    ----------
    L : numpy.ndarray
        2-D label matrix; object k has label k, 0 is background
    properties : sequence of str
        property names

    Returns
    -------
    dict
        property name -> list with one value per label 1..max(L)
    """
    L = np.asarray(L)
    nRows = L.shape[0]
    nObjects = int(L.max()) if L.size else 0
    # column-major order of all pixels, grouped by label
    order = np.argsort(L.ravel(order="F"), kind="stable")
    labelsF = L.ravel(order="F")[order]
    bounds = np.searchsorted(labelsF, np.arange(1, nObjects + 2))
    stats: dict[str, list[Any]] = {name: [] for name in properties}
    for k in range(nObjects):
        idxF = order[bounds[k] : bounds[k + 1]]
        rows, cols = idxF % nRows, idxF // nRows
        n = idxF.size
        if "Area" in stats:
            stats["Area"].append(float(n))
        if "PixelIdxList" in stats:
            stats["PixelIdxList"].append(idxF)
        # MATLAB PixelList is [column row], 1-based
        x1 = cols.astype(np.float64) + 1
        y1 = rows.astype(np.float64) + 1
        xbar, ybar = (x1.mean(), y1.mean()) if n else (np.nan, np.nan)
        if "Centroid" in stats:
            stats["Centroid"].append(np.array([xbar - 1, ybar - 1]))
        if {"Orientation", "MajorAxisLength", "MinorAxisLength"} & set(stats):
            if n == 0:
                major = minor = orientation = 0.0
            else:
                x = x1 - xbar
                # negative: orientation is measured counterclockwise
                y = -(y1 - ybar)
                # MATLAB's summation order: numpy's pairwise sum differs by 1 ulp
                uxx = matlabSum(x**2) / n + 1 / 12
                uyy = matlabSum(y**2) / n + 1 / 12
                uxy = matlabSum(x * y) / n
                common = np.sqrt((uxx - uyy) ** 2 + 4 * uxy**2)
                major = 2 * np.sqrt(2) * np.sqrt(uxx + uyy + common)
                minor = 2 * np.sqrt(2) * np.sqrt(uxx + uyy - common)
                if uyy > uxx:
                    num = uyy - uxx + np.sqrt((uyy - uxx) ** 2 + 4 * uxy**2)
                    den = 2 * uxy
                else:
                    num = 2 * uxy
                    den = uxx - uyy + np.sqrt((uxx - uyy) ** 2 + 4 * uxy**2)
                if num == 0 and den == 0:
                    orientation = 0.0
                else:
                    # den = 0 gives atan(inf) = 90 degrees, as in MATLAB
                    with np.errstate(divide="ignore"):
                        orientation = (180 / np.pi) * np.arctan(num / den)
            for name, value in (
                ("Orientation", orientation),
                ("MajorAxisLength", major),
                ("MinorAxisLength", minor),
            ):
                if name in stats:
                    stats[name].append(float(value))
        if {"Perimeter", "Circularity"} & set(stats):
            image = np.zeros(
                (rows.max() - rows.min() + 1, cols.max() - cols.min() + 1),
                dtype=np.bool_,
            )
            image[rows - rows.min(), cols - cols.min()] = True
            p = _perimeterFromBoundary(_traceBoundary(image))
            if "Perimeter" in stats:
                stats["Perimeter"].append(p)
            if "Circularity" in stats:
                c = 4 * np.pi * n / p**2 if p else np.inf
                # MATLAB's bias correction for perimeters traced through pixel
                # centers
                r_eq = p / (2 * np.pi) + 0.5
                correction = (1 - (0.5 / r_eq)) ** 2
                # fmin: MATLAB's min skips the NaN of a single pixel (inf * 0)
                with np.errstate(invalid="ignore"):
                    stats["Circularity"].append(float(np.fmin(c * correction, 1)))
    return stats


def imclose(BW: NDArray[Any], se: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """
    Binary closing: dilation then erosion.

    source: ``imclose(BW, SE)`` (Image Processing Toolbox) for binary images

    MATLAB pads the image with background, closes, and crops, so a dilation that
    reaches past the border still holds up the erosion there. Eroding with
    either border value alone differs from MATLAB near the border (D12).

    Parameters
    ----------
    BW : numpy.ndarray
        binary image
    se : numpy.ndarray
        flat structuring element, e.g. from ``strel``

    Returns
    -------
    numpy.ndarray
        closed binary image
    """
    # wide enough that the padded edge is never within reach of the image
    pad = max(se.shape)
    padded = np.pad(np.asarray(BW) != 0, pad)
    dilated = ndi.binary_dilation(padded, structure=se, border_value=0)
    closed = ndi.binary_erosion(dilated, structure=se, border_value=0)
    return cast("NDArray[np.bool_]", closed[pad:-pad, pad:-pad])


def imopen(I: NDArray[Any], se: NDArray[np.bool_]) -> NDArray[Any]:
    """
    Grayscale opening with a flat structuring element.

    source: ``imopen(I, SE)`` (Image Processing Toolbox) for numeric and binary
    images; a 2-D ``se`` opens every plane of a 3-D stack

    Erosion pads with the largest value of the class and dilation with the
    smallest, so pixels outside the image never win, as in MATLAB.

    Parameters
    ----------
    I : numpy.ndarray
        grayscale image or (y, x, z) stack
    se : numpy.ndarray
        flat structuring element, e.g. from ``strel``

    Returns
    -------
    numpy.ndarray
        opened image, same dtype
    """
    I = np.asarray(I)
    footprint = se if I.ndim == 2 else se[:, :, np.newaxis]
    if I.dtype == np.bool_:
        # binary opening stays logical, as MATLAB's imopen(BW, SE)
        return imdilate(imerode(I, footprint), footprint)
    if np.issubdtype(I.dtype, np.integer):
        hi, lo = np.iinfo(I.dtype).max, np.iinfo(I.dtype).min
    else:
        hi, lo = np.inf, -np.inf
    eroded = ndi.grey_erosion(I, footprint=footprint, mode="constant", cval=hi)
    return ndi.grey_dilation(eroded, footprint=footprint, mode="constant", cval=lo)


def linspace(d1: float, d2: float, n: float) -> NDArray[np.float64]:
    """
    Generate n evenly spaced points from d1 to d2, rounded as MATLAB does.

    source: ``linspace(d1, d2, n)`` (MATLAB builtin)

    MATLAB floors a fractional n, computes ``d1 + (0:n-1).*(d2 - d1)/(n - 1)``
    (multiply, then divide) and sets the last point to d2. ``numpy.linspace``
    divides first, which rounds differently.

    Parameters
    ----------
    d1, d2 : float
        first and last point
    n : float
        number of points; a fractional n is floored
    """
    count = int(np.floor(n))
    if count < 1:
        return np.empty(0, dtype=np.float64)
    if count == 1:
        return np.array([d2], dtype=np.float64)
    y = d1 + np.arange(count, dtype=np.float64) * (d2 - d1) / (count - 1)
    y[-1] = d2
    return y


def nanmean(x: NDArray[Any]) -> float:
    """
    Compute the mean of the non-NaN values of a vector, NaN if there are none.

    source: ``nanmean(x)`` (Statistics Toolbox), i.e. ``mean(x, 'omitnan')``

    Sums in MATLAB's order (D13), NaN counted as 0, so the rounding matches.

    Parameters
    ----------
    x : numpy.ndarray
        vector
    """
    values = np.asarray(x, dtype=np.float64).ravel(order="F")
    isnan = np.isnan(values)
    n = int(np.sum(~isnan))
    if n == 0:
        return float("nan")
    # MATLAB sums the whole vector with NaN as 0, so the blocked summation order
    # of 44 or more values follows the original positions
    return matlabSum(np.where(isnan, 0.0, values)) / n


def nanstd(x: NDArray[Any]) -> float:
    """
    Compute the standard deviation (N - 1) of the non-NaN values of a vector.

    source: ``nanstd(x)`` (Statistics Toolbox), i.e. ``sqrt(nanvar(x))``

    0 for one value and NaN for none, as in MATLAB. Sums in MATLAB's order (D13)
    so the rounding matches.

    Parameters
    ----------
    x : numpy.ndarray
        vector
    """
    values = np.asarray(x, dtype=np.float64).ravel(order="F")
    values = values[~np.isnan(values)]
    n = values.size
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    mu = matlabSum(values) / n
    return float(np.sqrt(matlabSum(np.abs(values - mu) ** 2) / (n - 1)))


def median(x: NDArray[Any], omitnan: bool = False) -> Any:
    """
    Compute the median of a vector as MATLAB does.

    source: ``median(x)``, ``median(x, 'omitnan')``

    NaN for an empty vector or one with NaN (without omitnan). For an even count
    the two middle values ``a <= b`` are averaged as MATLAB's ``meanof``:
    ``a + (b - a)/2``, or ``(a + b)/2`` when their signs differ or one is
    infinite; numpy uses ``(a + b)/2``, which rounds differently. An integer
    vector keeps its class, with ``(b - a)/2`` rounded half away from zero
    (``median(uint16([1 4]))`` is 3); its empty median is 0, NaN cast to the
    class.

    Parameters
    ----------
    x : numpy.ndarray
        vector
    omitnan : bool, optional
        ignore NaN values, default False
    """
    values = np.asarray(x)
    if np.issubdtype(values.dtype, np.integer):
        ints = np.sort(values.ravel(order="F"))
        n = ints.size
        if n == 0:
            return values.dtype.type(0)
        half = n // 2
        if 2 * half != n:
            return ints[half]
        a, b = int(ints[half - 1]), int(ints[half])
        return values.dtype.type(a + int(matlabRound(np.array((b - a) / 2))))
    values = np.sort(values.astype(np.float64).ravel(order="F"))
    if omitnan:
        values = values[~np.isnan(values)]
    n = values.size
    # np.sort puts NaN last, as MATLAB's sort does
    if n == 0 or np.isnan(values[-1]):
        return float("nan")
    half = n // 2
    b = float(values[half])
    if 2 * half != n:
        return b
    a = float(values[half - 1])
    if np.sign(a) != np.sign(b) or np.isinf(a) or np.isinf(b):
        return (a + b) / 2
    return a + (b - a) / 2


def stretchlim(
    img: NDArray[Any], tol: float | Sequence[float] = (0.01, 0.99)
) -> NDArray[np.float64]:
    """
    Find limits to contrast stretch an image.

    source: ``stretchlim(I, TOL)`` (Image Processing Toolbox)

    TOL = (low, high) are the fractions of the image to saturate at low and high
    pixel values; a scalar means (TOL, 1 - TOL). The limits come from a 256-bin
    histogram for uint8 and a 65536-bin one otherwise; floating images are
    assumed in [0, 1] and binned to the nearest of n evenly spaced levels, as
    ``imhist`` does. Returns (0, 1) when low >= high, and the full range for a
    flat image.

    Parameters
    ----------
    img : numpy.ndarray
        uint8, uint16 or floating 2-D image, or a stack of planes along axis 2
    tol : float or sequence of float, optional
        saturation fractions, default (0.01, 0.99)

    Returns
    -------
    numpy.ndarray
        (2,) limits in [0, 1] for a 2-D image, (2, p) for p planes
    """
    tolArr = np.asarray(tol, dtype=np.float64).ravel()
    if tolArr.size == 1:
        tolArr = np.array([tolArr[0], 1 - tolArr[0]])
    elif tolArr.size == 2:
        if tolArr[0] >= tolArr[1]:
            raise ValueError("TOL(1) must be less than TOL(2).")
    else:
        raise ValueError("TOL must have 1 or 2 elements.")
    if np.any(tolArr < 0) or np.any(tolArr > 1) or np.any(np.isnan(tolArr)):
        raise ValueError("TOL must be in the range [0 1].")

    image = np.asarray(img)
    if image.ndim < 2:
        planes = image.reshape(-1, 1, 1)
    elif image.ndim == 2:
        planes = image[:, :, np.newaxis]
    else:
        planes = image
    nbins = 256 if image.dtype == np.uint8 else 65536
    tolLow, tolHigh = float(tolArr[0]), float(tolArr[1])
    p = planes.shape[2]
    if tolLow >= tolHigh:
        # no pixels would be left after saturating: MATLAB returns [0; 1]
        lowhigh = np.tile(np.array([[0.0], [1.0]]), (1, p))
    else:
        ilowhigh = np.zeros((2, p), dtype=np.float64)
        for i in range(p):
            N = imhist(planes[:, :, i], nbins)
            # cumulative distribution function
            cdf = np.cumsum(N) / np.sum(N)
            ilow = int(np.flatnonzero(cdf > tolLow)[0]) + 1
            ihigh = int(np.flatnonzero(cdf >= tolHigh)[0]) + 1
            # equal limits could happen if img is flat
            ilowhigh[:, i] = [1, nbins] if ilow == ihigh else [ilow, ihigh]
        lowhigh = (ilowhigh - 1) / (nbins - 1)
    return lowhigh[:, 0] if image.ndim < 3 else lowhigh


def imhist(values: NDArray[Any], nbins: int) -> NDArray[np.float64]:
    """
    Histogram counts of image values as ``imhist(I, n)`` bins them.

    source: ``imhist(I, n)`` (Image Processing Toolbox)

    Integer values (int16 shifted by 32768) go to bin ``floor(x * (n - 1) / top +
    0.5)``, top 255 for 8-bit and 65535 for 16-bit classes, as MATLAB's ``imhistc``:
    one bin per value for n = 256 (uint8) or 65536; floating values to the
    nearest of n evenly spaced levels in [0, 1].
    """
    flat = np.asarray(values).ravel(order="F")
    if (
        flat.dtype.kind == "u"
        and flat.dtype.itemsize <= 2
        and flat.size >= _SEARCHSORTED_PARALLEL
    ):
        top = 255 if flat.dtype.itemsize == 1 else 65535
        return _imhistInteger(flat, nbins, top)
    if np.issubdtype(flat.dtype, np.integer):
        shifted = flat.astype(np.int64)
        if flat.dtype == np.int16:
            shifted = shifted + 32768
        top = 255 if flat.dtype.itemsize == 1 else 65535
        if nbins == top + 1:
            bins = shifted
        else:
            bins = np.floor(shifted * ((nbins - 1) / top) + 0.5).astype(np.int64)
    else:
        # nearest of nbins levels in [0, 1]
        scaled = np.clip(flat.astype(np.float64), 0.0, 1.0) * (nbins - 1)
        bins = np.floor(scaled + 0.5).astype(np.int64)
    return np.bincount(bins, minlength=nbins).astype(np.float64)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _imhistInteger(flat: NDArray[Any], nbins: int, top: int) -> NDArray[np.float64]:
    """Imhist of uint8/uint16 values: per-thread counts, then their sum."""
    chunks = 64
    step = (flat.size + chunks - 1) // chunks
    partial = np.zeros((chunks, nbins), dtype=np.int64)
    scale = (nbins - 1) / top
    for t in prange(chunks):
        for i in range(t * step, min((t + 1) * step, flat.size)):
            v = np.int64(flat[i])
            b = v if nbins == top + 1 else np.int64(np.floor(v * scale + 0.5))
            partial[t, b] += 1
    return partial.sum(axis=0).astype(np.float64)


# integer classes imadjust and im2double handle: class -> (offset, range)
_INT_RANGES: dict[np.dtype[Any], tuple[float, float]] = {
    np.dtype(np.uint8): (0.0, 255.0),
    np.dtype(np.uint16): (0.0, 65535.0),
    np.dtype(np.int16): (32768.0, 65535.0),
}
# imadjust adjusts integer images with more pixels than this through a lookup table
_IMADJUST_LUT_PIXELS = 65536


def _changeClass(x: NDArray[np.float64], dtype: np.dtype[Any]) -> NDArray[Any]:
    """Convert doubles in [0, 1] to dtype as im2uint8, im2uint16, im2int16 do."""
    if dtype not in _INT_RANGES:
        return x.astype(dtype)
    offset, scale = _INT_RANGES[dtype]
    # clip, scale and round halves up; NaN becomes 0
    scaled = np.floor(np.clip(np.nan_to_num(x, nan=0.0), 0.0, 1.0) * scale + 0.5)
    return (scaled - offset).astype(dtype)


def imadjust(
    img: NDArray[Any], lowhigh: Sequence[float] | NDArray[Any] | None = None
) -> NDArray[Any]:
    """
    Map intensities between low and high to the full range of the class.

    source: ``imadjust(I, [LOW_IN; HIGH_IN])`` (Image Processing Toolbox)

    Values below LOW_IN and above HIGH_IN are clipped. Output limits are
    [0, 1] and gamma is 1, MATLAB's defaults; only grayscale images are
    handled. Integer images with more than 65536 pixels go through a lookup
    table of ``linspace(0, 1, n)`` levels, smaller ones through ``im2double``,
    as in ``imadjust.m``.

    Parameters
    ----------
    img : numpy.ndarray
        2-D uint8, uint16, int16, single or double image
    lowhigh : sequence of float, optional
        (LOW_IN, HIGH_IN) in [0, 1]; default ``stretchlim(img)``

    Returns
    -------
    numpy.ndarray
        adjusted image of the input class

    Raises
    ------
    ValueError
        if LOW_IN >= HIGH_IN or a limit is outside [0, 1]
    """
    image = np.asarray(img)
    limits = (
        stretchlim(image)
        if lowhigh is None
        else np.asarray(lowhigh, dtype=np.float64).ravel()
    )
    if limits.size != 2:
        raise ValueError("[LOW_IN; HIGH_IN] must be a 2-element vector.")
    low, high = float(limits[0]), float(limits[1])
    if low >= high:
        raise ValueError("LOW_IN must be less than HIGH_IN.")
    if min(low, high) < 0 or max(low, high) > 1:
        raise ValueError("LOW_IN, HIGH_IN must be in the range [0.0, 1.0].")

    def adjust(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # adjustArray with gamma 1 and output range [0, 1]
        return (np.clip(x, low, high) - low) / (high - low)

    if image.dtype in _INT_RANGES and image.size > _IMADJUST_LUT_PIXELS:
        offset, scale = _INT_RANGES[image.dtype]
        lut = _changeClass(adjust(linspace(0.0, 1.0, scale + 1)), image.dtype)
        return lut[image.astype(np.int64) + int(offset)]
    if image.dtype in _INT_RANGES:
        offset, scale = _INT_RANGES[image.dtype]
        return _changeClass(
            adjust((image.astype(np.float64) + offset) / scale), image.dtype
        )
    return _changeClass(adjust(image.astype(np.float64)), image.dtype)


def histc(x: NDArray[Any], edges: NDArray[Any]) -> NDArray[np.float64]:
    """
    Count the values of a vector per bin, as MATLAB's histc does.

    source: ``histc(x, edges)``

    Bin k counts edges[k] <= x < edges[k + 1]; the last bin counts the values
    equal to edges[-1]. Values outside the edges and NaN are not counted.

    Parameters
    ----------
    x : numpy.ndarray
        vector
    edges : numpy.ndarray
        monotonically nondecreasing bin edges

    Returns
    -------
    numpy.ndarray
        counts, one per edge, as doubles
    """
    values = np.asarray(x, dtype=np.float64).ravel(order="F")
    edgeArr = np.asarray(edges, dtype=np.float64).ravel(order="F")
    n = edgeArr.size
    counts = np.zeros(n, dtype=np.float64)
    if n == 0:
        return counts
    values = values[~np.isnan(values)]
    k = _searchsorted(edgeArr, values, side="right") - 1
    inside = (k >= 0) & (k < n - 1)
    np.add.at(counts, k[inside], 1.0)
    counts[-1] += np.sum(values == edgeArr[-1])
    return counts


def medfilt2(
    A: NDArray[Any], mn: Sequence[int] = (3, 3), padopt: str = "zeros"
) -> NDArray[Any]:
    """
    Median of each m x n neighborhood.

    source: ``medfilt2(A, [m n], padopt)`` (Image Processing Toolbox)

    The neighborhood of a pixel spans rows -(c - 1) .. m - c around it, c =
    floor((m + 1) / 2) as in MATLAB's ``ordfilt2`` (the same for columns), so an even
    size reaches one further down and right than up and left. For an even m * n the
    median is the mean of the two middle values, rounded back to an integer class as
    MATLAB's ``imlincomb`` does.

    Parameters
    ----------
    A : numpy.ndarray
        2-D image
    mn : sequence of int
        neighborhood size [m n], default [3 3]
    padopt : str, optional
        "zeros" (default), "symmetric" (mirror the image at its edge) or
        "indexed" (pad with 1 for a double or single image, 0 otherwise)

    Returns
    -------
    numpy.ndarray
        filtered image with the shape and dtype of ``A``
    """
    A = np.asarray(A)
    m, k = (int(s) for s in np.asarray(mn).ravel())
    match padopt:
        case "zeros":
            pad: dict[str, Any] = {"mode": "constant", "cval": 0}
        case "indexed":
            pad = {"mode": "constant", "cval": 1 if A.dtype.kind == "f" else 0}
        case "symmetric":
            # scipy's "reflect" repeats the edge pixel, as MATLAB's 'symmetric'
            pad = {"mode": "reflect"}
        case _:
            raise ValueError(f"unknown padopt {padopt!r}")
    # MATLAB's window spans rows -(c - 1) .. m - c around a pixel, c = floor((m + 1) / 2)
    cm, ck = (m + 1) // 2, (k + 1) // 2
    widths = ((cm - 1, m - cm), (ck - 1, k - ck))
    work = A.view(np.uint8) if A.dtype == np.bool_ else A
    if pad["mode"] == "reflect":
        # numpy's "symmetric" repeats the edge pixel, as MATLAB's 'symmetric'
        P = np.pad(work, widths, mode="symmetric")
    else:
        P = np.pad(work, widths, mode="constant", constant_values=pad["cval"])
    n = m * k
    lo, hi = _windowOrderStats(np.ascontiguousarray(P), m, k, n // 2 - (n % 2 == 0))
    if n % 2 == 1:
        return lo.view(np.bool_) if A.dtype == np.bool_ else lo
    # even count: mean of the order statistics n / 2 and n / 2 + 1 (1-based)
    if A.dtype == np.bool_:
        return (lo | hi).view(np.bool_)
    mean = 0.5 * lo.astype(np.float64) + 0.5 * hi.astype(np.float64)
    return matlabCast(x=mean, dtype=A.dtype)


# windows up to this many pixels are sorted by insertion, larger ones by np.sort
_MEDFILT_INSERTION = 64


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _windowOrderStats(
    P: NDArray[Any], m: int, k: int, rank: int
) -> tuple[NDArray[Any], NDArray[Any]]:
    """
    Order statistics rank and rank + 1 (0-based) of each m x k window of padded P.

    Window (r, c) is P[r:r + m, c:c + k]; its values are sorted in a buffer. NaN sorts
    last, as numpy's sort.
    """
    rows, cols = P.shape[0] - m + 1, P.shape[1] - k + 1
    lo = np.empty((rows, cols), dtype=P.dtype)
    hi = np.empty((rows, cols), dtype=P.dtype)
    n = m * k
    for r in prange(rows):
        window = np.empty(n, dtype=P.dtype)
        for c in range(cols):
            for i in range(m):
                for j in range(k):
                    window[i * k + j] = P[r + i, c + j]
            if n <= _MEDFILT_INSERTION:
                # insertion sort; NaN last
                for a in range(1, n):
                    v = window[a]
                    b = a - 1
                    while b >= 0 and (
                        window[b] > v or (window[b] != window[b] and v == v)
                    ):
                        window[b + 1] = window[b]
                        b -= 1
                    window[b + 1] = v
            else:
                window.sort()
            lo[r, c] = window[rank]
            hi[r, c] = window[min(rank + 1, n - 1)]
    return lo, hi


def pinv(A: NDArray[Any]) -> NDArray[np.float64]:
    """
    Moore-Penrose pseudoinverse with MATLAB's default tolerance.

    source: ``pinv(A)`` (MATLAB builtin, matfun/pinv.m)

    Singular values at or below ``max(size(A)) * eps(s(1))`` count as zero, and
    the result is ``(V ./ s) * U'``. ``numpy.linalg.pinv`` uses a relative
    cutoff of 1e-15 (numpy < 2) and computes ``V @ (U.T / s)``, which rounds
    differently in the last bits.

    Parameters
    ----------
    A : numpy.ndarray
        2-D matrix

    Returns
    -------
    numpy.ndarray
        pseudoinverse with the shape of ``A.T``
    """
    A = np.asarray(A, dtype=np.float64)
    if A.size == 0:
        return np.zeros((A.shape[1], A.shape[0]), dtype=np.float64)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if np.isnan(s[0]):
        return np.full((A.shape[1], A.shape[0]), np.nan, dtype=np.float64)
    tol = max(A.shape) * np.spacing(s[0])
    r = int(np.count_nonzero(s > tol))
    return (Vt[:r].T / s[:r]) @ U[:, :r].T


def _labelColumnMajor(BW: NDArray[np.bool_], conn: int) -> NDArray[np.int64]:
    """Label as ``bwlabel(BW, conn)``: objects numbered by first pixel, column-major."""
    # label the transpose: its raster order is MATLAB's column-major order
    L = label(BW.T, connectivity=2 if conn == 8 else 1)
    return np.asarray(L, dtype=np.int64).T


def imclearborder(BW: NDArray[Any], conn: int = 8) -> NDArray[np.bool_]:
    """
    Remove the objects of a binary image that touch the image border.

    source: ``imclearborder(BW, conn)`` (Image Processing Toolbox) for binary
    images; MATLAB's grayscale route is not ported

    Parameters
    ----------
    BW : numpy.ndarray
        2-D binary image
    conn : int
        4 or 8, the connectivity of the objects

    Returns
    -------
    numpy.ndarray
        binary image without the border objects
    """
    BW = np.asarray(BW) != 0
    L = _labelColumnMajor(BW, conn)
    border = np.unique(np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]]))
    return BW & ~np.isin(L, border[border > 0])


def bwboundaries(
    BW: NDArray[Any],
) -> tuple[list[NDArray[np.int64]], NDArray[np.int64], int, NDArray[np.bool_]]:
    """
    Trace the boundaries of the objects and holes of a binary image.

    source: ``[B, L, N, A] = bwboundaries(BW)`` (Image Processing Toolbox), following
    toolbox/images/images/bwboundaries.m with 8-connected objects and 'holes'

    Objects are the 8-connected components, numbered in column-major order; holes are
    the 4-connected background components that do not touch the border, numbered
    the same way after the objects. Each boundary is traced clockwise from the
    topmost pixel of its leftmost column and ends at its start pixel. The parent of
    a hole is the object holding the pixel west of the hole's start pixel, and the
    parent of an object is the hole holding the pixel west of its start pixel (none
    for the outer background). MATLAB tests the start point of each boundary for
    being inside the others with ``inpolygon``; on 300 random masks both give the
    same ``A``.

    Parameters
    ----------
    BW : numpy.ndarray
        2-D binary image

    Returns
    -------
    tuple
        B: (row, column) boundary pixels per object, then per hole, 0-based;
        L: label matrix, objects 1..N and holes N+1..;
        N: number of objects;
        A: square adjacency, ``A[child, parent]`` for each directly nested boundary
    """
    BW = np.asarray(BW) != 0
    L = _labelColumnMajor(BW, 8)
    N = int(L.max())
    holeLabels = _labelColumnMajor(imclearborder(~BW, conn=4), 4)
    nHoles = int(holeLabels.max())
    # trace each object and hole inside its bounding box, offset back to the image
    B = [
        _traceBoundary(np.equal(L[box], k), conn=8)
        + np.array([box[0].start, box[1].start], dtype=np.int64)
        for k, box in enumerate(ndi.find_objects(L), start=1)
        if box is not None
    ]
    B += [
        _traceBoundary(np.equal(holeLabels[box], k), conn=4)
        + np.array([box[0].start, box[1].start], dtype=np.int64)
        for k, box in enumerate(ndi.find_objects(holeLabels), start=1)
        if box is not None
    ]
    A = np.zeros((N + nHoles, N + nHoles), dtype=np.bool_)
    # every boundary starts at its leftmost column, so its west neighbour is outside it
    paddedL = np.pad(L, 1)
    paddedHoles = np.pad(holeLabels, 1)
    for k, b in enumerate(B):
        row, col = b[0] + 1
        if k < N:
            hole = paddedHoles[row, col - 1]
            if hole:
                A[k, N + hole - 1] = True
        else:
            A[k, paddedL[row, col - 1] - 1] = True
    L = L + (holeLabels != 0) * N + holeLabels
    return B, L, N, A


def boundarymask(L: NDArray[Any], conn: int = 8) -> NDArray[np.bool_]:
    """
    Mark the pixels of a label matrix that border another label.

    source: ``boundarymask(L, conn)`` (Image Processing Toolbox):
    ``(imdilate(L, se) > L) | (imerode(L, se) < L)``

    Parameters
    ----------
    L : numpy.ndarray
        2-D label matrix
    conn : int
        4 or 8

    Returns
    -------
    numpy.ndarray
        binary image
    """
    L = np.asarray(L)
    se = np.ones((3, 3), dtype=np.bool_)
    if conn == 4:
        se[[0, 0, 2, 2], [0, 2, 0, 2]] = False
    if L.ndim != 2:
        # repeating the edge pixels leaves the 3x3 maximum and minimum unchanged, as
        # MATLAB's padding with -Inf and Inf does
        dilated = ndi.grey_dilation(L, footprint=se, mode="nearest")
        eroded = ndi.grey_erosion(L, footprint=se, mode="nearest")
        return (dilated > L) | (eroded < L)
    # a pixel is on a boundary when a neighbor in se differs from it, i.e. the
    # neighborhood maximum is larger or the minimum smaller
    return _differsFromNeighbor(np.ascontiguousarray(L), se)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _differsFromNeighbor(L: NDArray[Any], se: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Mark pixels with a neighbor in se, inside the image, above or below them."""
    nr, nc = L.shape
    out = np.zeros((nr, nc), dtype=np.bool_)
    for r in prange(nr):
        for c in range(nc):
            v = L[r, c]
            for dr in range(3):
                for dc in range(3):
                    rr, cc = r + dr - 1, c + dc - 1
                    inside = se[dr, dc] and 0 <= rr < nr and 0 <= cc < nc
                    if inside and (L[rr, cc] > v or L[rr, cc] < v):
                        out[r, c] = True
    return out


def colon(a: float, d: float, b: float) -> NDArray[np.float64]:
    """
    MATLAB's ``a:d:b`` for doubles.

    source: the colon operator (MATLAB builtin), as Cleve Moler's ``colonop.m``
    ("Approximating the colon operator", MATLAB blog, 2019)

    The number of steps is rounded with a tolerance of 2 eps, the last value is
    ``b`` when it is within that tolerance, and the vector is filled from both
    ends, so ``0:0.1:1`` ends exactly at 1. An infinite step gives ``a`` alone.

    Parameters
    ----------
    a, d, b : float
        start, step, end

    Returns
    -------
    numpy.ndarray
        row of values
    """
    if math.isnan(a) or math.isnan(d) or math.isnan(b):
        return np.array([np.nan])
    if d == 0 or (a < b and d < 0) or (b < a and d > 0):
        return np.zeros(0)
    if math.isinf(d):
        return np.array([a], dtype=np.float64)
    tol = 2.0 * np.finfo(np.float64).eps * max(abs(a), abs(b))
    sig = math.copysign(1.0, d)
    if a == math.floor(a) and d == 1:
        n = math.floor(b) - a
    elif a == math.floor(a) and d == math.floor(d):
        q = math.floor(a / d)
        r = a - q * d
        n = math.floor((b - r) / d) - q
    else:
        n = float(matlabRound(np.array((b - a) / d)))
        if sig * (a + n * d - b) > tol:
            n -= 1
    n = int(n)
    c = a + n * d
    if sig * (c - b) > -tol:
        c = b
    v = np.zeros(n + 1)
    k = np.arange(n // 2 + 1, dtype=np.float64)
    v[: n // 2 + 1] = a + k * d
    v[n - np.arange(n // 2 + 1)] = c - k * d
    if n % 2 == 0:
        v[n // 2] = (a + c) / 2
    return v


def convhull(x: NDArray[Any], y: NDArray[Any]) -> NDArray[np.int64]:
    """
    Find the indices of the convex hull vertices of a set of points.

    source: ``K = convhull(x, y)`` (MATLAB builtin), with its default 'Simplify'
    false: points on a hull edge are included

    Andrew's monotone chain for the corners, then the points on each edge in order.
    The hull is counterclockwise, starts at its lowest index and is closed (the first
    index is repeated at the end). Of points with equal coordinates the first is
    used. Matches MATLAB on the ``convhull_*`` parity cases.

    Parameters
    ----------
    x, y : numpy.ndarray
        point coordinates

    Returns
    -------
    numpy.ndarray
        0-based point indices
    """
    pts = np.column_stack([np.ravel(x), np.ravel(y)]).astype(np.float64)
    # sort by x, then y; a stable sort keeps the first of equal points first
    order = np.lexsort((np.arange(len(pts)), pts[:, 1], pts[:, 0]))
    # equal points are next to each other after the sort; NaN never equals
    sp = pts[order]
    repeat = np.zeros(order.size, dtype=np.bool_)
    repeat[1:] = (sp[1:, 0] == sp[:-1, 0]) & (sp[1:, 1] == sp[:-1, 1])
    unique = order[~repeat].astype(np.int64)
    if unique.size < 3:
        return np.array([*unique, unique[0]], dtype=np.int64)
    hull = _monotoneHull(np.ascontiguousarray(pts), unique)
    first = int(np.argmin(hull))
    hull = np.concatenate([hull[first:], hull[:first]])
    return np.append(hull, hull[0]).astype(np.int64)


@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _crossAt(pts: NDArray[np.float64], o: int, p: int, q: int) -> float:
    """_cross of the points with indices o, p, q."""
    return (pts[p, 0] - pts[o, 0]) * (pts[q, 1] - pts[o, 1]) - (
        pts[p, 1] - pts[o, 1]
    ) * (pts[q, 0] - pts[o, 0])


@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _hullChain(
    pts: NDArray[np.float64], indices: NDArray[np.int64]
) -> NDArray[np.int64]:
    """One monotone chain: drop points that do not turn left."""
    hull = np.empty(indices.size, dtype=np.int64)
    h = 0
    for i in indices:
        while h >= 2 and _crossAt(pts, hull[h - 2], hull[h - 1], i) <= 0:
            h -= 1
        hull[h] = i
        h += 1
    return hull[:h]


@njit(cache=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _monotoneHull(
    pts: NDArray[np.float64], unique: NDArray[np.int64]
) -> NDArray[np.int64]:
    """
    Counterclockwise hull of the sorted unique points, with the points on its edges.

    Andrew's monotone chain gives the corners; each edge then gets the points on it,
    ordered by their projection on the edge (stable, so ties keep sort order).
    """
    lower = _hullChain(pts, unique)
    upper = _hullChain(pts, unique[::-1].copy())
    corners = np.concatenate((lower[:-1], upper[:-1]))
    # all points collinear: each lies on both edges
    out = np.empty(2 * unique.size + corners.size, dtype=np.int64)
    h = 0
    between = np.empty(unique.size, dtype=np.int64)
    key = np.empty(unique.size, dtype=np.float64)
    for e in range(corners.size):
        start, end = corners[e], corners[(e + 1) % corners.size]
        px, py, qx, qy = pts[start, 0], pts[start, 1], pts[end, 0], pts[end, 1]
        nb = 0
        for i in unique:
            if i in (start, end) or _crossAt(pts, start, end, i) != 0:
                continue
            if min(px, qx) <= pts[i, 0] <= max(px, qx) and min(py, qy) <= pts[
                i, 1
            ] <= max(py, qy):
                between[nb] = i
                key[nb] = (pts[i, 0] - px) * (qx - px) + (pts[i, 1] - py) * (qy - py)
                nb += 1
        out[h] = start
        h += 1
        for k in np.argsort(key[:nb], kind="mergesort"):
            out[h] = between[k]
            h += 1
    return out[:h]


def inpolygon(
    xq: NDArray[Any], yq: NDArray[Any], xv: NDArray[Any], yv: NDArray[Any]
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Test which query points lie inside or on the edge of a polygon.

    source: ``[in, on] = inpolygon(xq, yq, xv, yv)`` (MATLAB builtin)

    Nonzero winding rule, so the overlap of a self-intersecting polygon counts as
    inside (MATLAB's rule on the ``inpolygon_*`` parity cases); points on an edge
    or vertex count as inside. The polygon is closed implicitly.

    Parameters
    ----------
    xq, yq : numpy.ndarray
        query points
    xv, yv : numpy.ndarray
        polygon vertices

    Returns
    -------
    tuple of numpy.ndarray
        in (inside or on the edge) and on (on the edge), shaped as xq
    """
    xq = np.asarray(xq, dtype=np.float64)
    yq = np.asarray(yq, dtype=np.float64)
    x0 = np.ravel(np.asarray(xv, dtype=np.float64))
    y0 = np.ravel(np.asarray(yv, dtype=np.float64))
    inside, on = _windingTest(
        np.ascontiguousarray(xq).ravel(), np.ascontiguousarray(yq).ravel(), x0, y0
    )
    return inside.reshape(xq.shape), on.reshape(xq.shape)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _windingTest(
    px: NDArray[np.float64],
    py: NDArray[np.float64],
    x0: NDArray[np.float64],
    y0: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Inside (nonzero winding or on an edge) and on-edge flags per query point."""
    inside = np.zeros(px.size, dtype=np.bool_)
    on = np.zeros(px.size, dtype=np.bool_)
    n = x0.size
    for i in prange(px.size):
        winding = 0
        onEdge = False
        for k in range(n):
            x1, y1 = x0[(k + 1) % n], y0[(k + 1) % n]
            cross = (x1 - x0[k]) * (py[i] - y0[k]) - (y1 - y0[k]) * (px[i] - x0[k])
            if (
                cross == 0
                and min(x0[k], x1) <= px[i] <= max(x0[k], x1)
                and min(y0[k], y1) <= py[i] <= max(y0[k], y1)
            ):
                onEdge = True
            # upward edges with the point on their left wind +1, downward ones on
            # their right -1
            if y0[k] <= py[i] < y1 and cross > 0:
                winding += 1
            elif y1 <= py[i] < y0[k] and cross < 0:
                winding -= 1
        on[i] = onEdge
        inside[i] = onEdge or winding != 0
    return inside, on


def polyarea(x: NDArray[Any], y: NDArray[Any]) -> float:
    """
    Area of a polygon.

    source: ``polyarea(x, y)`` (MATLAB builtin), ``polyarea.m``:
    ``abs(sum((x([2:n 1]) - x) .* (y([2:n 1]) + y)))/2``, summed in MATLAB's order
    """
    x = np.ravel(np.asarray(x, dtype=np.float64))
    y = np.ravel(np.asarray(y, dtype=np.float64))
    return abs(matlabSum((np.roll(x, -1) - x) * (np.roll(y, -1) + y))) / 2


def corrcoef(x: NDArray[Any], y: NDArray[Any] | None = None) -> NDArray[np.float64]:
    """
    Correlation coefficients of the columns of x, or of x(:) and y(:).

    source: ``corrcoef(x)`` and ``corrcoef(x, y)`` (MATLAB builtin), ``correl`` in
    ``corrcoef.m``: ``cov`` (``xc' * xc / (n - 1)`` of the centered columns), then
    ``r ./ d ./ d'`` with d the standard deviations, symmetrized, clipped to [-1, 1],
    with the sign of the diagonal on the diagonal (D44)

    The column means and the products of ``cov`` are summed in order (``matlabSum``);
    numpy's BLAS products differ from MATLAB's in the last bits. NaN propagates, as
    with MATLAB's default 'Rows' 'all'.

    Parameters
    ----------
    x : numpy.ndarray
        observations x variables, or a vector
    y : numpy.ndarray, optional
        second variable; x and y are then flattened column-major

    Returns
    -------
    numpy.ndarray
        variables x variables correlation coefficients
    """
    x = np.asarray(x, dtype=np.float64)
    if y is not None:
        x = np.column_stack(
            [x.ravel(order="F"), np.asarray(y, dtype=np.float64).ravel(order="F")]
        )
    elif x.ndim == 1 or x.shape[0] == 1:
        # a vector is one variable
        x = x.reshape(-1, 1)
    n, m = x.shape
    mu = np.array([matlabSum(x[:, j]) for j in range(m)]) / n
    xc = x - mu
    c = np.array(
        [[matlabSum(xc[:, i] * xc[:, j]) for j in range(m)] for i in range(m)]
    ) / (n - 1)
    # sqrt first to avoid under/overflow
    d = np.sqrt(np.diag(c))
    r = c / d[:, None] / d[None, :]
    r = (r + r.T) / 2
    clip = np.abs(r) > 1
    r[clip] = np.sign(r[clip])
    np.fill_diagonal(r, np.sign(np.diag(r)))
    return r


def _binpicker(xmin: float, xmax: float, nbins: int) -> NDArray[np.float64]:
    """
    Bin edges for nbins bins spanning [xmin, xmax], rounded as MATLAB rounds them.

    source: ``matlab.internal.math.binpicker(xmin, xmax, nbins, xrange/nbins)``
    """
    realmax = np.finfo(np.float64).max
    xscale = max(abs(xmin), abs(xmax))
    xrange = xmax - xmin
    rawBinWidth = max(xrange / nbins, float(np.spacing(xscale)))
    if xrange > max(np.sqrt(np.spacing(1.0)) * xscale, np.finfo(np.float64).tiny):
        powOfTen = 10.0 ** np.floor(np.log10(rawBinWidth))  # next lower power of 10
        relSize = rawBinWidth / powOfTen  # guaranteed in [1, 10)
        binWidth = powOfTen * np.floor(relSize)
        leftEdge = max(min(binWidth * np.floor(xmin / binWidth), xmin), -realmax)
        if nbins > 1:
            ll = (xmax - leftEdge) / nbins  # binWidth lower bound, xmax
            ul = (xmax - leftEdge) / (nbins - 1)  # binWidth upper bound
            p10 = 10.0 ** np.floor(np.log10(ul - ll))
            binWidth = p10 * np.ceil(ll / p10)  # binWidth-ll < p10 <= ul-ll
        rightEdge = min(max(leftEdge + nbins * binWidth, xmax), realmax)
    else:
        # the data are nearly constant
        binRange = max(1.0, np.ceil(nbins * np.spacing(xscale)))
        leftEdge = np.floor(2 * (xmin - binRange / 4)) / 2
        rightEdge = np.ceil(2 * (xmax + binRange / 4)) / 2
        binWidth = (rightEdge - leftEdge) / nbins
    if not np.isfinite(binWidth):
        return linspace(leftEdge, rightEdge, nbins + 1)
    inner = leftEdge + np.arange(1, nbins, dtype=np.float64) * binWidth
    return np.concatenate(([leftEdge], inner, [rightEdge]))


def _num2strValue(v: float, fmt: str) -> str:
    """One value as MATLAB's sprintf prints it, with Inf, -Inf and NaN."""
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return fmt % v


def _num2strField(v: float, width: int, conversion: str) -> str:
    """One value in a field of width, as MATLAB's sprintf prints Inf, -Inf and NaN."""
    if np.isnan(v):
        return "NaN".rjust(width)
    if np.isinf(v):
        return ("Inf" if v > 0 else "-Inf").rjust(width)
    return f"%{width}{conversion}" % v


def _strtrimRows(rows: list[str]) -> list[str]:
    """Pad rows to one length and drop the blank columns at both ends (strtrim)."""
    width = max(len(r) for r in rows)
    rows = [r.ljust(width) for r in rows]
    lead = min(len(r) - len(r.lstrip()) for r in rows)
    trail = min(len(r) - len(r.rstrip()) for r in rows)
    return [r[lead : width - trail] for r in rows]


def num2str(x: float | Sequence[float] | NDArray[Any]) -> str:
    """
    Convert a number or a matrix of numbers to text, as MATLAB's ``num2str(x)``.

    source: ``num2str(x)`` and ``int2str`` (MATLAB, strfun/num2str.m and int2str.m)

    Integer values (MATLAB's int2str route): a scalar in full; otherwise every
    value right-aligned in ``floor(log10(max|x|)) + 3`` characters, e.g. ``[1250
    1260]`` -> ``'1250  1260'``. Other values: ``'%{d+7}.{d}g'`` per value, d =
    ``min(12, max(1, floor(log10(max|x|)) + 1)) + 4``, with a space inserted where
    a negative value runs into the one before it (convertUsingRecycledSprintf).
    The rows of a matrix are padded to one length and the blank columns at both
    ends removed, as MATLAB's character matrix; they are joined by newlines.
    """
    values = np.asarray(x, dtype=np.float64)
    if values.ndim > 2:
        raise ValueError("num2str takes a scalar, vector or matrix")
    values = np.atleast_2d(values) + 0  # a vector is a row; remove negative zero
    if values.size == 0:
        return ""
    finite = np.where(np.isfinite(values), values, 314)
    xmax = float(np.max(np.abs(finite)))
    integer = bool(np.all(np.isnan(values) | (values == np.trunc(values))))
    if integer and np.spacing(xmax) <= 1:
        if values.size == 1:
            return _num2strValue(float(values.flat[0]), "%.0f")
        width = 3 if xmax == 0 else math.floor(math.log10(xmax)) + 3
        rows = [
            "".join(_num2strField(float(v), width, ".0f") for v in row)
            for row in values
        ]
        return "\n".join(_strtrimRows(rows))
    d = 1 if xmax == 0 else min(12, max(1, math.floor(math.log10(xmax)) + 1))
    d += 4
    if values.size == 1:
        return _num2strValue(float(values.flat[0]), f"%.{d}g")
    rows = []
    pads: set[int] = set()
    for row in values:
        text = "".join(_num2strField(float(v), d + 7, f".{d}g") for v in row)
        rows.append(text)
        # a negative value that fills its field runs into the one before: MATLAB
        # inserts a space column after that character, in every row
        if row.size > 1 and np.any(row < 0):
            pads.update(m.start() for m in re.finditer(r"[^\sEe]-", text))
    width = max(len(r) for r in rows)
    rows = [r.ljust(width) for r in rows]
    for pad in sorted(pads, reverse=True):
        rows = [r[: pad + 1] + " " + r[pad + 1 :] for r in rows]
    return "\n".join(_strtrimRows(rows))


# below this many queries numpy's searchsorted is as fast as the numba kernel
_SEARCHSORTED_PARALLEL = 10_000


def _searchsorted(
    a: NDArray[Any], v: NDArray[Any], side: Literal["left", "right"] = "left"
) -> NDArray[np.int64]:
    """
    ``np.searchsorted(a, v, side)`` on float64, with many queries in parallel.

    A binary search per query (``_searchsortedKernel``, numba) for large v: numpy
    searches unsorted queries one by one; same indices, NaN sorting last.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if v.size < _SEARCHSORTED_PARALLEL:
        return np.searchsorted(a, v, side=side).astype(np.int64)
    out = _searchsortedKernel(a, np.ascontiguousarray(v).ravel(), side == "right")
    return out.reshape(v.shape)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _searchsortedKernel(
    a: NDArray[np.float64], v: NDArray[np.float64], right: bool
) -> NDArray[np.int64]:
    """Find the insertion index of each v in sorted a; NaN sorts last, as numpy."""
    out = np.empty(v.size, dtype=np.int64)
    for i in prange(v.size):
        x = v[i]
        lo, hi = 0, a.size
        while lo < hi:
            mid = (lo + hi) >> 1
            am = a[mid]
            if right:
                # a[mid] <= x
                after = not (x < am or (np.isnan(am) and not np.isnan(x)))
            else:
                # a[mid] < x
                after = am < x or (np.isnan(x) and not np.isnan(am))
            if after:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo
    return out


def histcounts(
    x: NDArray[Any], nbins: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Count values in nbins bins with MATLAB's rounded edges.

    source: ``[N, edges] = histcounts(x, nbins)`` (MATLAB builtin), edges from
    ``matlab.internal.math.binpicker`` (D45)

    The edges span the finite values; bins are [e_k, e_k+1), the last one closed.
    NaN and values outside the edges are in no bin.

    Returns
    -------
    tuple of numpy.ndarray
        counts per bin (double, as MATLAB returns them), and the nbins + 1 edges
    """
    # nbins can come from a .mat file as a double
    nbins = int(nbins)
    x = np.asarray(x, dtype=np.float64).ravel(order="F")
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        edges = np.arange(nbins + 1, dtype=np.float64)
    else:
        edges = _binpicker(float(finite.min()), float(finite.max()), nbins)
    inside = (x >= edges[0]) & (x <= edges[-1])
    idx = np.minimum(_searchsorted(edges, x[inside], side="right") - 1, nbins - 1)
    return np.bincount(idx, minlength=nbins).astype(np.float64), edges


def label2rgb(
    L: NDArray[Any],
    cmap: NDArray[Any],
    zerocolor: str | Sequence[float] = (1.0, 1.0, 1.0),
) -> NDArray[np.uint8]:
    """
    Color a label image: label k gets row k - 1 of cmap, background zerocolor.

    source: ``label2rgb(L, cmap, zerocolor)`` (Image Processing Toolbox) with a
    colormap matrix and the default 'noshuffle'; the colors are converted to uint8
    as ``im2uint8`` does

    Parameters
    ----------
    L : numpy.ndarray
        non-negative integer labels
    cmap : numpy.ndarray
        n x 3 colors in [0, 1], at least max(L) rows
    zerocolor : str or sequence of float, optional
        background color, an RGB triplet or 'k' (black) or 'w' (white)
    """
    names = {"k": (0.0, 0.0, 0.0), "w": (1.0, 1.0, 1.0)}
    zero = names[zerocolor] if isinstance(zerocolor, str) else zerocolor
    colors = np.vstack([np.asarray(zero, dtype=np.float64).reshape(1, 3), cmap])
    table = np.ascontiguousarray(im2uint8(colors))
    L = np.asarray(L)
    labels = L if L.dtype.kind in "iu" else L.astype(np.int64)
    if (
        labels.ndim != 2
        or labels.size == 0
        or labels.min() < 0
        or labels.max() >= len(table)
    ):
        # numpy's indexing: wraps negative labels, raises past the colormap
        return table[labels.astype(np.int64)]
    return _gatherColors(np.ascontiguousarray(labels), table)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _gatherColors(L: NDArray[Any], table: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return table[L] for a 2-D label image with labels in range."""
    rows, cols = L.shape
    out = np.empty((rows, cols, 3), dtype=np.uint8)
    for r in prange(rows):
        for c in range(cols):
            k = L[r, c]
            out[r, c, 0] = table[k, 0]
            out[r, c, 1] = table[k, 1]
            out[r, c, 2] = table[k, 2]
    return out


def knnsearch(
    X: NDArray[Any], Y: NDArray[Any], K: int = 1
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """
    Find the K nearest rows of X for each row of Y, by Euclidean distance.

    source: ``[Idx, D] = knnsearch(X, Y, 'K', K)`` (Statistics and Machine
    Learning Toolbox)

    Exhaustive search (``_knnExhaustive``, numba); equal distances keep the lower
    index first, and NaN distances come last.

    Returns
    -------
    tuple of numpy.ndarray
        0-based indices into X and their distances, one row per row of Y, nearest first
    """
    X = np.ascontiguousarray(X, dtype=np.float64).reshape(np.shape(X)[0], -1)
    Y = np.ascontiguousarray(Y, dtype=np.float64).reshape(np.shape(Y)[0], -1)
    return _knnExhaustive(X, Y, min(K, X.shape[0]))


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _knnExhaustive(
    X: NDArray[np.float64], Y: NDArray[np.float64], K: int
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """
    K nearest rows of X per row of Y, by insertion into a sorted list of K.

    A new distance goes before the kept ones only when strictly smaller, so equal
    distances keep the lower index first, as a stable sort; NaN sorts last.
    """
    Idx = np.empty((Y.shape[0], K), dtype=np.int64)
    D = np.empty((Y.shape[0], K), dtype=np.float64)
    for i in prange(Y.shape[0]):
        kept = 0
        for j in range(X.shape[0]):
            s = 0.0
            for d in range(X.shape[1]):
                t = Y[i, d] - X[j, d]
                s += t * t
            dist = np.sqrt(s)
            if kept == K and not (
                not np.isnan(dist) and (np.isnan(D[i, K - 1]) or dist < D[i, K - 1])
            ):
                continue
            p = kept if kept < K else K - 1
            while (
                p > 0
                and not np.isnan(dist)
                and (np.isnan(D[i, p - 1]) or D[i, p - 1] > dist)
            ):
                D[i, p] = D[i, p - 1]
                Idx[i, p] = Idx[i, p - 1]
                p -= 1
            D[i, p] = dist
            Idx[i, p] = j
            kept = min(kept + 1, K)
    return Idx, D


def imerode(BW: NDArray[Any], se: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """
    Binary erosion; pixels outside the image count as foreground (D1, D7).

    source: ``imerode(BW, SE)`` (Image Processing Toolbox) for binary images
    """
    BW = np.asarray(BW) != 0
    se = np.asarray(se, dtype=np.bool_)
    if BW.ndim == 2 and se.ndim == 2:
        return _binaryMorph(np.ascontiguousarray(BW), se, erode=True)
    return cast(
        "NDArray[np.bool_]", ndi.binary_erosion(BW, structure=se, border_value=1)
    )


def imdilate(BW: NDArray[Any], se: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """
    Binary dilation; pixels outside the image count as background (D1, D7).

    source: ``imdilate(BW, SE)`` (Image Processing Toolbox) for binary images
    """
    BW = np.asarray(BW) != 0
    se = np.asarray(se, dtype=np.bool_)
    if BW.ndim == 2 and se.ndim == 2:
        return _binaryMorph(np.ascontiguousarray(BW), se, erode=False)
    return cast(
        "NDArray[np.bool_]", ndi.binary_dilation(BW, structure=se, border_value=0)
    )


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _binaryMorph(
    BW: NDArray[np.bool_], se: NDArray[np.bool_], erode: bool
) -> NDArray[np.bool_]:
    """
    Binary erosion or dilation with scipy's conventions, se centered at size // 2.

    Erosion: all of BW[x + o] over the offsets o of se, outside the image True.
    Dilation: any of BW[x - o], outside the image False.
    """
    nr, nc = BW.shape
    cr, cc = se.shape[0] // 2, se.shape[1] // 2
    out = np.empty((nr, nc), dtype=np.bool_)
    for r in prange(nr):
        for c in range(nc):
            hit = erode
            for u in range(se.shape[0]):
                if hit != erode:
                    break
                for v in range(se.shape[1]):
                    if not se[u, v]:
                        continue
                    du, dv = u - cr, v - cc
                    rr, col = (r + du, c + dv) if erode else (r - du, c - dv)
                    inside = 0 <= rr < nr and 0 <= col < nc
                    if erode and inside and not BW[rr, col]:
                        hit = False
                        break
                    if not erode and inside and BW[rr, col]:
                        hit = True
                        break
            out[r, c] = hit
    return out


def im2uint8(img: NDArray[Any]) -> NDArray[np.uint8]:
    """
    Convert to uint8 as MATLAB's ``im2double`` followed by ``imwrite``.

    ``imwrite`` and ``writeVideo`` convert doubles with ``round(255 * x)``, clipped.
    """
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        x = (img.astype(np.float64) - info.min) / (info.max - info.min)
    else:
        x = img.astype(np.float64)
    return np.floor(np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _writePNG16(img: NDArray[np.uint16], fname: Path) -> None:
    """16-bit grayscale or RGB PNG: unfiltered big-endian rows, zlib compressed."""
    import struct
    import zlib

    rows, cols = img.shape[:2]
    # PNG color type 0: grayscale, 2: RGB
    colorType = 0 if img.ndim == 2 else 2
    raw = np.ascontiguousarray(img.astype(">u2")).reshape(rows, -1).view(np.uint8)
    # filter type 0 (none) before each row
    data = b"".join(b"\x00" + row.tobytes() for row in raw)

    def chunk(tag: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", cols, rows, 16, colorType, 0, 0, 0)
    fname.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )


def imwrite(img: NDArray[Any], fname: Path, quality: int = 75) -> None:
    """
    Write a 2-D image as MATLAB's ``imwrite`` does for its suffix.

    JPEG quality defaults to 75, as in MATLAB. uint16 images are written as 16-bit PNG,
    as MATLAB does. TIFF, JPEG and PNG files get floating-point images as uint8
    (``im2uint8``); TIFF files get m x n x 3 images as RGB, as MATLAB writes them;
    MATLAB's PackBits compression is not used.
    """
    from PIL import Image

    match fname.suffix.lower():
        case ".tif" | ".tiff":
            import tifffile

            # MATLAB writes floating-point images to TIFF as uint8
            if np.issubdtype(img.dtype, np.floating):
                img = im2uint8(img)
            rgb = img.ndim == 3 and img.shape[2] == 3
            tifffile.imwrite(
                fname, img, photometric="rgb" if rgb else "minisblack", metadata=None
            )
        case ".jpg" | ".jpeg":
            # MATLAB writes floating-point images to JPEG as uint8
            if np.issubdtype(img.dtype, np.floating):
                img = im2uint8(img)
            if img.dtype != np.uint8:
                raise ValueError("JPEG files are written from uint8 images")
            Image.fromarray(img).save(fname, quality=quality)
        case ".png":
            # MATLAB writes floating-point images to PNG as uint8
            if np.issubdtype(img.dtype, np.floating):
                img = im2uint8(img)
            if img.dtype == np.uint16:
                # Pillow writes no 16-bit RGB PNG
                _writePNG16(cast("NDArray[np.uint16]", img), fname)
            else:
                Image.fromarray(img).save(fname)
        case _:
            raise ValueError(f"unsupported image file type {fname.suffix}")


def imwarp(A: NDArray[Any], T: NDArray[Any]) -> NDArray[Any]:
    """
    Apply a 2-D affine transformation, with the output on the grid of the input.

    source: ``imwarp(A, affine2d(T), 'OutputView', imref2d(size(A)))`` (Image
    Processing Toolbox), with its default linear interpolation and fill value 0

    MATLAB's affine2d maps row vectors, [x y 1] = [u v 1] * T, with x along columns
    and y along rows in 1-based intrinsic coordinates. Each output pixel takes the
    bilinear interpolation of the input at the inverse-mapped point; points outside
    the input get 0. Integer images are rounded back to their class.

    Parameters
    ----------
    A : numpy.ndarray
        2-D image
    T : numpy.ndarray
        3 x 3 transformation matrix in MATLAB's convention

    Returns
    -------
    numpy.ndarray
        transformed image, the size and class of A
    """
    A = np.asarray(A)
    M, N = A.shape[:2]
    yy, xx = np.mgrid[1 : M + 1, 1 : N + 1].astype(np.float64)
    points = np.stack([xx.ravel(), yy.ravel(), np.ones(M * N)], axis=1)
    uv = points @ np.linalg.inv(np.asarray(T, dtype=np.float64))
    u, v = uv[:, 0], uv[:, 1]
    inside = (u >= 1) & (u <= N) & (v >= 1) & (v <= M)
    # corners of the cell holding each point; the last row and column use the cell
    # before them
    values = _bilinearSample(
        np.ascontiguousarray(A, dtype=np.float64),
        np.ascontiguousarray(u, dtype=np.float64),
        np.ascontiguousarray(v, dtype=np.float64),
        inside,
    ).reshape(M, N)
    if np.issubdtype(A.dtype, np.integer):
        return matlabCast(x=values, dtype=A.dtype)
    return values.astype(A.dtype)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _bilinearSample(
    a: NDArray[np.float64],
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    inside: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """
    Bilinear value of a at 1-based (u, v); 0 outside.

    The corners are those of the cell holding each point, the last row and column using
    the cell before them.
    """
    M, N = a.shape
    out = np.zeros(u.size, dtype=np.float64)
    for i in prange(u.size):
        if not inside[i]:
            continue
        u0 = np.int64(min(max(np.floor(u[i]), 1), max(N - 1, 1)))
        v0 = np.int64(min(max(np.floor(v[i]), 1), max(M - 1, 1)))
        du, dv = u[i] - u0, v[i] - v0
        u1, v1 = min(u0 + 1, N), min(v0 + 1, M)
        top = a[v0 - 1, u0 - 1] * (1 - du) + a[v0 - 1, u1 - 1] * du
        bottom = a[v1 - 1, u0 - 1] * (1 - du) + a[v1 - 1, u1 - 1] * du
        out[i] = top * (1 - dv) + bottom * dv
    return out


# named colors of insertText, as RGB in [0, 1]
_TEXT_COLORS = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "magenta": (1.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
}
# padding around the text inside its box, in pixels
_TEXT_BOX_MARGIN = 2


def insertText(
    I: NDArray[Any],
    position: Sequence[float],
    text: str,
    FontSize: int = 12,
    TextColor: str | Sequence[float] = "black",
    BoxColor: str | Sequence[float] = "yellow",
    BoxOpacity: float = 0.6,
    AnchorPoint: str = "LeftTop",
) -> NDArray[Any]:
    """
    Burn a text label in a box into an image.

    source: ``insertText(I, position, text, ...)`` (Computer Vision Toolbox)

    The text is drawn with Pillow in DejaVu Sans Bold, so glyphs and box sizes
    differ from MATLAB's (D40); the box is blended with BoxOpacity, the text drawn
    opaque and antialiased. A grayscale image becomes RGB, as in MATLAB.

    Parameters
    ----------
    I : numpy.ndarray
        grayscale or RGB image, double in [0, 1], uint8 or uint16
    position : sequence of float
        (x, y) of the anchor point, 0-based column and row
    text : str
    FontSize : int, optional
        font size in pixels
    TextColor, BoxColor : str or sequence of float, optional
        a color name or RGB in [0, 1]
    BoxOpacity : float, optional
    AnchorPoint : str, optional
        "LeftTop", "LeftCenter", "LeftBottom", "CenterTop", "Center",
        "CenterBottom", "RightTop", "RightCenter" or "RightBottom"

    Returns
    -------
    numpy.ndarray
        rows x columns x 3 image of the class of I
    """
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    img = np.asarray(I)
    scale = 1.0 if img.dtype.kind == "f" else float(np.iinfo(img.dtype).max)
    rgb = img.astype(np.float64) / scale
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[:, :, np.newaxis], 3, axis=2)
    rows, cols = rgb.shape[:2]

    fontFile = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold")
    )
    font = ImageFont.truetype(fontFile, FontSize)
    left, top, right, bottom = font.getbbox(text)
    boxW = right - left + 2 * _TEXT_BOX_MARGIN
    boxH = bottom - top + 2 * _TEXT_BOX_MARGIN
    horizontal = {"Left": 0.0, "Center": 0.5, "Right": 1.0}
    vertical = {"Top": 0.0, "Center": 0.5, "Bottom": 1.0}
    match = re.fullmatch(r"(Left|Center|Right)?(Top|Center|Bottom)?", AnchorPoint)
    if match is None or AnchorPoint == "":
        raise ValueError(f"unknown AnchorPoint {AnchorPoint!r}")
    x0 = position[0] - horizontal[match.group(1) or "Center"] * boxW
    y0 = position[1] - vertical[match.group(2) or "Center"] * boxH

    # box and text coverage as masks in [0, 1]
    boxMask = Image.new("L", (cols, rows), 0)
    ImageDraw.Draw(boxMask).rectangle((x0, y0, x0 + boxW - 1, y0 + boxH - 1), fill=255)
    textMask = Image.new("L", (cols, rows), 0)
    ImageDraw.Draw(textMask).text(
        (x0 + _TEXT_BOX_MARGIN - left, y0 + _TEXT_BOX_MARGIN - top),
        text,
        font=font,
        fill=255,
    )

    def color(c: str | Sequence[float]) -> NDArray[np.float64]:
        return np.asarray(
            _TEXT_COLORS[c] if isinstance(c, str) else c, dtype=np.float64
        )

    box = np.asarray(boxMask, dtype=np.float64)[:, :, np.newaxis] / 255 * BoxOpacity
    rgb = rgb * (1 - box) + color(BoxColor) * box
    glyphs = np.asarray(textMask, dtype=np.float64)[:, :, np.newaxis] / 255
    rgb = rgb * (1 - glyphs) + color(TextColor) * glyphs
    if img.dtype.kind == "f":
        return rgb.astype(img.dtype)
    return matlabCast(x=rgb * scale, dtype=img.dtype)


def _im2doubleAny(I: NDArray[Any]) -> NDArray[np.float64]:
    """Scale an image to double as adaptthresh's cvt2double does, per class."""
    match I.dtype:
        case np.uint8 | np.uint16 | np.uint32:
            return I.astype(np.float64) / np.iinfo(I.dtype).max
        case np.int8 | np.int16 | np.int32:
            info = np.iinfo(I.dtype)
            return (I.astype(np.float64) - info.min) / (info.max - info.min)
        case np.float32 | np.float64:
            return I.astype(np.float64)
        case _:
            raise ValueError(f"unsupported image class {I.dtype}")


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _integralImage(P: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Compute ``P.cumsum(axis=0).cumsum(axis=1)`` with a leading row and column of zeros.

    Same additions in the same order as numpy's: down each column, then along each row.
    """
    rows, cols = P.shape
    out = np.zeros((rows + 1, cols + 1), dtype=np.float64)
    # down the columns, in blocks of columns per thread
    blocks = 64
    step = (cols + blocks - 1) // blocks
    for b in prange(blocks):
        for r in range(rows):
            for c in range(b * step, min((b + 1) * step, cols)):
                out[r + 1, c + 1] = P[r, c] if r == 0 else out[r, c + 1] + P[r, c]
    for r in prange(rows):
        for c in range(1, cols):
            out[r + 1, c + 1] = out[r + 1, c] + out[r + 1, c + 1]
    return out


def adaptthresh(
    I: NDArray[Any],
    sensitivity: float = 0.5,
    NeighborhoodSize: Sequence[int] | None = None,
    Statistic: str = "mean",
    ForegroundPolarity: str = "bright",
) -> NDArray[np.float64]:
    """
    Locally adaptive threshold in [0, 1] from a local statistic of each neighborhood.

    source: ``adaptthresh(I, sensitivity, ...)`` (Image Processing Toolbox), 2-D images

    The statistic, scaled by 0.6 + (1 - sensitivity) for a bright foreground
    (0.4 + sensitivity for dark), is "mean": the neighborhood mean from an
    integral image of the image padded by replicating its edge; "median":
    ``medfilt2`` with symmetric padding; or "gaussian": ``imgaussfilt`` with the
    neighborhood size as the standard deviation, as MATLAB calls it.

    Parameters
    ----------
    I : numpy.ndarray
        2-D grayscale image
    sensitivity : float, optional
        in [0, 1]; higher marks more pixels as foreground
    NeighborhoodSize : sequence of int, optional
        odd (rows, columns); default ``2 * floor(size(I) / 16) + 1``
    Statistic : str, optional
        "mean" (default), "median" or "gaussian"
    ForegroundPolarity : str, optional
        "bright" or "dark"

    Returns
    -------
    numpy.ndarray
        threshold per pixel, double in [0, 1]

    Raises
    ------
    ValueError
        for an unknown statistic, a sensitivity outside [0, 1], an even
        neighborhood size or a polarity other than "bright" or "dark"
    """
    I = np.asarray(I)
    if Statistic not in ("mean", "median", "gaussian"):
        raise ValueError(f"unknown Statistic {Statistic!r}")
    if not 0 <= sensitivity <= 1:
        raise ValueError("sensitivity must be in [0, 1]")
    if I.size == 0:
        return np.zeros(I.shape, dtype=np.float64)
    nhood = (
        2 * (np.asarray(I.shape[:2]) // 16) + 1
        if NeighborhoodSize is None
        else np.asarray(NeighborhoodSize, dtype=np.int64).ravel()
    )
    if nhood.size == 1:
        nhood = np.repeat(nhood, 2)
    if np.any(nhood % 2 == 0):
        raise ValueError("NeighborhoodSize must be odd")
    match ForegroundPolarity:
        case "bright":
            scaleFactor = 0.6 + (1 - sensitivity)
        case "dark":
            scaleFactor = 0.4 + sensitivity
        case _:
            raise ValueError(f"unknown ForegroundPolarity {ForegroundPolarity!r}")

    A = _im2doubleAny(I)
    if Statistic == "median":
        T = scaleFactor * medfilt2(A, [int(s) for s in nhood], "symmetric")
        return np.clip(T, 0, 1)
    if Statistic == "gaussian":
        # MATLAB passes the neighborhood size as the standard deviation
        T = scaleFactor * imgaussfilt(A, [float(s) for s in nhood])
        return np.clip(T, 0, 1)
    m, n = int(nhood[0]), int(nhood[1])
    padded = np.pad(A, ((m // 2, m // 2), (n // 2, n // 2)), mode="edge")
    # integral image with a leading row and column of zeros
    intI = _integralImage(np.ascontiguousarray(padded, dtype=np.float64))
    rows, cols = A.shape
    # MATLAB's boxfilter order: bottom right + top left - top right - bottom left;
    # other orders differ in the last bits
    box = (
        intI[m : m + rows, n : n + cols]
        + intI[:rows, :cols]
        - intI[:rows, n : n + cols]
        - intI[m : m + rows, :cols]
    )
    T = box * (scaleFactor / (m * n))
    return np.clip(T, 0, 1)


def imbinarize(
    I: NDArray[Any],
    T: NDArray[Any] | float | str = "global",
    Sensitivity: float = 0.5,
    ForegroundPolarity: str = "bright",
) -> NDArray[np.bool_]:
    """
    Binarize an image with a threshold in [0, 1], one per image or per pixel.

    source: ``imbinarize(I, T)`` and ``imbinarize(I, 'adaptive', ...)`` (Image
    Processing Toolbox)

    Pixels above the threshold, scaled to the range of the integer class, are
    foreground.

    Parameters
    ----------
    I : numpy.ndarray
        grayscale image
    T : numpy.ndarray or float or str, optional
        threshold in [0, 1], scalar or the size of I, "global" (default) for
        Otsu's threshold ``otsuthresh(imhist(I))`` (floating images through
        ``im2uint8``), or "adaptive" for ``adaptthresh(I, Sensitivity,
        ForegroundPolarity=...)``
    Sensitivity, ForegroundPolarity : optional
        options of "adaptive"

    Returns
    -------
    numpy.ndarray
        logical image

    Raises
    ------
    ValueError
        for a threshold of another size than I
    """
    I = np.asarray(I)
    if isinstance(T, str):
        match T:
            case "adaptive":
                thresh = adaptthresh(
                    I, Sensitivity, ForegroundPolarity=ForegroundPolarity
                )
            case "global":
                # Otsu's threshold on the 256-bin histogram
                counts = imhist(
                    I if np.issubdtype(I.dtype, np.integer) else im2uint8(I), 256
                )
                thresh = np.array(otsuthresh(counts))
            case _:
                raise ValueError(f"unknown method {T!r}")
    else:
        thresh = np.asarray(T, dtype=np.float64)
        if thresh.size != 1 and thresh.shape != I.shape:
            raise ValueError("threshold must be a scalar or the size of I")
    match I.dtype:
        case np.uint8 | np.uint16 | np.uint32:
            return thresh * np.iinfo(I.dtype).max < I
        case np.int8 | np.int16 | np.int32:
            info = np.iinfo(I.dtype)
            return info.min + (info.max - info.min) * thresh < I
        case _:
            return thresh < I


def _gaussianKernel(
    sigma: NDArray[np.float64], hsize: NDArray[np.int64]
) -> NDArray[np.float64]:
    """
    1-D or 2-D Gaussian kernel, as MATLAB's images.internal.createGaussianKernel.

    One element of hsize gives a 1-D kernel (separable filtering), two a 2-D one; values
    below eps times the maximum are set to 0 and the kernel is normalized.
    """
    radius = (hsize - 1) / 2
    if hsize.size == 1:
        X = np.arange(-radius[0], radius[0] + 1)
        arg = (X * X) / (sigma[0] * sigma[0])
    else:
        X, Y = np.meshgrid(
            np.arange(-radius[1], radius[1] + 1), np.arange(-radius[0], radius[0] + 1)
        )
        arg = (X * X) / (sigma[1] * sigma[1]) + (Y * Y) / (sigma[0] * sigma[0])
    h = np.exp(-arg / 2)
    h[h < np.finfo(np.float64).eps * h.max()] = 0
    total = h.sum()
    return h / total if total != 0 else h


def _padImage(
    A: NDArray[Any], pad: NDArray[np.int64], Padding: str | float
) -> NDArray[Any]:
    """Pad both sides of a 2-D image, as padarray with imgaussfilt's Padding."""
    widths = [(int(p), int(p)) for p in pad]
    match Padding:
        case "replicate":
            return np.pad(A, widths, mode="edge")
        case "symmetric":
            return np.pad(A, widths, mode="symmetric")
        case "circular":
            return np.pad(A, widths, mode="wrap")
        case str():
            raise ValueError(f"unknown Padding {Padding!r}")
        case _:
            return np.pad(A, widths, mode="constant", constant_values=Padding)


def imgaussfilt(
    A: NDArray[Any],
    sigma: float | Sequence[float] = 0.5,
    FilterSize: int | Sequence[int] | None = None,
    Padding: str | float = "replicate",
    FilterDomain: str = "auto",
) -> NDArray[Any]:
    """
    Filter an image with a 2-D Gaussian kernel.

    source: ``imgaussfilt(A, sigma, ...)`` (Image Processing Toolbox,
    toolbox/images/images/imgaussfilt.m)

    The kernel is MATLAB's ``createGaussianKernel`` (values below eps times the
    maximum set to 0, normalized). MATLAB picks one of three paths:

    - spatial, non-separable: ``imfilter(A, h, Padding)``, summed in double;
    - spatial, separable, for kernels of at least 49 (double) or 289 (other
      classes) elements with no side 1: the image (single for 8- and 16-bit
      integers, double for 32-bit) is padded and filtered along columns, then
      rows (``conv2(hcol, hrow, A, 'valid')``);
    - frequency, with FilterDomain 'auto' for images of at least 1e6 pixels and
      kernels of at least 1600 elements: the padded image (double unless single)
      times the kernel's FFT. These are the thresholds MATLAB uses without the
      Intel IPP library (Apple silicon); with IPP, 'auto' switches at 2.25e6
      pixels and 4e4 (1.44e4 for single) kernel elements.

    Parameters
    ----------
    A : numpy.ndarray
        2-D image
    sigma : float or sequence of float, optional
        standard deviation, or (rows, columns)
    FilterSize : int or sequence of int, optional
        odd kernel size; default ``2 * ceil(2 * sigma) + 1``
    Padding : str or float, optional
        "replicate", "symmetric", "circular" or a constant value
    FilterDomain : str, optional
        "auto", "spatial" or "frequency"

    Returns
    -------
    numpy.ndarray
        filtered image of the class of A
    """
    A = np.asarray(A)
    if FilterDomain not in ("auto", "spatial", "frequency"):
        raise ValueError(f"unknown FilterDomain {FilterDomain!r}")
    sig = np.asarray(sigma, dtype=np.float64).ravel()
    sig = np.repeat(sig, 2) if sig.size == 1 else sig
    hsize = (
        2 * np.ceil(2 * sig).astype(np.int64) + 1
        if FilterSize is None
        else np.asarray(FilterSize, dtype=np.int64).ravel()
    )
    hsize = np.repeat(hsize, 2) if hsize.size == 1 else hsize
    if A.size == 0:
        return A.copy()
    # chooseFilterDomain without IPP
    if FilterDomain == "auto":
        bigImage = A.shape[0] * A.shape[1] >= 1e6
        bigKernel = int(np.prod(hsize)) >= 1.6e3
        FilterDomain = "frequency" if bigImage and bigKernel else "spatial"
    if FilterDomain == "frequency":
        # pad by floor(hsize / 2), multiply the FFTs, keep the last rows and columns
        a = A if A.dtype.kind == "f" else A.astype(np.float64)
        a = _padImage(a, hsize // 2, Padding)
        h = _gaussianKernel(sigma=sig, hsize=hsize)
        b = np.fft.irfft2(
            np.fft.rfft2(a) * np.fft.rfft2(h, s=a.shape), s=a.shape
        ).astype(a.dtype)
        b = b[a.shape[0] - A.shape[0] :, a.shape[1] - A.shape[1] :]
        return matlabCast(x=b, dtype=A.dtype)
    separableThreshold = 49 if A.dtype == np.float64 else 289
    if np.any(hsize == 1) or int(np.prod(hsize)) < separableThreshold:
        # imfilter(A, h, Padding, 'conv'); the kernel is symmetric, so 'conv'
        # equals correlation
        h = _gaussianKernel(sigma=sig, hsize=hsize)
        if isinstance(Padding, str):
            return imfilter(A, h, Padding)
        # a constant: pad with it, filter, keep the image's own pixels
        r = (hsize - 1) // 2
        b = imfilter(_padImage(A, r, Padding), h, "zero")
        return b[r[0] : r[0] + A.shape[0], r[1] : r[1] + A.shape[1]]
    # separable: single for 8- and 16-bit integers, double for 32-bit
    match A.dtype.kind, A.dtype.itemsize:
        case ("f", _):
            a = A
        case (_, 4):
            a = A.astype(np.float64)
        case _:
            a = A.astype(np.float32)
    a = _padImage(a, hsize - (hsize + 1) // 2, Padding)
    hc = _gaussianKernel(sigma=sig[:1], hsize=hsize[:1]).astype(a.dtype)
    hr = _gaussianKernel(sigma=sig[1:], hsize=hsize[1:]).astype(a.dtype)
    # conv2(hcol, hrow, a, 'valid'): columns, then rows
    m, n = A.shape
    b = np.zeros((m, a.shape[1]), dtype=a.dtype)
    for k in range(hc.size):
        b += hc[hc.size - 1 - k] * a[k : k + m, :]
    c = np.zeros((m, n), dtype=a.dtype)
    for k in range(hr.size):
        c += hr[hr.size - 1 - k] * b[:, k : k + n]
    return matlabCast(x=c, dtype=A.dtype)


def _cube(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Return x.^3 correctly rounded, as MATLAB's power.

    numpy's ``x**3`` calls the platform pow (Apple libm, or SIMD code on x86 with
    AVX-512), which is off by an ulp for some x. With x = k * 2**s for an integer k
    of at most 53 bits, k**3 is exact in Python integers and ``float()`` rounds it
    to nearest even once.
    """
    mantissa, exponent = np.frexp(np.asarray(x, dtype=np.float64))
    k = np.ldexp(mantissa, 53).astype(np.int64)  # exact: |mantissa| < 1
    cubes = np.array([float(int(v) ** 3) for v in k.ravel()], dtype=np.float64)
    return np.ldexp(cubes.reshape(k.shape), 3 * (exponent - 53))


def _cubic(x: NDArray[np.float64]) -> NDArray[np.float64]:
    absx = np.abs(x)
    absx2 = absx**2
    absx3 = _cube(absx)
    return (1.5 * absx3 - 2.5 * absx2 + 1) * (absx <= 1) + (
        -0.5 * absx3 + 2.5 * absx2 - 4 * absx + 2
    ) * ((absx > 1) & (absx <= 2))


def _triangle(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return (x + 1) * ((x >= -1) & (x < 0)) + (1 - x) * ((x >= 0) & (x <= 1))


def _box(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return ((x >= -0.5) & (x < 0.5)).astype(np.float64)


def _lanczos(a: float) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Lanczos kernel of a lobes, as matlab.images.internal.resize.lanczos2/3."""

    def f(x: NDArray[np.float64]) -> NDArray[np.float64]:
        eps = np.finfo(np.float64).eps
        h = (np.sin(np.pi * x) * np.sin(np.pi * x / a) + eps) / (
            (np.pi * np.pi * (x * x) / a) + eps
        )
        return h * (np.abs(x) < a)

    return f


# method -> (kernel, kernel width), from imresize's getMethodInfo
_RESIZE_KERNELS = {
    "nearest": (_box, 1.0),
    "bilinear": (_triangle, 2.0),
    "bicubic": (_cubic, 4.0),
    "box": (_box, 1.0),
    "triangle": (_triangle, 2.0),
    "cubic": (_cubic, 4.0),
    "lanczos2": (_lanczos(2.0), 4.0),
    "lanczos3": (_lanczos(3.0), 6.0),
}


def _contributions(
    inLength: int,
    outLength: int,
    scale: float,
    method: str,
    antialiasing: bool,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Weights and 0-based input indices per output pixel, as MATLAB's contributions."""
    kernel, width = _RESIZE_KERNELS[method]
    stretch = scale < 1 and antialiasing
    if stretch:
        width = width / scale

    def h(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return scale * kernel(scale * x) if stretch else kernel(x)

    x = np.arange(1, outLength + 1, dtype=np.float64)[:, np.newaxis]
    u = x / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - width / 2)
    P = int(np.ceil(width)) + 2
    indices = left + np.arange(P)
    weights = h(u - indices)
    # MATLAB's sum(weights, 2) adds left to right; numpy's pairwise sum differs by an
    # ulp once a row has more than 8 weights (strong shrinking)
    total = weights[:, 0].copy()
    for j in range(1, P):
        total = total + weights[:, j]
    weights = weights / total[:, np.newaxis]
    # symmetric padding: mirror indices past either end
    aux = np.concatenate((np.arange(1, inLength + 1), np.arange(inLength, 0, -1)))
    idx = aux[(indices.astype(np.int64) - 1) % aux.size] - 1
    keep = np.any(weights != 0, axis=0)
    return weights[:, keep], idx[:, keep]


def imresize(
    A: NDArray[Any],
    scaleOrSize: float | Sequence[float],
    method: str = "bicubic",
    Antialiasing: bool | None = None,
) -> NDArray[Any]:
    """
    Resize an image with MATLAB's interpolation kernels.

    source: ``imresize(A, scale)`` and ``imresize(A, [mrows ncols], method)``
    (MATLAB, matlab.images.internal.resize)

    Each dimension is resized separately, the smallest scale first, from weights of
    the kernel at the mapped coordinates, normalized per output pixel; indices past
    the edge are mirrored. When shrinking, the kernel is stretched by 1/scale
    (antialiasing, the default except for "nearest"). Each pass sums in double and
    is cast back to the class of A, as MATLAB's imresizemex does.

    Parameters
    ----------
    A : numpy.ndarray
        image, rows x columns (x planes)
    scaleOrSize : float or sequence of float
        scale factor, or output (rows, columns)
    method : str, optional
        "nearest", "bilinear", "bicubic", "box", "triangle", "cubic", "lanczos2" or
        "lanczos3" (box, triangle and cubic are the kernels of nearest, bilinear
        and bicubic, with antialiasing on by default for all but "nearest")
    Antialiasing : bool, optional
        default True, False for "nearest"

    Returns
    -------
    numpy.ndarray
        resized image of the class of A
    """
    A = np.asarray(A)
    if method not in _RESIZE_KERNELS:
        raise ValueError(f"unknown imresize method {method!r}")
    antialiasing = (method != "nearest") if Antialiasing is None else Antialiasing
    request = np.asarray(scaleOrSize, dtype=np.float64).ravel()
    inSize = np.asarray(A.shape[:2], dtype=np.float64)
    if request.size == 1:
        scale = np.repeat(request, 2)
        outSize = np.ceil(scale * inSize).astype(np.int64)
    else:
        # MATLAB's fixupSize rounds a fractional size up, then the scale follows it
        outSize = np.ceil(request).astype(np.int64)
        scale = outSize / inSize
    B = A
    # dimensionOrder: smallest scale first, ties in dimension order
    for dim in np.argsort(scale, kind="stable"):
        weights, indices = _contributions(
            int(A.shape[dim]),
            int(outSize[dim]),
            float(scale[dim]),
            method,
            antialiasing,
        )
        if weights.shape[1] == 1 and np.all(weights == 1):
            # pure nearest neighbor: index only
            B = np.take(B, indices[:, 0], axis=dim)
            continue
        moved = np.ascontiguousarray(np.moveaxis(B, dim, 0), dtype=np.float64)
        # sum the contributions in order, as imresizemex accumulates them
        out = _resizeRows(
            moved.reshape(moved.shape[0], -1),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(indices, dtype=np.int64),
        ).reshape((int(outSize[dim]), *moved.shape[1:]))
        out = np.moveaxis(out, 0, dim)
        B = out.astype(A.dtype) if A.dtype.kind == "f" else matlabCast(out, A.dtype)
    return B


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _resizeRows(
    A: NDArray[np.float64], weights: NDArray[np.float64], indices: NDArray[np.int64]
) -> NDArray[np.float64]:
    """out[i] = sum over j of weights[i, j] * A[indices[i, j]], summed in j order."""
    out = np.zeros((weights.shape[0], A.shape[1]), dtype=np.float64)
    for i in prange(weights.shape[0]):
        for j in range(weights.shape[1]):
            w = weights[i, j]
            src = A[indices[i, j]]
            for c in range(A.shape[1]):
                out[i, c] = out[i, c] + w * src[c]
    return out


# normal kernel: truncated at 4 bandwidths in the looped sums; the default grid
# reaches min(cutoff, 3) bandwidths beyond the data
_KDE_CUTOFF = 4.0
_KDE_FOLDWIDTH = 3.0
# MATLAB sums the kernels of all data and evaluation points at once up to n * m of
# this size (getBlockSizeForKDE), otherwise only nearby data per evaluation point
_KDE_BLOCKSIZE = 3e4
# default evaluation points: 100 in 1-D, a 30 x 30 grid in 2-D
_KDE_NPOINTS = {1: 100, 2: 30}


def _normalKernel(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate the normal density kernel, as MATLAB's kernelinfo ``normal``."""
    return np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)


def _kernelTerms(
    t: NDArray[np.float64],
    y: NDArray[np.float64],
    u: float,
    bounds: tuple[float, float] | None,
) -> NDArray[np.float64]:
    """
    Evaluate the normal kernel of (t - y) / u, plus its reflections at the bounds.

    bounds (L, U) adds the kernels at (t + y - 2L) / u and (t + y - 2U) / u, as
    MATLAB's reflection boundary correction; an infinite bound adds 0.
    """
    f = _normalKernel((t - y) / u)
    if bounds is None:
        return f
    L, U = bounds
    with np.errstate(invalid="ignore"):
        return (
            f + _normalKernel((t + y - 2 * L) / u) + _normalKernel((t + y - 2 * U) / u)
        )


def _univarKDE(
    y: NDArray[np.float64],
    xi: NDArray[np.float64],
    u: float,
    bounds: tuple[float, float] | None = None,
) -> NDArray[np.float64]:
    """
    Unnormalized 1-D kernel sums, as ``matlab.internal.math.univarKDE`` for a pdf.

    bounds: the support (L, U) with the reflection correction, None otherwise.
    """
    n, m = y.size, xi.size
    weight = np.ones(n, dtype=np.float64) / n
    if n * m <= _KDE_BLOCKSIZE:
        return weight @ _kernelTerms(xi[None, :], y[:, None], u, bounds)
    # sorted data; for each sorted evaluation point, the data from the first at or
    # above lo through the first above hi (MATLAB includes that one, and stops at the
    # last data point)
    ys = np.sort(y, kind="stable")
    order = np.argsort(xi, kind="stable")
    stxi = xi[order]
    halfwidth = _KDE_CUTOFF * u
    f = np.zeros(m, dtype=np.float64)
    jstart = jend = 0
    for k in range(m):
        lo = stxi[k] - halfwidth
        while ys[jstart] < lo and jstart < n - 1:
            jstart += 1
        hi = stxi[k] + halfwidth
        jend = max(jend, jstart)
        while ys[jend] <= hi and jend < n - 1:
            jend += 1
        nearby = slice(jstart, jend + 1)
        f[k] = weight[nearby] @ _kernelTerms(stxi[k], ys[nearby], u, bounds)
    out = np.empty(m, dtype=np.float64)
    out[order] = f
    return out


def _bivarKDE(
    y: NDArray[np.float64],
    xi: NDArray[np.float64],
    u: NDArray[np.float64],
    jacobian: NDArray[np.float64] | None = None,
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> NDArray[np.float64]:
    """
    Sum 2-D product kernels unnormalized, as ``dokernel`` in statkscompute.

    jacobian (m x 2) multiplies each kernel factor of a point, as MATLAB's
    ``untransform_f`` does for the log boundary correction, before the product.
    bounds: the support (L, U) per dimension with the reflection correction.
    """

    def b(i: int) -> tuple[float, float] | None:
        return None if bounds is None else (float(bounds[0][i]), float(bounds[1][i]))

    n, m = y.shape[0], xi.shape[0]
    weight = np.ones(n, dtype=np.float64) / n
    if n * m <= _KDE_BLOCKSIZE:
        ftemp = np.ones((n, m), dtype=np.float64)
        for i in range(2):
            f = _kernelTerms(xi[None, :, i], y[:, i, None], float(u[i]), b(i))
            if jacobian is not None:
                f = f * jacobian[None, :, i]
            ftemp = ftemp * f
        return weight @ ftemp
    halfwidth = _KDE_CUTOFF * u
    f = np.zeros(m, dtype=np.float64)
    for i in range(m):
        # data within the cutoff in both dimensions
        near = np.all(np.abs(xi[i] - y) <= halfwidth, axis=1)
        if not near.any():
            continue
        ftemp = np.ones(int(near.sum()), dtype=np.float64)
        for k in range(2):
            fk = _kernelTerms(xi[i, k], y[near, k], float(u[k]), b(k))
            if jacobian is not None:
                fk = fk * jacobian[i, k]
            ftemp = ftemp * fk
        f[i] = weight[near] @ ftemp
    return f


def _kdeTransform(
    y: NDArray[np.float64], L: NDArray[np.float64], U: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Map data or points (n x d) to the scale of the log correction (statkscompute).

    Unbounded dimensions unchanged; [0, Inf): log(y); others: y clipped to [L, U],
    then log(y - L) - log(U - y).
    """
    x = np.empty_like(y)
    for i in range(y.shape[1]):
        col = y[:, i]
        if np.isinf(L[i]) and L[i] < 0 and np.isposinf(U[i]):
            x[:, i] = col
        elif L[i] == 0 and np.isposinf(U[i]):
            with np.errstate(divide="ignore"):
                x[:, i] = np.log(np.maximum(0, col))
        else:
            c = np.maximum(L[i], np.minimum(col, U[i]))
            with np.errstate(divide="ignore", invalid="ignore"):
                x[:, i] = np.log(c - L[i]) - np.log(U[i] - c)
            x[c == np.inf, i] = np.inf
    return x


def _kdeUntransform(x: float, L: float, U: float) -> float:
    """Inverse of _kdeTransform for one value, as statkscompute's untransform."""
    if np.isinf(L) and L < 0 and np.isposinf(U):
        return x
    if L == 0 and np.isposinf(U):
        return float(np.exp(x))
    if x < 0:
        return float((U * np.exp(x) + L) / (np.exp(x) + 1))
    return float((U + L * np.exp(-x)) / (1 + np.exp(-x)))


def _kdeJacobian(
    xi: NDArray[np.float64], L: float, U: float
) -> NDArray[np.float64] | None:
    """Density factor of the log correction at xi, as untransform_f; None for 1."""
    if np.isinf(L) and L < 0 and np.isposinf(U):
        return None
    if L == 0 and np.isposinf(U):
        return 1 / xi
    if np.inf > U:
        return (U - L) / ((xi - L) * (U - xi))
    return None


def _kdeSupport(
    Support: str | Sequence[float] | NDArray[Any],
    ymin: NDArray[np.float64],
    ymax: NDArray[np.float64],
    d: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], str]:
    """Bounds L, U per dimension and the support name, as validateKDESupport."""
    if not isinstance(Support, str):
        bounds = np.asarray(Support, dtype=np.float64)
        if d == 1:
            if bounds.size != 2:
                raise ValueError(
                    "Support must be 'unbounded', 'positive', ... or [L U]"
                )
            L, U = bounds.ravel()[:1], bounds.ravel()[1:]
        else:
            if bounds.shape != (2, d):
                raise ValueError(f"Support must be a 2 x {d} matrix [L; U]")
            L, U = bounds[0].copy(), bounds[1].copy()
        if np.any(L >= U):
            raise ValueError("the lower bound must be below the upper bound")
        if np.any(ymin <= L) or np.any(ymax >= U):
            raise ValueError("the data must lie strictly inside the support")
        return L, U, "bounded"
    inf = np.full(d, np.inf, dtype=np.float64)
    zero = np.zeros(d, dtype=np.float64)
    match Support:
        case "unbounded" | "none":
            return -inf, inf, "unbounded"
        case "positive":
            if np.any(ymin <= 0):
                raise ValueError("the data must be positive for Support 'positive'")
            return zero, inf, Support
        case "nonnegative":
            if np.any(ymin < 0):
                raise ValueError(
                    "the data must be nonnegative for Support 'nonnegative'"
                )
            # MATLAB's L = -eps(0), so that 0 is inside
            return zero - np.spacing(0.0), inf, Support
        case "negative":
            if np.any(ymax >= 0):
                raise ValueError("the data must be negative for Support 'negative'")
            return -inf, zero, Support
        case _:
            raise ValueError(f"unknown Support {Support!r}")


def ksdensity(
    x: NDArray[Any],
    xi: NDArray[Any] | None = None,
    Bandwidth: float | Sequence[float] | NDArray[Any] | None = None,
    BoundaryCorrection: str = "log",
    Support: str | Sequence[float] | NDArray[Any] = "unbounded",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Kernel density estimate with a normal kernel, as MATLAB's ``ksdensity``.

    source: ``ksdensity`` and ``mvksdensity`` (Statistics and Machine Learning
    Toolbox), with ``statkscompute``, ``matlab.internal.math.univarKDE``,
    ``validateKDESupport`` and ``validateOrEstimateBW``

    The density of x (a vector, or n x 2 points) at xi: the mean over the data of the
    normal kernel of (xi - x) / Bandwidth, divided by the bandwidth (its product over
    the dimensions in 2-D). Rows with NaN are dropped. Without a bandwidth, Silverman's
    rule on a robust sigma, ``median(|x - median(x)|) / 0.6745 * (4 / ((d + 2) n)) ^
    (1 / (d + 4))`` per dimension. Without xi, 100 points (1-D) or a 30 x 30 grid
    (2-D, rows in MATLAB's meshgrid column order) from min - 3 to max + 3
    bandwidths. As in MATLAB, up to n * m = 30000 every data point contributes;
    above that, only data within 4 bandwidths (in 1-D also the first point beyond).
    Matches MATLAB to about 1e-15 relative (D46): MATLAB sums the kernels with BLAS
    in its own order.

    A bounded support with the 'log' correction estimates the density of the
    transformed data, log(x) for 'positive' and log(x - L) - log(U - x) for [L U]:
    the bandwidth and the default points are set on that scale (the points mapped
    back), and each kernel factor is multiplied by the Jacobian at xi (1 / xi, or
    (U - L) / ((xi - L) (U - xi))). The 'reflection' correction keeps the data
    and adds, for each data point, the kernels of its mirror images at L and U;
    the default points are clipped to [L, U]. Points on or outside a bound get
    density 0. MATLAB rejects 'log' with 'negative' or 'nonnegative' support.

    Parameters
    ----------
    x : numpy.ndarray
        data vector, or n x 2 points
    xi : numpy.ndarray, optional
        evaluation points (vector, or k x 2)
    Bandwidth : float or sequence of float, optional
        kernel bandwidth, scalar or one per dimension
    BoundaryCorrection : str
        'log' or 'reflection'
    Support : str or array
        'unbounded', 'positive', 'nonnegative', 'negative', [L U] (1-D), or a
        2 x 2 matrix [L; U] (2-D)

    Returns
    -------
    f : numpy.ndarray
        density at xi, shaped as xi in 1-D, one value per row of xi in 2-D
    xi : numpy.ndarray
        the evaluation points
    u : numpy.ndarray
        the bandwidth per dimension
    """
    if BoundaryCorrection not in ("log", "reflection"):
        raise ValueError(f"unknown BoundaryCorrection {BoundaryCorrection!r}")
    reflect = BoundaryCorrection == "reflection"
    y = np.asarray(x, dtype=np.float64)
    isvector = y.ndim == 1 or (y.ndim == 2 and 1 in y.shape)
    if isvector:
        d = 1
        y = y.ravel()
        y = y[~np.isnan(y)]
        cols = y[:, None]
    else:
        if y.ndim != 2 or y.shape[1] != 2:
            raise ValueError("x must be a vector or an n x 2 matrix")
        d = 2
        y = y[~np.isnan(y).any(axis=1)]
        cols = y
    n = cols.shape[0]
    if n == 0:
        raise ValueError("x has no values")
    L, U, support = _kdeSupport(Support, cols.min(axis=0), cols.max(axis=0), d)
    if not reflect and support in ("negative", "nonnegative"):
        raise ValueError(
            "the log boundary correction needs a support other than 'negative' "
            "and 'nonnegative'"
        )
    # the estimate runs on the transformed data (log correction)
    if not reflect:
        cols = _kdeTransform(cols, L, U)

    if Bandwidth is None:
        sigma = np.array(
            [median(np.abs(c - median(c))) / 0.6745 for c in cols.T], dtype=np.float64
        )
        # no spread around the median: the range instead
        flat = sigma <= 0
        sigma[flat] = (cols.max(axis=0) - cols.min(axis=0))[flat]
        if np.all(sigma > 0):
            u = sigma * (4 / ((d + 2) * n)) ** (1 / (d + 4))
        else:
            u = np.ones(d, dtype=np.float64)
    else:
        u = np.asarray(Bandwidth, dtype=np.float64).ravel()
        if u.size == 1:
            u = np.full(d, u[0], dtype=np.float64)
        elif u.size != d:
            raise ValueError("Bandwidth must be a scalar or one value per dimension")

    if xi is None:
        m = _KDE_NPOINTS[d]
        lo = cols.min(axis=0) - _KDE_FOLDWIDTH * u
        hi = cols.max(axis=0) + _KDE_FOLDWIDTH * u
        for i in range(d):
            if reflect:
                lo[i], hi[i] = max(lo[i], L[i]), min(hi[i], U[i])
            else:
                lo[i] = _kdeUntransform(float(lo[i]), float(L[i]), float(U[i]))
                hi[i] = _kdeUntransform(float(hi[i]), float(L[i]), float(U[i]))
        if d == 1:
            points = linspace(lo[0], hi[0], m)
        else:
            X1, X2 = np.meshgrid(linspace(lo[0], hi[0], m), linspace(lo[1], hi[1], m))
            points = np.column_stack([X1.ravel(order="F"), X2.ravel(order="F")])
    else:
        points = np.asarray(xi, dtype=np.float64)
        if d == 2 and (points.ndim != 2 or points.shape[1] != 2):
            raise ValueError("xi must be k x 2 for 2-D data")

    # points on or outside a bound have density 0 (areEvalPointsInBounds)
    P = points.reshape(-1, d)
    inbounds = np.all(P > L, axis=1) & np.all(P < U, axis=1)
    Pin = P[inbounds]
    txi = Pin if reflect else _kdeTransform(Pin, L, U)
    factors = [
        None if reflect else _kdeJacobian(Pin[:, i], float(L[i]), float(U[i]))
        for i in range(d)
    ]
    f = np.zeros(P.shape[0], dtype=np.float64)
    if d == 1:
        bounds = (float(L[0]), float(U[0])) if reflect else None
        fin = _univarKDE(cols[:, 0], txi[:, 0], float(u[0]), bounds)
        if factors[0] is not None:
            fin = fin * factors[0]
    else:
        jacobian = None
        if any(fac is not None for fac in factors):
            jacobian = np.column_stack(
                [np.ones(Pin.shape[0]) if fac is None else fac for fac in factors]
            )
        fin = _bivarKDE(cols, txi, u, jacobian, (L, U) if reflect else None)
    f[inbounds] = np.maximum(fin / np.prod(u), 0)
    return (f.reshape(points.shape) if d == 1 else f), points, u


# interp1 methods that extrapolate by default
_INTERP1_CUBIC = ("pchip", "spline", "makima")


def _ppolyEval(pp: Any, q: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Value of a scipy piecewise polynomial at q, extrapolating.

    For 1-D values and many queries the coefficients are evaluated in numba
    (``_ppolyKernel``) as scipy's ``_ppoly.evaluate`` does: the interval with x[i]
    <= q < x[i + 1] (the first or last one outside), then sum c[K - 1 - k] s^k
    term by term, s = q - x[i]. Otherwise scipy evaluates.
    """
    c = np.asarray(pp.c)
    if c.ndim != 2 or c.dtype != np.float64 or q.size < _SEARCHSORTED_PARALLEL:
        return np.asarray(pp(q), dtype=np.float64)
    out = _ppolyKernel(
        np.ascontiguousarray(c),
        np.ascontiguousarray(pp.x, dtype=np.float64),
        np.ascontiguousarray(q, dtype=np.float64).ravel(),
    )
    return out.reshape(q.shape)


@njit(cache=True, parallel=True)  # pyright: ignore[reportUntypedFunctionDecorator]
def _ppolyKernel(
    c: NDArray[np.float64], x: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Piecewise polynomial c (K x intervals) on breaks x, at q; NaN at NaN."""
    K, n = c.shape[0], x.size
    out = np.empty(q.size, dtype=np.float64)
    for i in prange(q.size):
        xq = q[i]
        if xq != xq:
            out[i] = np.nan
            continue
        if xq < x[0]:
            k = 0
        elif xq >= x[n - 1]:
            k = n - 2
        else:
            lo, hi = 0, n - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if x[mid] <= xq:
                    lo = mid + 1
                else:
                    hi = mid
            k = lo - 1
        s = xq - x[k]
        res = 0.0
        z = 1.0
        for kp in range(K):
            res = res + c[K - kp - 1, k] * z
            if kp < K - 1:
                z *= s
        out[i] = res
    return out


def _interp1Column(
    xs: NDArray[np.float64],
    vi: NDArray[np.float64],
    qf: NDArray[np.float64],
    method: str,
) -> NDArray[np.float64]:
    """One column of interp1 at qf, extrapolating with the method itself."""
    if method in _INTERP1_CUBIC and np.isnan(vi).any():
        # MATLAB leaves out the NaN samples of the cubic methods (stripnansforspline)
        keep = ~np.isnan(vi)
        xs, vi = xs[keep], vi[keep]
        warnings.warn(
            "Columns of data containing NaN values have been ignored during "
            "interpolation.",
            UserWarning,
            stacklevel=3,
        )
    if method == "cubic":
        # cubic convolution needs uniform spacing; otherwise MATLAB uses 'spline'
        h = np.diff(xs)
        meanGap = (xs[-1] - xs[0]) / (xs.size - 1)
        tol = min(4 * np.spacing(max(abs(xs[0]), abs(xs[-1]))), meanGap)
        if not np.all(np.abs(h - meanGap) <= tol):
            warnings.warn(
                "The 'cubic' method requires the grid to have a uniform spacing. "
                "Switching the method from 'cubic' to 'spline' because this "
                "condition is not met.",
                UserWarning,
                stacklevel=3,
            )
            method = "spline"
        elif xs.size < 3:
            method = "linear"
    k = np.clip(_searchsorted(xs, qf, side="right") - 1, 0, xs.size - 2)
    match method:
        case "linear":
            t = (qf - xs[k]) / (xs[k + 1] - xs[k])
            # on a sample point the value of that point, also next to a NaN (MATLAB)
            return _lerp(vi[k], vi[k + 1], t)
        case "nearest":
            # past the midpoint of the segment (ties included) take the right sample;
            # outside the data this gives the end values
            t = (qf - xs[k]) / (xs[k + 1] - xs[k])
            return np.where(t >= 0.5, vi[k + 1], vi[k])
        case "previous":
            j = _searchsorted(xs, qf, side="right") - 1
            return np.where(j >= 0, vi[np.maximum(j, 0)], np.nan)
        case "next":
            j = _searchsorted(xs, qf, side="left")
            return np.where(j < xs.size, vi[np.minimum(j, xs.size - 1)], np.nan)
        case "pchip":
            return _ppolyEval(PchipInterpolator(xs, vi), qf)
        case "spline":
            # not-a-knot; MATLAB's spline fits a line through 2 points and a
            # parabola through 3
            if xs.size < 4:
                return np.asarray(
                    np.polyval(np.polyfit(xs, vi, xs.size - 1), qf), dtype=np.float64
                )
            return _ppolyEval(CubicSpline(xs, vi, bc_type="not-a-knot"), qf)
        case "makima":
            if xs.size < 3:
                return _lerp(vi[k], vi[k + 1], (qf - xs[k]) / (xs[k + 1] - xs[k]))
            return _ppolyEval(
                Akima1DInterpolator(xs, vi, method="makima", extrapolate=True), qf
            )
        case _:
            # cubic convolution (Keys, a = -0.5) with MATLAB's end points
            # 3 v(1) - 3 v(2) + v(3), as interp1's v5cubic piecewise polynomial
            gap = (xs[-1] - xs[0]) / (xs.size - 1)
            y = np.concatenate(
                (
                    [3 * vi[0] - 3 * vi[1] + vi[2]],
                    vi,
                    [3 * vi[-1] - 3 * vi[-2] + vi[-3]],
                )
            )
            y1, y2, y3, y4 = y[k], y[k + 1], y[k + 2], y[k + 3]
            p1 = (-y1 + 3 * y2 - 3 * y3 + y4) / (2 * gap**3)
            p2 = (2 * y1 - 5 * y2 + 4 * y3 - y4) / (2 * gap**2)
            p3 = (-y1 + y3) / (2 * gap)
            d = qf - xs[k]
            return ((p1 * d + p2) * d + p3) * d + y2


def interp1(
    x: NDArray[Any],
    v: NDArray[Any],
    xq: NDArray[Any],
    method: str = "linear",
    extrap: bool | float | None = None,
) -> NDArray[np.float64]:
    """
    Interpolate v(x) at xq, as MATLAB's ``interp1``.

    source: ``interp1(x, v, xq, method)``, ``interp1(..., method, 'extrap')`` and
    ``interp1(..., method, extrapval)`` (MATLAB builtin)

    MATLAB sorts the sample points. 'linear' evaluates ``(1 - t) * v(k) + t *
    v(k+1)`` with ``t = (xq - x(k)) / (x(k+1) - x(k))`` on the segment holding xq,
    and on a sample point returns that point's value even when its neighbor is NaN.
    'nearest' takes v(k+1) from the midpoint of the segment on (a tie goes to the
    larger x). 'previous' and 'next' take the sample at or below, or at or above.
    These four match MATLAB exactly. 'pchip' (scipy's PchipInterpolator), 'spline'
    (not-a-knot CubicSpline), 'makima' (Akima1DInterpolator) and 'cubic' (cubic
    convolution on a uniform grid, otherwise 'spline' with MATLAB's warning) agree
    with MATLAB to about 1e-14 relative (D47). The cubic methods leave out NaN
    samples, with MATLAB's warning.

    Parameters
    ----------
    x : numpy.ndarray
        distinct sample points, any order
    v : numpy.ndarray
        values: a vector, or one column per series with len(x) rows
    xq : numpy.ndarray
        query points
    method : str
        'linear', 'nearest', 'previous', 'next', 'pchip', 'cubic', 'spline' or
        'makima'
    extrap : bool or float, optional
        True: extrapolate with the method ('extrap'); a number: the value outside
        the sample points (extrapval); False: NaN outside. Default: True for
        'pchip', 'spline' and 'makima', False otherwise, as MATLAB. 'cubic' does
        not extrapolate: True warns and gives NaN, as MATLAB does.

    Returns
    -------
    numpy.ndarray
        xq.size values for a vector v (shaped as xq), xq.size x columns for a matrix
    """
    if method not in (
        "linear",
        "nearest",
        "previous",
        "next",
        "cubic",
        *_INTERP1_CUBIC,
    ):
        raise ValueError(f"unknown interp1 method {method!r}")
    if extrap is None:
        extrap = method in _INTERP1_CUBIC
    elif extrap is True and method == "cubic":
        warnings.warn(
            "'cubic' does not extrapolate; points outside the data are NaN",
            UserWarning,
            stacklevel=2,
        )
        extrap = False
    xs = np.asarray(x, dtype=np.float64).ravel()
    values = np.asarray(v, dtype=np.float64)
    isvector = values.ndim == 1 or 1 in values.shape
    V = values.reshape(-1, 1) if isvector else values
    if V.shape[0] != xs.size:
        raise ValueError("v must have one row per sample point")
    if xs.size < 2:
        raise ValueError("interp1 needs at least two sample points")
    order = np.argsort(xs, kind="stable")
    xs, V = xs[order], V[order]
    if np.any(np.diff(xs) == 0):
        raise ValueError("the sample points must be distinct")
    q = np.asarray(xq, dtype=np.float64)
    qf = q.ravel()
    out = np.column_stack(
        [_interp1Column(xs, V[:, c], qf, method) for c in range(V.shape[1])]
    )
    if extrap is not True:
        out[(qf < xs[0]) | (qf > xs[-1])] = np.nan if extrap is False else extrap
    out[np.isnan(qf)] = np.nan
    if isvector:
        return out[:, 0].reshape(q.shape)
    return out


def _cubicCoefs(
    xs: NDArray[np.float64], Y: NDArray[np.float64], method: str
) -> NDArray[np.float64]:
    """
    Piecewise cubic of each column of Y along xs, as (4, n - 1, columns).

    Coefficients of (x - xs[k])**3 .. 1 on segment k: not-a-knot 'spline', MATLAB's
    cubic convolution 'cubic' (uniform xs, at least 3 points), else linear.
    """
    if method == "spline" and xs.size >= 3:
        return CubicSpline(xs, Y, axis=0, bc_type="not-a-knot").c
    if method == "cubic" and xs.size >= 3:
        gap = (xs[-1] - xs[0]) / (xs.size - 1)
        y = np.concatenate(
            (
                3 * Y[:1] - 3 * Y[1:2] + Y[2:3],
                Y,
                3 * Y[-1:] - 3 * Y[-2:-1] + Y[-3:-2],
            )
        )
        y1, y2, y3, y4 = y[:-3], y[1:-2], y[2:-1], y[3:]
        return np.stack(
            (
                (-y1 + 3 * y2 - 3 * y3 + y4) / (2 * gap**3),
                (2 * y1 - 5 * y2 + 4 * y3 - y4) / (2 * gap**2),
                (-y1 + y3) / (2 * gap),
                y2,
            )
        )
    slope = np.diff(Y, axis=0) / np.diff(xs)[:, None]
    zero = np.zeros_like(slope)
    return np.stack((zero, zero, slope, Y[:-1]))


def _cubicEval(
    xs: NDArray[np.float64],
    c: NDArray[np.float64],
    q: NDArray[np.float64],
    paired: bool,
) -> NDArray[np.float64]:
    """
    Evaluate _cubicCoefs at q, the end segments continued outside xs.

    paired: column i at q[i] (q.size values); otherwise every column at every q
    (q.size x columns).
    """
    k = np.clip(_searchsorted(xs, q, side="right") - 1, 0, xs.size - 2)
    d = q - xs[k]
    if paired:
        cc = c[:, k, np.arange(q.size)]
    else:
        cc = c[:, k, :]
        d = d[:, None]
    return ((cc[0] * d + cc[1]) * d + cc[2]) * d + cc[3]


def _uniform(xs: NDArray[np.float64]) -> bool:
    """Evenly spaced grid, with the tolerance of MATLAB's v5cubic check."""
    meanGap = (xs[-1] - xs[0]) / (xs.size - 1)
    tol = min(4 * np.spacing(max(abs(xs[0]), abs(xs[-1]))), meanGap)
    return bool(np.all(np.abs(np.diff(xs) - meanGap) <= tol))


def _stripNaNGrid(
    xg: NDArray[np.float64], yg: NDArray[np.float64], values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Leave out the grid lines holding NaN, as interp2's stripnanwrapper.

    Removes the x columns with NaN when fewer x columns than y rows hold NaN, otherwise
    the y rows, with MATLAB's warning.
    """
    nanRows, nanCols = np.nonzero(np.isnan(values))
    if nanRows.size == 0:
        return xg, yg, values
    if np.unique(nanRows).size > np.unique(nanCols).size:
        keep = ~np.isnan(values).any(axis=0)
        xg, values = xg[keep], values[:, keep]
    else:
        keep = ~np.isnan(values).any(axis=1)
        yg, values = yg[keep], values[keep, :]
    warnings.warn(
        "Columns of data containing NaN values have been ignored during interpolation.",
        UserWarning,
        stacklevel=3,
    )
    if min(values.shape) < 2:
        raise ValueError("not enough points left after removing NaN values")
    return xg, yg, values


def interp2(
    X: NDArray[Any],
    Y: NDArray[Any],
    V: NDArray[Any],
    Xq: NDArray[Any],
    Yq: NDArray[Any],
    method: str = "linear",
    ExtrapVal: float | None = None,
) -> NDArray[np.float64]:
    """
    Interpolate gridded 2-D data, as MATLAB's ``interp2(X, Y, V, Xq, Yq, method)``.

    source: ``interp2`` (MATLAB builtin, through ``griddedInterpolant``)

    X and Y are meshgrid matrices (or the grid vectors): V[i, j] is the value at
    (X[i, j], Y[i, j]), x along columns. 'linear' applies the weights as MATLAB
    does, ``(1 - t) * a + t * b`` along x, then along y, and matches MATLAB
    exactly (D47); on a grid node it returns the node value even when the
    neighbor it is mixed with is NaN. 'nearest' takes the nearest node per
    dimension, a tie to the larger coordinate (exact). 'spline' (not-a-knot) and
    'cubic' (cubic convolution, on grids evenly spaced in both dimensions;
    otherwise 'spline' with MATLAB's warning) interpolate along x, then along y,
    within 1e-13 relative of MATLAB. 'spline' leaves out the grid lines with NaN,
    as MATLAB.

    'linear', 'nearest' and 'cubic' give NaN outside the grid, 'spline' (also
    the fallback of 'cubic') extrapolates; ExtrapVal replaces the values outside
    for every method.

    Parameters
    ----------
    X, Y : numpy.ndarray
        grid coordinates, meshgrid matrices or vectors, monotonic
    V : numpy.ndarray
        values, len(y) x len(x)
    Xq, Yq : numpy.ndarray
        query points, same shape
    method : str
        'linear', 'nearest', 'cubic' or 'spline'; 'makima' raises
        ``NotImplementedError`` (MATLAB's 2-D makima is not separable 1-D makima
        and its source is not available)
    ExtrapVal : float, optional
        value outside the grid

    Returns
    -------
    numpy.ndarray
        values at the query points, shaped as Xq
    """
    if method == "makima":
        raise NotImplementedError("interp2 method 'makima' is not ported")
    if method not in ("linear", "nearest", "cubic", "spline"):
        raise ValueError(f"unknown interp2 method {method!r}")
    Xa = np.asarray(X, dtype=np.float64)
    Ya = np.asarray(Y, dtype=np.float64)
    xg = Xa[0, :] if Xa.ndim == 2 else Xa.ravel()
    yg = Ya[:, 0] if Ya.ndim == 2 else Ya.ravel()
    values = np.asarray(V, dtype=np.float64)
    # decreasing grids: flip to increasing
    if xg.size > 1 and xg[0] > xg[-1]:
        xg, values = xg[::-1], values[:, ::-1]
    if yg.size > 1 and yg[0] > yg[-1]:
        yg, values = yg[::-1], values[::-1, :]
    xq = np.asarray(Xq, dtype=np.float64)
    yq = np.asarray(Yq, dtype=np.float64)
    shape = xq.shape
    xq, yq = xq.ravel(), yq.ravel()
    extrapolate = method == "spline"
    if method == "cubic" and not (_uniform(xg) and _uniform(yg)):
        warnings.warn(
            "The 'cubic' method requires the grid to have a uniform spacing. "
            "Switching the method from 'cubic' to 'spline' because this condition "
            "is not met.",
            UserWarning,
            stacklevel=2,
        )
        # MATLAB rebuilds the interpolant as 'spline', which extrapolates
        method = "spline"
        extrapolate = True
    if method == "spline":
        xg, yg, values = _stripNaNGrid(xg, yg, values)
    inside = (xq >= xg[0]) & (xq <= xg[-1]) & (yq >= yg[0]) & (yq <= yg[-1])
    # NaN queries give NaN for every method, also with ExtrapVal
    valid = ~np.isnan(xq) & ~np.isnan(yq)
    outside = valid & ~inside
    xq, yq = np.where(valid, xq, xg[0]), np.where(valid, yq, yg[0])
    ix = np.clip(_searchsorted(xg, xq, side="right") - 1, 0, xg.size - 2)
    iy = np.clip(_searchsorted(yg, yq, side="right") - 1, 0, yg.size - 2)
    tx = (xq - xg[ix]) / (xg[ix + 1] - xg[ix])
    ty = (yq - yg[iy]) / (yg[iy + 1] - yg[iy])
    match method:
        case "linear":
            # along x on the two grid rows, then along y
            lower = _lerp(values[iy, ix], values[iy, ix + 1], tx)
            upper = _lerp(values[iy + 1, ix], values[iy + 1, ix + 1], tx)
            out = _lerp(lower, upper, ty)
        case "nearest":
            # the nearest node in each dimension; a tie goes to the larger one
            out = values[iy + (ty >= 0.5), ix + (tx >= 0.5)]
        case _:
            # along x on every grid row, then along y for each query point
            rows = _cubicEval(xg, _cubicCoefs(xg, values.T, method), xq, paired=False)
            out = _cubicEval(yg, _cubicCoefs(yg, rows.T, method), yq, paired=True)
    if not extrapolate:
        out = np.where(outside, np.nan, out)
    if ExtrapVal is not None:
        out = np.where(outside, ExtrapVal, out)
    return np.where(valid, out, np.nan).reshape(shape)


def _lerp(
    a: NDArray[np.float64], b: NDArray[np.float64], t: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    Mix a and b linearly: (1 - t) * a + t * b.

    On a grid node (t 0 or 1) return the node value, as MATLAB does even when the
    other value is NaN.
    """
    with np.errstate(invalid="ignore"):
        mixed = (1 - t) * a + t * b
    return np.where(t == 0, a, np.where(t == 1, b, mixed))


def histcounts2(
    x: NDArray[Any], y: NDArray[Any], xedges: NDArray[Any], yedges: NDArray[Any]
) -> NDArray[np.float64]:
    """
    Count pairs (x, y) in the bins of the given edges.

    source: ``N = histcounts2(x, y, Xedges, Yedges)`` (MATLAB builtin)

    Bins are [e_k, e_k+1) in each dimension, the last one closed; pairs with NaN or
    outside the edges are in no bin.

    Parameters
    ----------
    x, y : numpy.ndarray
        values, the same number of each
    xedges, yedges : numpy.ndarray
        increasing bin edges

    Returns
    -------
    numpy.ndarray
        counts (double, as MATLAB returns them), len(xedges) - 1 rows by
        len(yedges) - 1 columns
    """
    xs = np.asarray(x, dtype=np.float64).ravel(order="F")
    ys = np.asarray(y, dtype=np.float64).ravel(order="F")
    xe = np.asarray(xedges, dtype=np.float64).ravel()
    ye = np.asarray(yedges, dtype=np.float64).ravel()
    nx, ny = xe.size - 1, ye.size - 1
    inside = (xs >= xe[0]) & (xs <= xe[-1]) & (ys >= ye[0]) & (ys <= ye[-1])
    ix = np.minimum(_searchsorted(xe, xs[inside], side="right") - 1, nx - 1)
    iy = np.minimum(_searchsorted(ye, ys[inside], side="right") - 1, ny - 1)
    counts = np.bincount(ix * ny + iy, minlength=nx * ny)
    return counts.reshape(nx, ny).astype(np.float64)


def _exactPoints(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> list[tuple[int, int]]:
    """Points as exact integers, scaled by the largest power-of-two denominator."""
    ratios = [v.as_integer_ratio() for v in np.concatenate([x, y]).tolist()]
    scale = max(d for _, d in ratios)
    ints = [n * (scale // d) for n, d in ratios]
    return list(zip(ints[: x.size], ints[x.size :], strict=True))


def _orient(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> int:
    """Orientation sign of a, b, c: 1 counterclockwise, -1 clockwise, 0 collinear."""
    d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (d > 0) - (d < 0)


def _sideOfCircle(P: list[tuple[int, int]], i0: int, i1: int, i2: int, ip: int) -> int:
    """
    1 if point ip is inside the circle through counterclockwise i0, i1, i2, else -1.

    Exact in-circle test; on the circle, CGAL's symbolic perturbation
    (Delaunay_triangulation_2::side_of_oriented_circle with perturb) decides from the
    lexicographic (x, y) order of the four points.
    """
    rows = []
    for k in (i0, i1, i2):
        dx, dy = P[k][0] - P[ip][0], P[k][1] - P[ip][1]
        rows.append((dx, dy, dx * dx + dy * dy))
    (a1, a2, a3), (b1, b2, b3), (c1, c2, c3) = rows
    det = a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1) + a3 * (b1 * c2 - b2 * c1)
    if det != 0:
        return 1 if det > 0 else -1
    order = sorted((i0, i1, i2, ip), key=lambda k: P[k])
    for k in order[:0:-1]:
        if k == ip:
            return -1
        if k == i2:
            o = _orient(P[i0], P[i1], P[ip])
        elif k == i1:
            o = _orient(P[i0], P[ip], P[i2])
        else:
            o = _orient(P[ip], P[i1], P[i2])
        if o != 0:
            return o
    return -1


# relative error bounds of the floating orientation and in-circle determinants
# (Shewchuk's ccwerrboundA and iccerrboundA are about 3.3e-16 and 1.1e-15), widened
_ORIENT_ERRBOUND = 1e-14
_INCIRCLE_ERRBOUND = 1e-13


def _orientFilter(
    pts: NDArray[np.float64], tri: NDArray[np.int64]
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """
    Return which triangles are clockwise, and where the floating sign is certain.

    The determinant's sign is certain when its magnitude exceeds _ORIENT_ERRBOUND times
    the sum of the magnitudes of its two products.
    """
    A, B, C = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    left = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1])
    right = (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
    det = left - right
    sure = np.abs(det) > _ORIENT_ERRBOUND * (np.abs(left) + np.abs(right))
    return det < 0, sure


def _mayFlip(
    pts: NDArray[np.float64], tri: NDArray[np.int64], neighbors: NDArray[np.int64]
) -> bool:
    """
    Tell whether an edge between two triangles may need a flip.

    tri is counterclockwise; neighbors[f, k] is qhull's triangle across from corner k of
    f. An edge needs no flip when the floating in-circle determinant of the far corner
    against f is negative beyond _INCIRCLE_ERRBOUND times its permanent.
    """
    f, k = np.nonzero(neighbors >= 0)
    g = neighbors[f, k]
    keep = f < g
    f, g = f[keep], g[keep]
    # far corner of g: the one whose neighbor is f
    d = tri[g, np.argmax(neighbors[g] == f[:, None], axis=1)]
    rows = []
    for j in range(3):
        dx = pts[tri[f, j], 0] - pts[d, 0]
        dy = pts[tri[f, j], 1] - pts[d, 1]
        rows.append((dx, dy, dx * dx + dy * dy))
    (a1, a2, a3), (b1, b2, b3), (c1, c2, c3) = rows
    det = a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1) + a3 * (b1 * c2 - b2 * c1)
    permanent = (
        np.abs(a1) * (np.abs(b2 * c3) + np.abs(b3 * c2))
        + np.abs(a2) * (np.abs(b1 * c3) + np.abs(b3 * c1))
        + np.abs(a3) * (np.abs(b1 * c2) + np.abs(b2 * c1))
    )
    return bool(np.any(det >= -_INCIRCLE_ERRBOUND * permanent))


def _delaunayCGAL(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.int64]:
    """
    Delaunay triangles as MATLAB's delaunayTriangulation (CGAL) gives them.

    Qhull's triangulation is made Delaunay under CGAL's symbolic perturbation by edge
    flips, so four cocircular points (every cell of a rectangular grid) get CGAL's
    diagonal, which does not depend on the point order.
    """
    dt = Delaunay(np.column_stack([x, y]))
    simplices = np.asarray(dt.simplices, dtype=np.int64)
    pts = np.column_stack([x, y])
    flip, sure = _orientFilter(pts, simplices)
    if not sure.all():
        P = _exactPoints(x, y)
        for f in np.flatnonzero(~sure):
            t = simplices[f]
            flip[f] = _orient(P[t[0]], P[t[1]], P[t[2]]) < 0
    # counterclockwise; the neighbor across from each corner moves with it
    neighbors = np.asarray(dt.neighbors, dtype=np.int64).copy()
    simplices[flip] = simplices[flip][:, [0, 2, 1]]
    neighbors[flip] = neighbors[flip][:, [0, 2, 1]]
    # qhull's triangles need no flip when the floating in-circle test rules it out
    # for every edge; otherwise all edges go through the exact test in the original
    # order, since the order of flips decides the triangles among cocircular points
    if not _mayFlip(pts, simplices, neighbors):
        return simplices
    P = _exactPoints(x, y)
    tris = [list(t) for t in simplices.tolist()]
    # directed edge (a, b) -> triangle holding it counterclockwise
    owner: dict[tuple[int, int], int] = {}
    for ti, t in enumerate(tris):
        for e in range(3):
            owner[(t[e], t[(e + 1) % 3])] = ti
    stack = [e for e in owner if e[0] < e[1]]
    while stack:
        a, b = stack.pop()
        ti, tj = owner.get((a, b)), owner.get((b, a))
        if ti is None or tj is None:
            continue
        c = next(v for v in tris[ti] if v not in (a, b))
        d = next(v for v in tris[tj] if v not in (a, b))
        # (c, a, b) is counterclockwise, d lies across a-b
        if _sideOfCircle(P, c, a, b, d) <= 0:
            continue
        del owner[(a, b)], owner[(b, a)]
        tris[ti], tris[tj] = [c, a, d], [d, b, c]
        for t, k in ((tris[ti], ti), (tris[tj], tj)):
            for e in range(3):
                owner[(t[e], t[(e + 1) % 3])] = k
        stack.extend([(a, d), (d, b), (b, c), (c, a)])
    return np.array(tris, dtype=np.int64)


# triangle with area at most this has no circumcenter (cacheCircumcentres)
_DEGENERATE_AREA = 1e-15


def _circumcentre(
    x1: NDArray[np.float64], x2: NDArray[np.float64], x3: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Circumcenter of a triangle (circumcentre in scatteredInterp_qhull_util.c)."""
    a0, a1 = x1 - x3, x2 - x3
    b0, b1 = a0 @ a0, a1 @ a1
    D = 2 * (a0[0] * a1[1] - a0[1] * a1[0])
    return np.array(
        [(a1[1] * b0 - a0[1] * b1) / D + x3[0], (a0[0] * b1 - a1[0] * b0) / D + x3[1]]
    )


def _sibsonCoordinates(
    pts: NDArray[np.float64],
    tri: NDArray[np.int64],
    across: NDArray[np.int64],
    centres: NDArray[np.float64],
    valid: NDArray[np.bool_],
    start: int,
    s: NDArray[np.float64],
) -> dict[int, float]:
    """
    Sibson natural-neighbor coordinates of a point inside the triangulation.

    source: computeNaturalNeighborCoords in MATLAB's scatteredInterp_qhull_util.c

    The triangles whose circumcircle holds s (from the triangle ``start`` holding s,
    with MATLAB's in-circle tolerance) form the cavity of inserting s. The weight of
    each cavity vertex is the area its Voronoi cell loses to s: the polygon of the
    new Voronoi vertices with its two cavity neighbors and the circumcenters of its
    cavity triangles.
    """
    eps3 = 3 * np.finfo(np.float64).eps
    cavity: set[int] = set()
    stack = [start]
    while stack:
        f = stack.pop()
        if f in cavity:
            continue
        cavity.add(f)
        for g in across[f].tolist():
            if g < 0 or g in cavity:
                continue
            if not valid[g]:  # degenerate triangles always conflict, as MATLAB's
                stack.append(g)
                continue
            d = pts[tri[g]] - s
            lift = (d**2).sum(axis=1)
            det = (
                lift[0] * (d[1, 0] * d[2, 1] - d[2, 0] * d[1, 1])
                + lift[1] * (d[2, 0] * d[0, 1] - d[0, 0] * d[2, 1])
                + lift[2] * (d[0, 0] * d[1, 1] - d[1, 0] * d[0, 1])
            )
            if det > -eps3:
                stack.append(g)
    # cavity boundary, counterclockwise: next vertex of each boundary vertex
    nxt: dict[int, int] = {}
    for f in cavity:
        for e in range(3):
            g = int(across[f, e])
            if g < 0 or g not in cavity:
                nxt[int(tri[f, e])] = int(tri[f, (e + 1) % 3])
    prv = {b: a for a, b in nxt.items()}
    phi: dict[int, float] = {}
    for k in nxt:
        region = [
            _circumcentre(pts[k], pts[nxt[k]], s),
            *(centres[f] for f in cavity if valid[f] and k in tri[f]),
            _circumcentre(pts[prv[k]], pts[k], s),
        ]
        R = np.array(region)
        c = R.mean(axis=0)
        # the region is convex: order its corners around their mean (MATLAB walks
        # them in order) and add the triangles from the mean
        R = R[np.argsort(np.arctan2(R[:, 1] - c[1], R[:, 0] - c[0]))]
        Rn = np.roll(R, -1, axis=0)
        area = (
            np.abs(
                (R[:, 0] - c[0]) * (Rn[:, 1] - c[1])
                - (Rn[:, 0] - c[0]) * (R[:, 1] - c[1])
            ).sum()
            / 2
            if len(region) >= 3
            else 0.0
        )
        phi[k] = float(area)
    total = sum(phi.values())
    return {k: w / total for k, w in phi.items()}


def _boundaryGradients(
    pts: NDArray[np.float64],
    v: NDArray[np.float64],
    tri: NDArray[np.int64],
    hull: NDArray[np.int64],
    start: Any,
) -> NDArray[np.float64]:
    """
    Gradient of the data at each convex hull vertex, for linear extrapolation.

    source: computeBoundaryGradients in MATLAB's scatteredInterp_qhull_util.c
    (MATLAB Coder source of scatteredInterpolant)

    The gradient breaks down on the hull, so it is taken at a site moved inward from
    the vertex: along the mean of the normals of its two hull edges, by a tenth of the
    largest incircle radius of its triangles. With the Sibson coordinates phi of the
    site, the value there is sum(phi v), and the gradient is the least-squares fit
    of v_j - value ~ g . (p_j - site) over the natural neighbors j, weighted by
    phi_j / |p_j - site|^2.

    Parameters
    ----------
    pts, v : numpy.ndarray
        sample points (n x 2) and values
    tri : numpy.ndarray
        counterclockwise Delaunay triangles
    hull : numpy.ndarray
        hull vertices, counterclockwise
    start : callable
        triangle holding each of an array of points (-1 outside)

    Returns
    -------
    numpy.ndarray
        m x 2 gradients, one row per hull vertex
    """
    eps = np.finfo(np.float64).eps
    m = hull.size
    centroid = pts[hull].mean(axis=0)  # of the hull vertices, as MATLAB's
    across, centres, valid = _triangleTopology(pts, tri)
    A, B, C = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    # incircle radius of each triangle (Heron), as triIncenter
    ba = np.hypot(*(B - A).T)
    ca = np.hypot(*(C - A).T)
    bc = np.hypot(*(B - C).T)
    half = (ba + ca + bc) / 2
    inRadius = np.sqrt((half - ba) * (half - ca) * (half - bc) / half)

    sites = np.zeros((m, 2))
    for i in range(m):
        vx, cw, ccw = pts[hull[i]], pts[hull[(i - 1) % m]], pts[hull[(i + 1) % m]]
        tol = max(abs(cw[0]) + 1, abs(cw[1]) + 1) * 10 * eps

        def unit(a: NDArray[np.float64], tol: float = tol) -> NDArray[np.float64]:
            L = math.sqrt(a @ a)
            return np.zeros(2) if tol > L else a / L

        # outward normals of the edges into and out of the vertex (rotated clockwise)
        inVec, outVec = vx - cw, ccw - vx
        normal = unit(
            unit(np.array([inVec[1], -inVec[0]]))
            + unit(np.array([outVec[1], -outVec[0]]))
        )
        if normal @ normal == 0:
            # hull vertices too close together: a hundredth of the way to the centroid
            offset = (centroid - vx) * 0.01
        else:
            r = float(inRadius[(tri == hull[i]).any(axis=1)].max(initial=0.0))
            if r < 100 * eps:
                r = 0.1 * math.sqrt((vx - centroid) @ (vx - centroid))
            offset = normal * (-0.1 * r)
        sites[i] = vx + offset

    G = np.full((m, 2), np.nan)
    found = np.asarray(start(sites[:, 0], sites[:, 1]), dtype=np.int64)
    for i in range(m):
        if found[i] < 0:  # site outside the hull: MATLAB's gradient is 0/0
            continue
        s = sites[i]
        phi = _sibsonCoordinates(pts, tri, across, centres, valid, int(found[i]), s)
        value = sum(w * v[k] for k, w in phi.items())
        a = np.zeros(4)
        b = np.zeros(2)
        for k, w in phi.items():
            d = pts[k] - s
            weight = w / (d @ d)
            a += np.array([d[0] * d[0], d[0] * d[1], d[0] * d[1], d[1] * d[1]]) * weight
            b += d * weight * (value - v[k])
        det = a[0] * a[3] - a[1] * a[2]
        G[i] = [(a[1] * b[1] - a[3] * b[0]) / det, -(a[0] * b[1] - a[2] * b[0]) / det]
    return G


def _leftTurn(
    p: NDArray[np.float64], q: NDArray[np.float64], r: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Whether p, q, r (rows) turn left."""
    pq, qr = q - p, r - q
    return pq[:, 0] * qr[:, 1] - qr[:, 0] * pq[:, 1] > 0


def _linearExtrapolation(
    H: NDArray[np.float64],
    vH: NDArray[np.float64],
    hullIds: NDArray[np.int64],
    G: NDArray[np.float64],
    q: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Values outside the convex hull, extended linearly from its nearest point.

    source: nearestOnHull and testPointAgainstAttachedFacets in MATLAB's
    scatteredInterp_qhull_util.c, linearExtrapolationKernel.m (MATLAB Coder)

    The nearest hull vertex (equal distances take the higher point index) is tested
    first: the query projects inside its edge in, its edge out, or lies outside the
    chord between its two neighbors (the vertex itself). Otherwise the edge whose
    outer strip holds the query is used, else the nearest vertex. The value is the
    edge interpolation of v + (q - root) . g with the per-vertex gradients g.
    """
    m = H.shape[0]
    out = np.empty(q.shape[0])
    for start in range(0, q.shape[0], 1024):
        Q = q[start : start + 1024]
        n = Q.shape[0]
        d2 = ((Q[:, None, :] - H[None, :, :]) ** 2).sum(axis=2)
        ties = np.where(d2 == d2.min(axis=1, keepdims=True), hullIds[None, :], -1)
        i0 = np.argmax(ties, axis=1)
        j0, j1 = i0.copy(), i0.copy()
        w1 = np.zeros(n)
        root = H[i0].copy()
        done = np.zeros(n, dtype=bool)
        vx, inP, outP = H[i0], H[(i0 - 1) % m], H[(i0 + 1) % m]
        for nb, other, turn in (
            ((i0 - 1) % m, inP, ~_leftTurn(inP, vx, Q)),
            ((i0 + 1) % m, outP, ~_leftTurn(vx, outP, Q)),
        ):
            e = other - vx
            t = ((Q - vx) * e).sum(axis=1) / (e**2).sum(axis=1)
            hit = ~done & turn & (t > 0) & (t < 1)
            j1[hit], w1[hit] = nb[hit], t[hit]
            root[hit] = vx[hit] + e[hit] * t[hit, None]
            done |= hit
        done |= ~_leftTurn(inP, outP, Q)  # the vertex itself
        # the edge (a, a + 1) whose outer strip holds the query, nearest root first
        rest = np.flatnonzero(~done)
        if rest.size:
            a, b = H, np.roll(H, -1, axis=0)
            e = b - a
            Qr = Q[rest][:, None, :]
            t = ((Qr - a[None]) * e[None]).sum(axis=2) / (e**2).sum(axis=1)[None]
            cr = (
                e[None, :, 0] * (Qr[..., 1] - b[None, :, 1])
                - (Qr[..., 0] - b[None, :, 0]) * e[None, :, 1]
            )
            ok = (cr <= 0) & (t > 0) & (t < 1)
            roots = a[None] + e[None] * t[..., None]
            dist = np.where(ok, ((Qr - roots) ** 2).sum(axis=2), np.inf)
            best = np.argmin(dist, axis=1)
            found = np.isfinite(dist[np.arange(rest.size), best])
            r = rest[found]
            k = best[found]
            j0[r], j1[r] = k, (k + 1) % m
            w1[r] = t[found, k]
            root[r] = roots[found, k]
        nearestVec = Q - root
        w0 = 1 - w1
        out[start : start + n] = w0 * (
            vH[j0] + (nearestVec * G[j0]).sum(axis=1)
        ) + w1 * (vH[j1] + (nearestVec * G[j1]).sum(axis=1))
    return out


def _triangleTopology(
    pts: NDArray[np.float64], tri: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]]:
    """
    Neighbor across each edge, circumcentre and validity of each triangle.

    across[f, e] is the triangle across the edge from corner e to e + 1 (-1 on the
    hull). Triangles with area <= _DEGENERATE_AREA have no circumcentre (valid False),
    as cacheCircumcentres in MATLAB's scatteredInterp_qhull_util.c.
    """
    # directed edge e of f runs from corner e to e + 1; the triangle across holds it
    # the other way round
    n = np.int64(pts.shape[0])
    start, end = tri, np.roll(tri, -1, axis=1)
    keys = (start * n + end).ravel()
    order = np.argsort(keys, kind="stable")
    sortedKeys = keys[order]
    wanted = (end * n + start).ravel()
    at = np.minimum(np.searchsorted(sortedKeys, wanted), max(keys.size - 1, 0))
    found = keys.size > 0 and sortedKeys[at] == wanted
    across = np.where(found, order[at] // 3, -1).reshape(-1, 3).astype(np.int64)
    A, B, C = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    valid = (
        np.abs(
            (A[:, 0] - C[:, 0]) * (B[:, 1] - C[:, 1])
            - (B[:, 0] - C[:, 0]) * (A[:, 1] - C[:, 1])
        )
        / 2
        > _DEGENERATE_AREA
    )
    # _circumcentre for all triangles at once
    a0, a1 = A - C, B - C
    b0 = a0[:, 0] * a0[:, 0] + a0[:, 1] * a0[:, 1]
    b1 = a1[:, 0] * a1[:, 0] + a1[:, 1] * a1[:, 1]
    D = 2 * (a0[:, 0] * a1[:, 1] - a0[:, 1] * a1[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        centres = np.column_stack(
            [
                (a1[:, 1] * b0 - a0[:, 1] * b1) / D + C[:, 0],
                (a0[:, 0] * b1 - a1[:, 0] * b0) / D + C[:, 1],
            ]
        ).reshape(-1, 2)
    return across, centres, valid


def _naturalNeighbor(
    pts: NDArray[np.float64],
    vs: NDArray[np.float64],
    tri: NDArray[np.int64],
    topology: tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]],
    q: NDArray[np.float64],
    start: int,
) -> float | None:
    """
    Natural neighbor value at q inside triangle start; None to fall back to linear.

    source: naturalNeighborInterpolation and computeNaturalNeighborCoords in
    MATLAB's scatteredInterp_qhull_util.c

    A sample point gives its value. On a hull edge, or when the coordinates are
    not finite, MATLAB falls back to linear interpolation (None). Otherwise the
    value is sum(phi v) with the Sibson coordinates phi of q.
    """
    across, centres, valid = topology
    corners = tri[start]
    for k in range(3):
        if pts[corners[k], 0] == q[0] and pts[corners[k], 1] == q[1]:
            return float(vs[corners[k]])
    for e in range(3):
        a, b = pts[corners[e]], pts[corners[(e + 1) % 3]]
        onEdge = (b[0] - a[0]) * (q[1] - a[1]) == (b[1] - a[1]) * (q[0] - a[0])
        if onEdge and across[start, e] < 0:
            return None
    phi = _sibsonCoordinates(pts, tri, across, centres, valid, start, q)
    weights = np.array(list(phi.values()), dtype=np.float64)
    if not np.all(np.isfinite(weights)):
        return None
    return float(np.sum(weights * vs[list(phi)]))


def _nearestSample(
    pts: NDArray[np.float64], q: NDArray[np.float64], rows: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Index of the nearest sample to each query row; MATLAB takes the last of ties."""
    nearest = np.empty(rows.size, dtype=np.int64)
    last = pts.shape[0] - 1
    # blocks of queries bound the memory
    for start in range(0, rows.size, 1024):
        block = rows[start : start + 1024]
        d2 = ((q[block, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        nearest[start : start + block.size] = last - np.argmin(d2[:, ::-1], axis=1)
    return nearest


def scatteredInterpolant(
    x: NDArray[Any],
    y: NDArray[Any],
    v: NDArray[Any],
    xq: NDArray[Any],
    yq: NDArray[Any],
    method: str = "linear",
    extrapolationMethod: str | None = None,
) -> NDArray[np.float64]:
    """
    Interpolate scattered 2-D data on its Delaunay triangulation.

    source: ``F = scatteredInterpolant(x, y, v, method, extrapolationMethod);
    F(xq, yq)`` (MATLAB builtin), methods 'linear', 'natural' and 'nearest',
    extrapolation 'linear', 'nearest' or 'none'

    The triangulation is CGAL's, as MATLAB's (D49): Delaunay, with cocircular points
    resolved by CGAL's symbolic perturbation. Inside a triangle the value is the
    barycentric combination of its corners. Outside the convex hull it is extended
    linearly from the nearest point of the hull with a gradient estimated at each
    hull vertex ('linear', MATLAB's algorithm from its MATLAB Coder source, see
    ``_boundaryGradients`` and ``_linearExtrapolation``), the value of the nearest
    point ('nearest') or NaN ('none'). Method 'natural' uses Sibson's natural
    neighbor coordinates inside the hull (``_naturalNeighbor``) and the linear
    value on the hull boundary, as MATLAB; 'nearest' takes the value of the nearest
    sample inside the hull too. Of equidistant samples MATLAB takes the last.
    Values match MATLAB to rounding.

    Parameters
    ----------
    x, y, v : numpy.ndarray
        distinct sample points and their values
    xq, yq : numpy.ndarray
        query points, the same shape
    method : str
        'linear', 'natural' or 'nearest'
    extrapolationMethod : str, optional
        'linear', 'nearest' or 'none'; MATLAB's default is 'nearest' for method
        'nearest', 'linear' otherwise

    Returns
    -------
    numpy.ndarray
        values at the query points, shaped as xq
    """
    if method not in ("linear", "natural", "nearest"):
        raise ValueError(f"unknown method {method!r}")
    if extrapolationMethod is None:
        extrapolationMethod = "nearest" if method == "nearest" else "linear"
    if extrapolationMethod not in ("linear", "nearest", "none"):
        raise ValueError(f"unknown extrapolationMethod {extrapolationMethod!r}")
    xs = np.asarray(x, dtype=np.float64).ravel(order="F")
    ys = np.asarray(y, dtype=np.float64).ravel(order="F")
    vs = np.asarray(v, dtype=np.float64).ravel(order="F")
    pts = np.column_stack([xs, ys])
    if np.unique(pts, axis=0).shape[0] != pts.shape[0]:
        raise ValueError("the sample points must be distinct")
    shape = np.shape(xq)
    q = np.column_stack(
        [
            np.asarray(xq, dtype=np.float64).ravel(),
            np.asarray(yq, dtype=np.float64).ravel(),
        ]
    )
    tri = _delaunayCGAL(xs, ys)
    finder = mtri.Triangulation(xs, ys, tri).get_trifinder()
    found = np.asarray(finder(q[:, 0], q[:, 1]), dtype=np.int64)
    out = np.full(q.shape[0], np.nan)
    hit = found >= 0
    A, B, C = (pts[tri[found[hit], k]] for k in range(3))
    qx, qy = q[hit, 0], q[hit, 1]
    det = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (
        A[:, 1] - C[:, 1]
    )
    l1 = (
        (B[:, 1] - C[:, 1]) * (qx - C[:, 0]) + (C[:, 0] - B[:, 0]) * (qy - C[:, 1])
    ) / det
    l2 = (
        (C[:, 1] - A[:, 1]) * (qx - C[:, 0]) + (A[:, 0] - C[:, 0]) * (qy - C[:, 1])
    ) / det
    corners = vs[tri[found[hit]]]
    out[hit] = l1 * corners[:, 0] + l2 * corners[:, 1] + (1 - l1 - l2) * corners[:, 2]
    if method == "natural" and hit.any():
        topology = _triangleTopology(pts, tri)
        for i in np.flatnonzero(hit):
            value = _naturalNeighbor(pts, vs, tri, topology, q[i], int(found[i]))
            if value is not None:
                out[i] = value
    if method == "nearest" and hit.any():
        rows = np.flatnonzero(hit)
        out[rows] = vs[_nearestSample(pts, q, rows)]
    miss = np.flatnonzero(~hit & ~np.isnan(q).any(axis=1))
    if extrapolationMethod == "linear" and miss.size:
        # hull vertices counterclockwise, from the edges with no triangle across
        owner = {(int(t[e]), int(t[(e + 1) % 3])) for t in tri for e in range(3)}
        boundary = {a: b for (a, b) in owner if (b, a) not in owner}
        first = next(iter(boundary))
        hull = [first]
        while boundary[hull[-1]] != first:
            hull.append(boundary[hull[-1]])
        hullIds = np.array(hull, dtype=np.int64)
        G = _boundaryGradients(pts, vs, tri, hullIds, finder)
        out[miss] = _linearExtrapolation(pts[hullIds], vs[hullIds], hullIds, G, q[miss])
    if extrapolationMethod == "nearest" and miss.size:
        out[miss] = vs[_nearestSample(pts, q, miss)]
    return out.reshape(shape)


def otsuthresh(counts: NDArray[Any]) -> float:
    """
    Otsu's threshold of a histogram, in [0, 1].

    source: ``otsuthresh(counts)`` (Image Processing Toolbox)

    The bin that maximizes the between-class variance (the mean bin of ties),
    scaled to [0, 1]; 0 when no variance is finite. Cumulative sums in order, as
    MATLAB's ``cumsum``.
    """
    c = np.asarray(counts, dtype=np.float64).ravel()
    n = c.size
    p = c / np.sum(c)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(1, n + 1, dtype=np.float64))
    mu_t = mu[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma_b_squared = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    finite = sigma_b_squared[~np.isnan(sigma_b_squared)]
    maxval = finite.max() if finite.size else np.nan
    if not np.isfinite(maxval):
        return 0.0
    idx = np.mean(np.flatnonzero(sigma_b_squared == maxval) + 1)
    return float((idx - 1) / (n - 1))


def imfill(BW: NDArray[Any], conn: int = 4) -> NDArray[np.bool_]:
    """
    Fill the holes of a binary image.

    source: ``imfill(BW, 'holes')`` and ``imfill(BW, conn, 'holes')`` (Image
    Processing Toolbox)

    Holes are background pixels not connected to the image border, with
    connectivity conn (4, MATLAB's default for 2-D, or 8) between background
    pixels.

    Parameters
    ----------
    BW : numpy.ndarray
        2-D binary image
    conn : int, optional
        4 or 8

    Returns
    -------
    numpy.ndarray
        logical image
    """
    match conn:
        case 4:
            structure = ndi.generate_binary_structure(2, 1)
        case 8:
            structure = ndi.generate_binary_structure(2, 2)
        case _:
            raise ValueError("conn must be 4 or 8")
    return cast(
        "NDArray[np.bool_]",
        ndi.binary_fill_holes(np.asarray(BW) != 0, structure=structure),
    )


# bwarea weights (x 8) of the 16 patterns of a 2 x 2 neighborhood, indexed by
# upper-left + 2 lower-left + 4 upper-right + 8 lower-right
_BWAREA_LUT = np.array([0, 2, 2, 4, 2, 4, 6, 7, 2, 6, 4, 7, 4, 7, 7, 8], dtype=np.int64)


def bwarea(BW: NDArray[Any]) -> float:
    """
    Area of the objects in a binary image, weighted by 2 x 2 pixel patterns.

    source: ``bwarea(BW)`` (Image Processing Toolbox)

    Each 2 x 2 neighborhood of the zero-padded image adds 0, 1/4, 1/2, 3/4 (two
    diagonal pixels), 7/8 or 1 by its number of foreground pixels, so a pixel
    counts 1 inside an object and less along its boundary.
    """
    b = np.asarray(BW) != 0
    bb = np.zeros((b.shape[0] + 2, b.shape[1] + 2), dtype=np.int64)
    bb[1:-1, 1:-1] = b
    index = bb[:-1, :-1] + 2 * bb[1:, :-1] + 4 * bb[:-1, 1:] + 8 * bb[1:, 1:]
    # integer sum: exact, as MATLAB's
    return float(np.sum(_BWAREA_LUT[index])) / 8
