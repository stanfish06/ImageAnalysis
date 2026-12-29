from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from imageanalysis.general.shared import matlabRound, pinv
from imageanalysis.general.xcorr2fft import xcorr2fft
from imageanalysis.preprocessing._imageGrid import (
    ImageGrid,
    firstImage,
    gridShape,
    pixelOverlaps,
)


def registerImageGrid_v3(
    imgs: ImageGrid, pixelOverlap: float | Sequence[float], maxshift: float = 20
) -> NDArray[np.int64]:
    """
    Register a grid of overlapping images.

    Measures the shift between each pair of adjacent images by cross correlation of
    their overlapping strips, then solves for the image positions that best fit all
    redundant shifts in the least squares sense (pseudoinverse). MATLAB's unused
    ``gridUpperleft`` block is dropped.

    Parameters
    ----------
    imgs : grid of numpy.ndarray
        images, rows and columns corresponding to the grid; None for no image
    pixelOverlap : float or (float, float)
        width of the overlapping strip in pixels, or (rows, columns)
    maxshift : float
        maximum allowable shift in x or y, so that large shifts detected due to noise
        in overlap regions that contain no cells are not used

    Returns
    -------
    numpy.ndarray
        upperleft, m x n x 2: (row, column) of the upper left corner of each image,
        with the upper left image at (0, 0)
    """
    # find the first actual image on the grid
    M, N = firstImage(imgs).shape[:2]
    pixelOverlapY, pixelOverlapX = pixelOverlaps(pixelOverlap)
    m, n = gridShape(imgs)

    # shifts between image (i,j) and image (i+1,j)
    length = (m - 1) * n
    b1_x = np.zeros(length)
    b1_y = np.zeros(length)
    A1 = np.zeros((length, m * n))
    for ii in range(m - 1):
        for jj in range(n):
            upper, lower = imgs[ii][jj], imgs[ii + 1][jj]
            if upper is not None and lower is not None:
                img = upper[upper.shape[0] - pixelOverlapY :, :]
                below = lower[:pixelOverlapY, :]
                # MATLAB [shifty, shiftx] = xcorr2fft(...): the row offset first
                shifty, shiftx, _, _ = xcorr2fft(img, below)
                if abs(shiftx) > maxshift or abs(shifty) > maxshift:
                    shiftx, shifty = 0.0, 0.0
            else:
                shifty, shiftx = 0.0, 0.0
            # equation and image numbers are column-major, as in MATLAB
            idx = (m - 1) * jj + ii
            b1_y[idx] = M - pixelOverlapY - shifty
            b1_x[idx] = -shiftx
            idx1 = m * jj + ii
            A1[idx, idx1] = -1
            A1[idx, idx1 + 1] = 1

    # shifts between image (i,j) and image (i,j+1)
    length = (n - 1) * m
    b2_x = np.zeros(length)
    b2_y = np.zeros(length)
    A2 = np.zeros((length, m * n))
    for ii in range(m):
        for jj in range(n - 1):
            leftImg, rightImg = imgs[ii][jj], imgs[ii][jj + 1]
            if leftImg is not None and rightImg is not None:
                img = leftImg[:, leftImg.shape[1] - pixelOverlapX :]
                right = rightImg[:, :pixelOverlapX]
                shifty, shiftx, _, _ = xcorr2fft(img, right)
                if abs(shiftx) > maxshift or abs(shifty) > maxshift:
                    shiftx, shifty = 0.0, 0.0
            else:
                shifty, shiftx = 0.0, 0.0
            idx = (n - 1) * ii + jj
            b2_y[idx] = -shifty
            b2_x[idx] = N - pixelOverlapX - shiftx
            A2[idx, m * jj + ii] = -1
            A2[idx, m * (jj + 1) + ii] = 1

    A = np.vstack([A1, A2])
    bx = np.concatenate([b1_x, b2_x])
    by = np.concatenate([b1_y, b2_y])
    # take the matrix pseudoinverse for least squares solution
    pA = pinv(A)
    xposes = pA @ bx
    yposes = pA @ by
    # define the position of the top left image to be (0,0)
    xposes = xposes - xposes[0]
    yposes = yposes - yposes[0]
    # reshape positions to the grid size and round to nearest whole-pixel shift
    xpositions = matlabRound(xposes.reshape((m, n), order="F"))
    ypositions = matlabRound(yposes.reshape((m, n), order="F"))
    return np.stack([ypositions, xpositions], axis=2).astype(np.int64)
