"""
Python port of imageanalysis/micropattern/micropatternPieVis.m.

A colony centered and cropped from its MIPs: contrast-adjusted channel images, an
overlay of up to three channels, and a pie chart with one channel per slice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from imageanalysis.general.shared import (
    imadjust,
    imwrite,
    mat2gray,
    matlabCast,
    matlabRound,
    num2str,
    stretchlim,
)
from imageanalysis.micropattern._pie import (
    MARGIN,
    N_CHANNELS,
    SCALEBAR_MICRON,
    cropRange,
    geometry,
    mipFiles,
    pad,
    readMIP,
    scale,
    sliceMasks,
)
from imageanalysis.micropattern._pie import overlay as makeOverlay
from imageanalysis.micropattern._pie import scalebar as drawScalebar

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from imageanalysis.micropattern.Colony import Colony


def micropatternPieVis(
    dataDir: Path, position: Colony, options: dict[str, Any]
) -> list[NDArray[np.float64]]:
    """
    Center and crop a colony from its MIPs; save channel images, overlays, a pie.

    Reads the MIPs of channels 0-3 (``mipFiles`` routes), contrast-adjusts each
    to its ``stretchlim`` limits (or ``options['Ilim']``), centers the colony in a
    300 pixel margin and whitens everything beyond the colony radius plus
    ``radialMargin``. Saves to ``dataDir``, with ``<channels>`` =
    ``num2str(options['channels'])`` (0-based):

    - ``<prefix>_DAPI.png``: channel 0
    - ``<prefix>_combined<channels>_<color>.png`` and ``..._<color>DAPI.png``: the
      overlay of the channels, and with 0.8 x channel 0 added
    - ``<prefix>_w%.4d.png``: each channel, numbered 0, 1, ... in the order of
      ``channels``
    - ``<prefix>_combined_<channels> .png``: a pie with one slice per channel, in
      ``pieOrder``, clockwise from the top
    - ``<prefix>_SegOverlay_centered.png`` with ``segOverlay``: the
      ``<filename>_SegOverlay.png`` in ``dataDir``, centered the same way

    The overlay and pie file names use ``channels`` also when it is not in options;
    MATLAB then errors.

    Parameters
    ----------
    dataDir : pathlib.Path
        folder with the MIP folders; the images are saved here
    position : Colony
        ``filenameFormat``, ``ID``, ``center``, ``radiusPixel``, ``radiusMicron``
    options : dict
        tol : array_like, optional
            4 x 2 saturation fractions per channel for stretchlim, default
            (0.01, 0.99)
        channels : sequence of int, optional
            channels of the overlay and pie, 0-based, default [1, 2, 3]
        pieOrder : sequence of int, optional
            position of each channel in the pie, 0-based, default in order
        scalebar : bool, optional
            draw a 50 micron scale bar, default True
        segOverlay : bool, optional
            also center the segmentation overlay, default False
        intensityScale : float, optional
            factor applied to the images, default 1
        color : str, optional
            'RGB' (default), 'CMY' or 'GM'
        outsideMargin : float, optional
            margin outside the disk in the crop, pixels, default 150
        radialMargin : float, optional
            margin of the disk beyond the colony radius, micron, default 25
        Ilim : sequence of array_like, optional
            contrast limits per channel, as returned, instead of stretchlim

    Returns
    -------
    list of numpy.ndarray
        contrast limits (low, high) in [0, 1] per channel
    """
    tol = np.asarray(
        options.get("tol", np.tile([0.01, 0.99], (N_CHANNELS, 1))), dtype=np.float64
    )
    channels = [int(c) for c in options.get("channels", [1, 2, 3])]
    order = [int(c) for c in options.get("pieOrder", range(len(channels)))]
    if len(order) != len(channels):
        raise ValueError("numel(order) cannot be different from numel(channels)")
    scalebar = bool(options.get("scalebar", True))
    segOverlay = bool(options.get("segOverlay", False))
    intensityScale = float(options.get("intensityScale", 1))
    color = options.get("color", "RGB")
    outsidemargin = float(options.get("outsideMargin", 150))
    radialMargin = float(options.get("radialMargin", 25))

    prefix, subDir, fnameFormat = mipFiles(dataDir, position)

    imgs: list[NDArray[np.float64]] = []
    Ilim: list[NDArray[np.float64]] = []
    img: NDArray[Any] = np.zeros((0, 0))
    for cii in range(N_CHANNELS):
        img = scale(readMIP(dataDir / subDir, fnameFormat, cii), intensityScale)
        if "Ilim" not in options:
            Ilim.append(stretchlim(img, tol[cii]))
        else:
            Ilim.append(np.asarray(options["Ilim"][cii], dtype=np.float64).ravel())
        # add margin
        imgs.append(pad(imadjust(img, Ilim[cii])))

    F, disk, xres, center, Rmax = geometry(position, imgs[0].shape, radialMargin)

    imgs_tmp = []
    for cii in range(N_CHANNELS):
        im = mat2gray(imgs[cii])
        im[disk] = 1  # change 1 to 0 to get black background
        imgs_tmp.append(im)

    # centered crop indices
    CM = matlabCast(center, np.dtype(np.uint16)).astype(np.float64)
    Rcrop = Rmax + int(matlabRound(np.array(outsidemargin / 2)))
    yrange = cropRange(CM[1], Rcrop)
    xrange = cropRange(CM[0], Rcrop)

    # 50um scalebar on DAPI image
    Npixels = int(matlabCast(np.array(SCALEBAR_MICRON / xres), np.dtype(np.uint16)))
    DAPIim = mat2gray(imgs_tmp[0][yrange, xrange])
    if scalebar:
        drawScalebar(DAPIim, Npixels)
    imwrite(DAPIim, dataDir / f"{prefix}_DAPI.png")

    if segOverlay:
        from PIL import Image

        segOverlay_in = np.asarray(
            Image.open(dataDir / f"{position.filename[:-4]}_SegOverlay.png")
        )
        X = np.zeros((*np.add(img.shape, 2 * MARGIN), 3), dtype=np.uint8)
        X[MARGIN : MARGIN + img.shape[0], MARGIN : MARGIN + img.shape[1], :] = (
            segOverlay_in[..., :3]
        )
        X[disk] = 255
        imwrite(X[yrange, xrange, :], dataDir / f"{prefix}_SegOverlay_centered.png")

    shown: list[NDArray[Any]] = [imgs_tmp[c] for c in channels]
    if len(channels) <= 2:
        shown += [disk] * (3 - len(channels))
    overlay = makeOverlay(shown, color)[yrange, xrange, :]
    if scalebar:
        drawScalebar(overlay, Npixels)
    channelStr = num2str(channels)
    imwrite(overlay, dataDir / f"{prefix}_combined{channelStr}_{color}.png")
    imwrite(
        0.8 * overlay + 0.8 * DAPIim[:, :, None],
        dataDir / f"{prefix}_combined{channelStr}_{color}DAPI.png",
    )
    for ci in range(len(channels)):
        imwrite(
            np.asarray(shown[ci], dtype=np.float64)[yrange, xrange],
            dataDir / f"{prefix}_w{ci:04d}.png",
        )

    # pie: one slice per channel
    N = len(channels)
    mask, lines = sliceMasks(F, N)
    slices = []
    for cii in range(N):
        im = mat2gray(shown[order[cii]])
        im[mask[cii]] = 0
        slices.append(im)
    combined = slices[0].copy()
    for im in slices[1:]:
        combined = combined + im
    combined[disk] = 1
    combined[lines] = 1
    combined = combined[yrange, xrange]
    if scalebar:
        drawScalebar(combined, Npixels)
    imwrite(combined, dataDir / f"{prefix}_combined_{channelStr} .png")
    return Ilim
