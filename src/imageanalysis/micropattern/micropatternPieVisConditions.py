from __future__ import annotations

from pathlib import Path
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
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from imageanalysis.general.Metadata import Metadata
    from imageanalysis.micropattern.Colony import Colony

# overlay file name suffix per color option
_COLOR_SUFFIX = {"CMY": "CMY", "RGB": "RGB", "GM": "MG"}


def micropatternPieVisConditions(
    dataDir: Path | Sequence[Path],
    positions: Sequence[Colony],
    options: dict[str, Any],
    meta: Metadata,
) -> None:
    """
    Combine colonies into one pie chart, one slice per colony, and save it.

    For each position in ``options['positionIdx']`` reads the MIPs of channels 0-3
    (as ``micropatternPieVis``), contrast-adjusts them with limits shared by all
    these positions (the lowest low and highest high of their ``stretchlim``
    limits; with ``invisiblePos``, of those positions only), centers and crops each
    colony, and fills slice k of the pie with position k, clockwise from the top.
    Saves to ``dataDir`` (its first entry if a list), with ``<conditions>`` the
    conditions of the positions, each followed by '_', and ``<positions>`` =
    ``num2str(positionIdx)`` (0-based):

    - ``poscombined_<conditions>_<positions>_w%.4d.png``: the pie of each channel,
      numbered 0-3
    - ``poscombined_<conditions>_<positions>_<color>.png`` and ``..._DAPI_<color>.png``:
      the overlay of three channels (the lines and the outside where fewer are
      given), and with the nuclear channel added; color 'GM' is saved as 'MG'

    The slices use the crop size, angle grid and outside mask of the last position,
    so all positions need the same radius. Each image is padded from its own size
    (MATLAB: the size of the last image read; the crops are the same while they fit). The MIPs of the invisible positions are
    read as Andor files (``<prefix>_zslices/<prefix>_MIP_w%.4d.tif``), from the
    entry of ``dataDir`` with their own index when it is a list, as in MATLAB. The
    filtered-MIP check reads the folder of each position (MATLAB: ``dataDir``,
    which errors for a list).

    Parameters
    ----------
    dataDir : pathlib.Path or sequence of pathlib.Path
        folder with the MIP folders, or one per selected position
    positions : sequence of Colony
        all positions; ``filenameFormat``, ``ID``, ``center``, ``radiusPixel``,
        ``radiusMicron``
    options : dict
        positionIdx : sequence of int
            positions to combine, 0-based, one slice each
        tol : array_like, optional
            4 x 2 saturation fractions per channel, default (0.01, 0.99)
        channels : sequence of int, optional
            channels of the overlay, 0-based, default [1, 2, 3]
        invisiblePos : sequence of int, optional
            positions that set the contrast limits instead, 0-based
        intensityScale : sequence of float, optional
            factor per selected position, default 1
        color : str, optional
            'RGB' (default), 'CMY' or 'GM'
        outsideMargin : float, optional
            margin outside the disk in the crop, pixels, default 150
        radialMargin : float, optional
            margin of the disk beyond the colony radius, micron, default 25
        scalebar : bool, optional
            draw a 50 micron scale bar on the overlays, default False
        overlayweights : sequence of float, optional
            weights of the overlay and the nuclear channel, default (0.8, 0.8)
    meta : Metadata
        ``conditions``, ``posPerCondition`` (``conditionStartPos``), ``nucChannel``
    """
    tol = np.asarray(
        options.get("tol", np.tile([0.01, 0.99], (N_CHANNELS, 1))), dtype=np.float64
    )
    channels = [int(c) for c in options.get("channels", [1, 2, 3])]
    positionIdx = [int(p) for p in options["positionIdx"]]
    invisiblePos = [int(p) for p in options.get("invisiblePos", [])]
    M = len(invisiblePos)
    if M > 0:
        print("using invisible positions for contrast")
    intensityScale = np.asarray(
        options.get("intensityScale", np.ones(len(positionIdx))), dtype=np.float64
    ).ravel()
    color = options.get("color", "RGB")
    if color not in _COLOR_SUFFIX:
        raise ValueError("invalid color option")
    outsidemargin = float(options.get("outsideMargin", 150))
    radialMargin = float(options.get("radialMargin", 25))
    scalebar = bool(options.get("scalebar", False))
    imweight, dapiweight = (
        (float(options["overlayweights"][0]), float(options["overlayweights"][1]))
        if "overlayweights" in options
        else (0.8, 0.8)
    )

    def folder(k: int) -> Path:
        if isinstance(dataDir, Path):
            return dataDir
        return Path(dataDir[k])

    # determine condition index for each position
    startPos = meta.conditionStartPos
    conditionIdx = sorted(
        {int(np.flatnonzero(pi >= startPos)[-1]) for pi in positionIdx}
    )

    # RESTRICT POSITIONS TO SELECTED POSITIONS
    selected = [positions[pi] for pi in positionIdx]
    N = len(selected)

    # read data and find contrast limits
    imgs: list[list[NDArray[Any]]] = []
    Ilim: list[NDArray[np.float64]] = []
    for pi in range(N):
        print(f"position {pi}")
        d = folder(pi)
        _, subDir, fnameFormat = mipFiles(d, selected[pi])
        row = []
        for cii in range(N_CHANNELS):
            img = readMIP(d / subDir, fnameFormat, cii, selected[pi])
            img = scale(img, float(intensityScale[pi]))
            row.append(img)
            lowhigh = stretchlim(img, tol[cii])
            if pi == 0:
                Ilim.append(lowhigh)
            else:
                Ilim[cii] = np.array(
                    [min(Ilim[cii][0], lowhigh[0]), max(Ilim[cii][1], lowhigh[1])]
                )
        imgs.append(row)

    # read additional positions for contrast
    for pi in range(M):
        invisible = positions[invisiblePos[pi]]
        prefix = invisible.filename.replace("_FusionStitcher", "").replace(".ims", "")
        d = folder(pi)
        for cii in range(N_CHANNELS):
            img = readMIP(d / f"{prefix}_zslices", prefix + "_MIP_w%.4d.tif", cii)
            lowhigh = stretchlim(img, tol[cii])
            if pi == 0:
                Ilim[cii] = lowhigh  # uncomment this to only use invisible pos
            Ilim[cii] = np.array(
                [min(Ilim[cii][0], lowhigh[0]), max(Ilim[cii][1], lowhigh[1])]
            )

    # adjust contrast, center and crop
    xres = 1.0
    F = np.zeros((0, 0))
    disk = np.zeros((0, 0), dtype=bool)
    cropped: list[list[NDArray[np.float64]]] = []
    for pi in range(N):
        padded = [pad(imadjust(imgs[pi][cii], Ilim[cii])) for cii in range(N_CHANNELS)]
        F, disk, xres, center, Rmax = geometry(
            selected[pi], padded[0].shape, radialMargin
        )
        # centered crop indices
        Rcrop = Rmax + int(matlabRound(np.array(outsidemargin / 2)))
        yrange = cropRange(center[1], Rcrop)
        xrange = cropRange(center[0], Rcrop)
        cropped.append([mat2gray(im)[yrange, xrange] for im in padded])
        F = F[yrange, xrange]
        disk = disk[yrange, xrange]

    # PIE SLICE MASKS
    mask, lines = sliceMasks(F, N)

    pieslices = []
    for pi in range(N):
        row = []
        for cii in range(N_CHANNELS):
            im = cropped[pi][cii].copy()
            im[mask[pi]] = 0
            im[disk] = 1
            im[lines] = 1
            row.append(im)
        pieslices.append(row)

    condstr = "".join(f"{meta.conditionsLinear[c]}_" for c in conditionIdx)
    name = f"poscombined_{condstr}_{num2str(positionIdx)}"
    out = folder(0)
    combined = []
    for cii in range(N_CHANNELS):
        total = pieslices[0][cii].copy()
        for pi in range(1, N):
            total = total + pieslices[pi][cii]
        combined.append(total)
        # save combination
        imwrite(total, out / f"{name}_w{cii:04d}.png")

    # scalebar parameters
    scalebarNpixels = int(
        matlabCast(np.array(SCALEBAR_MICRON / xres), np.dtype(np.uint16))
    )

    imgs_tmp = [
        combined[channels[i]]
        if i < len(channels)
        else (lines | disk).astype(np.float64)
        for i in range(3)
    ]
    DAPIim = combined[meta.nucChannel or 0]
    overlay = makeOverlay(imgs_tmp, color)
    if scalebar:
        drawScalebar(overlay, scalebarNpixels)
    suffix = _COLOR_SUFFIX[color]
    imwrite(overlay, out / f"{name}_{suffix}.png")
    imwrite(
        imweight * overlay + dapiweight * DAPIim[:, :, None],
        out / f"{name}_DAPI_{suffix}.png",
    )
