from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence

# extensions whose series are positions; other formats (vsi) store the same picture
# at several resolutions as series
_SERIES_EXTENSIONS = (".lif", ".nd2")


def makeMIP_bioformats(
    filename: str | Path,
    barefname: str,
    position: int | None,
    channel: int,
    outputdir: str | Path | None = None,
    saveidx: bool = False,
    tmax: int | None = None,
    zrange: Sequence[int] | None = None,
) -> NDArray[np.uint16]:
    """
    Maximum intensity projection of one channel of a file, saved per position.

    Writes ``<barefname>_MIP_p%.4d_w%.4d.tif`` (one page per time point) and, with
    saveidx, ``<barefname>_MIPidx_p%.4d_w%.4d.tif`` (uint8, the 1-based index into
    zrange of the brightest slice, as MATLAB writes it). Without a position the
    names have no ``_p%.4d``. For .lif and .nd2 files with several series, every
    series is a position and is written under its 0-based series index.

    A zrange of one slice reads that slice; MATLAB reads the first slice of the
    stack whatever zrange holds (docs/issues.md).

    Parameters
    ----------
    filename : str or pathlib.Path
        file Bio-Formats can read
    barefname : str
        file name without position, for the output names
    position : int or None
        position index for the output names
    channel : int
        0-based channel
    outputdir : str or pathlib.Path, optional
        default the MIP folder next to the file
    saveidx : bool, optional
        also save the index of the brightest slice
    tmax : int, optional
        last time point to process, default all
    zrange : sequence of int, optional
        0-based z slices to project (MATLAB: 1-based), default all

    Returns
    -------
    numpy.ndarray
        MIP of the last series, rows x columns (x time points if more than one)

    Raises
    ------
    ValueError
        when the channel exceeds the number of channels
    """
    import tifffile
    from bioio import BioImage

    filename = Path(filename)
    reader = BioImage(filename)
    if outputdir is None:
        outputdir = filename.parent / "MIP"
    outputdir = Path(outputdir)
    outputdir.mkdir(parents=True, exist_ok=True)

    # we only want to loop over series for lif and nd2 files
    N = len(reader.scenes) if filename.suffix in _SERIES_EXTENSIONS else 1

    MIP = np.zeros(0, dtype=np.uint16)
    for si in range(N):
        print(f"reading series {si + 1}")
        reader.set_scene(si)
        dims = reader.dims
        ci = channel
        if ci + 1 > dims.C:
            raise ValueError("channel exceeds number of channels")
        tmax = dims.T if tmax is None else min(dims.T, tmax)
        if zrange is None or len(zrange) == 0:
            zrange = list(range(dims.Z))

        MIP = np.zeros((dims.Y, dims.X, tmax), dtype=np.uint16)
        MIPidx = np.zeros((dims.Y, dims.X, tmax), dtype=np.uint8)
        for ti in range(tmax):
            im = np.asarray(reader.get_image_data("ZYX", C=ci, T=ti))[list(zrange)]
            if len(zrange) > 1:
                MIP[:, :, ti] = im.max(axis=0)
                # first brightest slice, 1-based
                MIPidx[:, :, ti] = im.argmax(axis=0) + 1
            else:
                MIP[:, :, ti] = im[0]

        # MIP
        if len(reader.scenes) > 1 and filename.suffix in _SERIES_EXTENSIONS:
            pi: int | None = si
            warnings.warn(
                "multiple series lif, assuming all positions are in single file",
                UserWarning,
                stacklevel=2,
            )
        else:
            pi = position
        if pi is not None:
            fname = outputdir / f"{barefname}_MIP_p{pi:04d}_w{ci:04d}.tif"
            idxfname = outputdir / f"{barefname}_MIPidx_p{pi:04d}_w{ci:04d}.tif"
        else:
            fname = outputdir / f"{barefname}_MIP_w{ci:04d}.tif"
            idxfname = outputdir / f"{barefname}_MIPidx_w{ci:04d}.tif"

        print("saving MIP")
        # one page per time point, as MATLAB's imwrite append
        tifffile.imwrite(
            fname, np.moveaxis(MIP, -1, 0), photometric="minisblack", metadata=None
        )
        if saveidx:
            print("saving MIPidx")
            tifffile.imwrite(
                idxfname,
                np.moveaxis(MIPidx, -1, 0),
                photometric="minisblack",
                metadata=None,
            )
        MIP = np.squeeze(MIP)
    return MIP
