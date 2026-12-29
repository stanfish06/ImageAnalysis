from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

# MIP file types, in the order they are tried
_EXTS = (".jpg", ".tif", ".png")


def parse_MIP_names(
    mipDir: str | Path, nucChannel: int, ti: int = 0
) -> tuple[list[str], str]:
    """
    Position names of the MIP files of the nuclear channel, and their file suffix.

    MIP files may or may not end with a time index (e.g. ``_t0000.tif``), depending
    on preprocessing options. ``barename + suffbare % channel`` is the MIP file of
    a position and channel.

    Parameters
    ----------
    mipDir : str or pathlib.Path
        folder with the MIPs
    nucChannel : int
        channel number in the file names
    ti : int, optional
        0-based time point (MATLAB: 1-based), for files with a time index

    Returns
    -------
    barenames : list of str
        file names before ``_w<nucChannel>``, sorted by file name as MATLAB's dir
    suffbare : str
        ``_w%.4d<ext>`` or ``_w%.4d_t<ti><ext>``

    Raises
    ------
    FileNotFoundError
        when no MIP of the nuclear channel exists (MATLAB errors indexing past its
        list of file types before reaching its message)
    """
    mipDir = Path(mipDir)
    names = sorted(p.name for p in mipDir.iterdir() if p.is_file())

    def listing(pattern: str) -> list[str]:
        return [name for name in names if fnmatchcase(name, pattern)]

    # determine mip extension/filetype
    ext = next(
        (e for e in _EXTS if listing(f"*_MIP*_w{nucChannel:04d}*{e}")),
        None,
    )
    if ext is None:
        raise FileNotFoundError("no MIP files matching the expected pattern were found")

    suffbare = "_w%.4d" + ext
    found = listing(f"*_MIP*_w{nucChannel:04d}{ext}")
    if not found:
        suffbare = "_w%.4d" + f"_t{ti:04d}" + ext
        found = listing(f"*_w{nucChannel:04d}_t{ti:04d}{ext}")

    marker = f"_w{nucChannel:04d}"
    return [name[: name.find(marker)] for name in found], suffbare
