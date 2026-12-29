from __future__ import annotations

import math
import re
from pathlib import Path

# extensions whose position index is an _F<number> suffix
_F_EXT = (".ims", ".tif", ".vsi")


def parseFilename(
    fname: str | Path, dataDir: str | Path | None = None
) -> tuple[str, int | float | None]:
    """
    Split a raw data filename into its bare name and position index.

    - .ims, .tif, .vsi: ``<bare>_F<number><ext>`` gives (``<bare>``, number);
      without an ``_F<number>`` part, the name before the extension and None
    - .nd2 with one series: ``<bare>_<4 digits>.nd2`` gives (``<bare>``, the
      digits); an unnumbered name is the first of a list (0) if
      ``<name>_0001.nd2`` exists in dataDir, otherwise it stands alone (None)
    - .nd2 with several series, .lif: (name, None)

    Parameters
    ----------
    fname : str or pathlib.Path
        filename, with or without a directory
    dataDir : str or pathlib.Path, optional
        folder of the file, default the directory of fname

    Returns
    -------
    barefname : str
    pidx : int, float or None
        position index as written in the filename (0-based in the lab's naming);
        a float only for a non-integer number after _F

    Raises
    ------
    ValueError
        for another extension; MATLAB errors because barefname is never assigned
    """
    path = Path(fname)
    ext = path.suffix
    if dataDir is None or str(dataDir) == "":
        dataDir = path.parent
    dataDir = Path(dataDir)

    # filename without extension
    bare = path.stem
    # put the extension back on for comparisons below
    filename = bare + ext

    if ext in _F_EXT:
        # strsplit(filename,{'_',ext}) collapses adjacent delimiters
        s = re.split(
            "(?:" + "|".join(re.escape(d) for d in ("_", ext)) + ")+", filename
        )
        teststr = s[-2]
        pidx: int | float | None
        if teststr.startswith("F"):
            numstr = teststr[1:]
            pidx = _str2double(numstr)
            suff = ext if pidx is None else "_" + teststr + ext
        else:
            pidx = None
            suff = ext
        barefname = filename.split(suff)[0]
        return barefname, pidx

    if ext == ".nd2":
        from bioio import BioImage

        ns = len(BioImage(dataDir / filename).scenes)
        if ns == 1:
            matches = list(re.finditer("_[0-9][0-9][0-9][0-9]" + ext, filename))
            if len(matches) == 1:
                # if there is a matching number at the end of the filename
                match = matches[0]
                return filename[: match.start()], int(match.group()[1 : -len(ext)])
            if not matches:
                # if there isn't a number matching the above pattern at the end of
                # the filename, it could either be first in the list of numbered
                # files or by itself (not part of a list); look for the next file
                # in the list
                if (dataDir / f"{bare}_0001{ext}").is_file():
                    return bare, 0
                return bare, None
            raise ValueError(f"{filename} matches _#### more than once")
        # multiple series nd2 file
        return bare, None

    if ext == ".lif":
        # multiple series lif file
        return bare, None

    raise ValueError(f"parseFilename does not handle {ext!r} files")


def _str2double(text: str) -> int | float | None:
    """MATLAB's str2double for a plain decimal number; None where it gives NaN."""
    try:
        value = float(text)
    except ValueError:
        return None
    if math.isnan(value):
        return None
    return int(value) if value.is_integer() else value
