from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# ^ means starts with
_WELL_NAME = re.compile(r"(_| )[ABCDEFGH][0-9]+|^[ABCDEFGH][0-9]+")


def getPlateFileNames(
    listing: Sequence[str | Path], conditions: Sequence[str] | Sequence[Sequence[str]]
) -> tuple[list[list[list[str]]], list[list[str | None]]]:
    """
    Sort plate files (named A1, B3, ...) into a rows x columns grid of wells.

    source: getPlateFileNames.m

    Parameters
    ----------
    listing : sequence of str or pathlib.Path
        image files in the data directory; only the file names are used
    conditions : sequence of str, or sequence of sequence of str
        condition labels following the plate layout; a flat sequence is one row

    Returns
    -------
    fileNames : list of list of list of str
        file names per well, indexed ``[row][column]``; empty wells hold ``[]``
    wellNames : list of list of str or None
        well name (e.g. ``"B3"``) per well, ``None`` for empty wells

    Notes
    -----
    The grid starts with the shape of ``conditions`` and grows when a file names a
    well outside it, as MATLAB cell arrays do.
    """
    nRows = len(conditions)
    nCols = max((len(row) for row in conditions if not isinstance(row, str)), default=0)
    if nCols == 0:
        nRows, nCols = 1, len(conditions)

    fileNames: list[list[list[str]]] = [
        [[] for _ in range(nCols)] for _ in range(nRows)
    ]
    wellNames: list[list[str | None]] = [[None] * nCols for _ in range(nRows)]

    for entry in listing:
        fileName = Path(entry).name
        match = _WELL_NAME.search(fileName)
        if match is None:
            continue
        # strip off the underscore or space
        wellName = match.group(0).lstrip("_ ")
        rowIdx = ord(wellName[0]) - ord("A")
        colIdx = int(wellName[1:]) - 1

        # grow the grid like MATLAB does when assigning outside a cell array
        while len(fileNames) <= rowIdx:
            fileNames.append([[] for _ in range(nCols)])
            wellNames.append([None] * nCols)
        if colIdx >= nCols:
            nCols = colIdx + 1
            for fileRow, wellRow in zip(fileNames, wellNames, strict=True):
                fileRow.extend([] for _ in range(nCols - len(fileRow)))
                wellRow.extend([None] * (nCols - len(wellRow)))

        fileNames[rowIdx][colIdx].append(fileName)
        wellNames[rowIdx][colIdx] = wellName

    return fileNames, wellNames
