"""
Conversions between mat-io values and Python values.

Shared by the ``.mat`` load and save of ``Metadata`` and ``Position``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


def emptyDouble() -> NDArray[np.float64]:
    """MATLAB ``[]``."""
    return np.empty((0, 0), dtype=np.float64)


def toCell(
    value: list[Any], isGrid: bool, convert: Callable[[Any], Any] | None = None
) -> NDArray[np.object_]:
    """
    Build a MATLAB cell array: 1 x n for a flat list, rows x columns for a grid.

    Parameters
    ----------
    value : list
    isGrid : bool
        treat ``value`` as a list of rows
    convert : callable or None, optional
        applied to every entry; numbers become doubles and None ``[]`` by default
    """
    rows: list[list[Any]] = value if isGrid else [value]
    nCols = max((len(row) for row in rows), default=0)
    cell = np.empty((len(rows), nCols), dtype=object)
    for i in range(len(rows)):
        for j in range(nCols):
            item = rows[i][j] if j < len(rows[i]) else None
            if convert is not None:
                cell[i, j] = convert(item)
            elif item is None:
                cell[i, j] = emptyDouble()
            elif isinstance(item, str):
                cell[i, j] = item
            else:
                cell[i, j] = np.float64(item)
    return cell


def isEmpty(value: Any) -> bool:
    """
    Check for MATLAB ``[]``, including never-assigned cells of ``cell(n, m)``.

    Parameters
    ----------
    value : Any
        value as returned by mat-io
    """
    from matio.utils.matclass import MatlabCanonicalEmpty

    return isinstance(value, MatlabCanonicalEmpty) or np.size(value) == 0


def toStr(value: Any) -> str:
    """
    Turn a MATLAB char array loaded by mat-io into str.

    Parameters
    ----------
    value : Any
    """
    return "".join(str(x) for x in np.asarray(value).ravel())


def fromCell(cell: NDArray[Any], convert: Callable[[Any], Any]) -> list[Any]:
    """
    Turn a MATLAB cell array into a flat list (vector cell) or a list of rows.

    Parameters
    ----------
    cell : numpy.ndarray
        object array as returned by mat-io
    convert : callable
        applied to every non-empty entry; empty entries become ``[]``
    """
    cell = np.atleast_2d(cell)

    def entry(item: Any) -> Any:
        return [] if isEmpty(item) else convert(item)

    if 1 in cell.shape:
        return [entry(item) for item in cell.ravel(order="F")]
    return [[entry(item) for item in row] for row in cell]


def isUnset(value: Any) -> bool:
    """
    Check for a property or field that is missing (None) or MATLAB ``[]``.

    Only 0x0 counts as unset: an empty array with a shape, e.g. ``zeros(0, 2)`` for
    XY at a time point without cells, is a value.
    """
    return value is None or (isEmpty(value) and np.shape(value) in {(), (0, 0)})


def hasFields(value: Any) -> bool:
    """Check for a struct with fields; ``struct()`` and ``[]`` have none."""
    return not isUnset(value) and np.asarray(value).dtype.names is not None


def vector(value: Any, dtype: type[np.generic]) -> NDArray[Any]:
    """MATLAB row or column vector -> 1-D array."""
    return np.asarray(value).ravel(order="F").astype(dtype)


def column(value: Any) -> NDArray[np.float64]:
    """1-D array -> MATLAB column vector of doubles."""
    return np.asarray(value, dtype=np.float64).reshape(-1, 1)


def row(value: Any) -> NDArray[np.float64]:
    """1-D array or None -> MATLAB row vector of doubles, or ``[]``."""
    if value is None:
        return emptyDouble()
    return np.asarray(value, dtype=np.float64).reshape(1, -1)


def scalar(value: float | None) -> NDArray[np.float64]:
    """Turn a number or None into a MATLAB double, or ``[]``."""
    if value is None:
        return emptyDouble()
    return np.array([[value]], dtype=np.float64)


def emptyStruct() -> NDArray[Any]:
    """MATLAB ``struct()``: 1x1 with no fields."""
    from matio.utils.matclass import EmptyMatStruct

    return EmptyMatStruct(np.empty((1, 1), dtype=object))


def structArray(elements: Sequence[Mapping[str, Any]]) -> NDArray[Any]:
    """
    Build a 1 x n MATLAB struct array; a field an element lacks is ``[]``.

    Parameters
    ----------
    elements : sequence of mapping
        field name -> MATLAB value, one mapping per element
    """
    from matio.utils.matclass import EmptyMatStruct

    names = list(dict.fromkeys(name for element in elements for name in element))
    if not names:
        return EmptyMatStruct(np.empty((1, max(len(elements), 1)), dtype=object))
    array = np.empty((1, len(elements)), dtype=[(name, object) for name in names])
    for i, element in enumerate(elements):
        for name in names:
            value = element.get(name)
            array[0, i][name] = emptyDouble() if value is None else value
    return array
