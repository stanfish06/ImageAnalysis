from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from imageanalysis.general.Metadata import Metadata


def listConditionLabels(meta: Metadata) -> list[str]:
    """
    Condition name of every position.

    Parameters
    ----------
    meta : Metadata
        with nPositions, posPerCondition and conditions

    Returns
    -------
    list of str
        one condition per position, in position order
    """
    npos = meta.nPositions or 0
    conditionStartPos = np.asarray(meta.conditionStartPos)
    if npos != int(np.sum(np.asarray(meta.posPerCondition))):
        raise ValueError("posPerCondition does not match nPositions")
    conditions = meta.conditionsLinear
    # condition index: the last condition starting at or before the position
    return [
        conditions[int(np.flatnonzero(ii >= conditionStartPos)[-1])]
        for ii in range(npos)
    ]
