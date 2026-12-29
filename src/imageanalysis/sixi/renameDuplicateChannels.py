from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def renameDuplicateChannels(channelLabels: Sequence[str]) -> list[str]:
    """
    Append _1, _2, ...

    to channel labels that occur more than once.

    Parameters
    ----------
        channelLabels : sequence of str

    Returns
    -------
        list of str
            the labels, duplicates numbered in their order, e.g. ['DAPI_1', 'SOX2',
            'DAPI_2']
    """
    clabel = list(channelLabels)
    for label in sorted(set(channelLabels)):
        ids = [i for i, name in enumerate(channelLabels) if name == label]
        if len(ids) > 1:
            for jj, idx in enumerate(ids):
                clabel[idx] = f"{label}_{jj + 1}"
    return clabel
