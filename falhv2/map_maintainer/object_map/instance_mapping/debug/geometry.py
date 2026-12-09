"""Oriented instance box geometry shared by the viewers."""

import numpy as np


from ..mapping.shape import box_corners


_EDGES = np.asarray([(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit])
_DASH_FRACTIONS = np.arange(8, dtype=np.float32).reshape(4, 2) / 7


def box_edges(corners):
    return corners[_EDGES]


def box_dashes(box):
    start, end = box_edges(box_corners(box)).transpose(1, 0, 2)
    segments = start[:, None, None, :] + (end - start)[:, None, None, :] * _DASH_FRACTIONS[None, :, :, None]
    return segments.reshape(-1, 2, 3).astype(np.float32)
