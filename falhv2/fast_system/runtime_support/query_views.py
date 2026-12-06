"""Bounded, immutable image evidence for optional query-time verification.

No inference or pipeline hook lives here. A frame builder shares one context
thumbnail between its views; the red rectangle is drawn only when queried.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, eq=False)
class QueryView:
    masked_rgb: np.ndarray
    context_rgb: np.ndarray
    bounds: tuple[int, int, int, int]

    def materialize(self):
        """Return model inputs without modifying the shared unmarked context."""
        context = self.context_rgb.copy()
        x1, y1, x2, y2 = self.bounds
        cv2.rectangle(context, (x1, y1), (x2, y2), (255, 0, 0), 3)
        return dict(masked_rgb=self.masked_rgb, context_rgb=context)


class FrameQueryViewBuilder:
    def __init__(self, rgb, crop_size=256, max_context_side=640):
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
            raise ValueError('Query evidence requires nonempty uint8 HWC RGB')
        if not 16 <= crop_size <= 1024 or not 32 <= max_context_side <= 2048:
            raise ValueError('Query thumbnail dimensions are outside supported bounds')
        self._rgb = rgb
        self._crop_size = int(crop_size)
        self._max_context_side = int(max_context_side)
        self._context = None

    def make(self, mask):
        mask = np.asarray(mask)
        if mask.shape != self._rgb.shape[:2] or mask.dtype != np.bool_:
            raise ValueError('Query evidence requires an aligned boolean instance mask')
        rows = np.flatnonzero(mask.any(axis=1))
        if not len(rows):
            return None  # Missing evidence must not become an unmasked RGB crop.
        columns = np.flatnonzero(mask.any(axis=0))
        x1, x2 = int(columns[0]), int(columns[-1]) + 1
        y1, y2 = int(rows[0]), int(rows[-1]) + 1
        margin = max(3, int(max(x2 - x1, y2 - y1) * .08))
        height, width = mask.shape
        left, top = max(0, x1 - margin), max(0, y1 - margin)
        right, bottom = min(width, x2 + margin), min(height, y2 + margin)
        crop = self._rgb[top:bottom, left:right].copy()
        crop[~mask[top:bottom, left:right]] = 127
        side = max(crop.shape[:2])
        canvas = np.full((side, side, 3), 127, np.uint8)
        offset_y, offset_x = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
        canvas[offset_y:offset_y + crop.shape[0], offset_x:offset_x + crop.shape[1]] = crop
        masked = cv2.resize(canvas, (self._crop_size, self._crop_size), interpolation=cv2.INTER_AREA)
        masked.flags.writeable = False
        if self._context is None:
            scale = min(1., self._max_context_side / max(height, width))
            shape = (max(1, round(width * scale)), max(1, round(height * scale)))
            self._context = (self._rgb.copy() if scale == 1. else
                             cv2.resize(self._rgb, shape, interpolation=cv2.INTER_AREA))
            self._context.flags.writeable = False
        context_h, context_w = self._context.shape[:2]
        bounds = (round(x1 * context_w / width), round(y1 * context_h / height),
                  round(x2 * context_w / width), round(y2 * context_h / height))
        return QueryView(masked, self._context, bounds)
