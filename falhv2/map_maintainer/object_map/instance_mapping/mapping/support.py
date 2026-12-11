"""Evidence for the extent and visibility of a broad horizontal support."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SupportFootprint:
    height: float
    bounds: np.ndarray
    color: np.ndarray

    @property
    def spans(self):
        return self.bounds[1] - self.bounds[0]


def support_footprint(xyz, colors, box):
    short, long = np.sort(box.size[:2])
    if short < 0.17 or long < 0.27 or box.size[2] > 0.145 or len(xyz) < 60:
        return None
    height = float(np.median(xyz[:, 2]))
    top = np.abs(xyz[:, 2] - height) <= 0.021
    if top.sum() < max(45, 0.45 * len(xyz)):
        return None
    bounds = np.quantile(xyz[top, :2], [0.02, 0.98], axis=0)
    if (bounds[1] - bounds[0]).min() < 0.15:
        return None
    color = np.median(colors[top], axis=0)
    return SupportFootprint(height, bounds, color / max(60.0, color.sum()))


def compatible_support(first, second):
    if first is None or second is None:
        return False
    if abs(first.height - second.height) > 0.029 or np.max(np.abs(first.color - second.color)) > 0.066:
        return False
    shared = (np.minimum(first.bounds[1], second.bounds[1])
              - np.maximum(first.bounds[0], second.bounds[0]))
    overlap = np.prod(np.maximum(shared, 0.0))
    smallest = min(np.prod(first.spans), np.prod(second.spans))
    return overlap >= 0.32 * smallest


def measured_support_patch(footprint, existing, observed, voxel):
    """Find measured surface regions connected to the known support."""
    tolerance = min(0.035, max(0.025, voxel))
    known = existing.xyz[existing.measured & (np.abs(existing.xyz[:, 2] - footprint.height) <= tolerance), :2]
    colors = observed.colors.astype(float)
    chroma = colors / np.maximum(60, colors.sum(axis=1, keepdims=True))
    xy = observed.xyz[:, :2]
    within = ((xy >= footprint.bounds[0] - 0.24) & (xy <= footprint.bounds[1] + 0.24)).all(axis=1)
    rows = np.flatnonzero(observed.measured & within
                          & (np.abs(observed.xyz[:, 2] - footprint.height) <= tolerance)
                          & (np.max(np.abs(chroma - footprint.color), axis=1) < 0.065))
    if len(known) < 20 or len(rows) < 24:
        return None
    gap = cKDTree(known).query(xy[rows])[0]
    shared = gap <= max(0.045, 1.6 * voxel)
    if shared.sum() < max(10, 0.22 * len(rows)):
        return None

    # Keep components that contain measured points aligned with the old
    # support. A nearby object can otherwise extend its bounding rectangle.
    cells = np.floor(xy[rows] / max(0.038, 1.5 * voxel)).astype(np.int32)
    cells -= cells.min(axis=0)
    u, v = cells.T
    occupied = np.zeros(cells.max(axis=0) + 1, dtype=bool)
    occupied[u, v] = True
    components, count = label(occupied, structure=np.ones((3, 3), dtype=bool))
    tags = components[u, v]
    connected = np.bincount(tags[shared], minlength=count + 1)[tags] >= 6
    return rows[connected], gap[connected]


def support_cleared(xyz, measured, source_rows, farther, footprint):
    """Require cleared rays to cover the support itself across its footprint."""
    top = np.abs(xyz[:, 2] - footprint.height) <= 0.029
    covered = top & measured
    if covered.sum() < 24:
        return False
    # Spatial coverage keeps one dense patch, such as an object resting on
    # the support, from dominating the absence vote for the whole instance.
    cells = np.floor(xyz[:, :2] / 0.055).astype(np.int32)
    # Count occupied cells with a 1-D key. Bounds are identical whether the
    # original rays or one representative of each occupied cell is used.
    rows = source_rows[farther]
    visible = cells[covered]
    cleared = cells[rows[covered[rows]]]
    if not len(cleared):
        return False
    keys = (cells[:, 0].astype(np.int64) << 32) | cells[:, 1].astype(np.uint32)
    expected = len(np.unique(keys[covered]))
    count = len(np.unique(keys[rows[covered[rows]]]))
    return (expected >= 9 and count >= 0.64 * expected
            and bool(np.all(np.ptp(cleared, axis=0) >= 0.67 * np.ptp(visible, axis=0))))
