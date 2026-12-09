"""Check whether depth evidence covers an instance's recorded position."""

from dataclasses import dataclass

import numpy as np

from ..models import Frame, Observation
from .shape import axes


_NEIGHBORS = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
_MIN_SAMPLES = 14


def body_cleared(xyz, measured, rows, box):
    """Check that cleared rays reach across the body, including at image edges."""
    substantial = box.size >= 0.20
    if not substantial.any():
        return True
    if len(rows) < 0.20 * np.count_nonzero(measured):
        return False
    coordinates = (xyz[rows] - box.center) @ axes(box.yaw)[:, substantial]
    low, high = np.quantile(coordinates, (0.05, 0.95), axis=0)
    return bool(np.all(high - low >= 0.45 * box.size[substantial]))


@dataclass(frozen=True)
class _Patch:
    xyz: np.ndarray
    rgb: np.ndarray
    center: np.ndarray
    sizes: np.ndarray
    camera_origin: np.ndarray
    camera_forward: np.ndarray
    stamp_ns: int
    partial: bool


@dataclass(frozen=True)
class ThinReference:
    """Independent sensor samples from a previously observed shallow object."""

    patch: _Patch
    stable: bool = False
    pending: _Patch | None = None


def _capture_patch(observation: Observation, frame: Frame) -> _Patch | None:
    box = observation.box
    if frame.rgb is None or box is None:
        return None
    width, length = np.sort(box.size[:2])
    if not (0.065 <= length <= 0.70 and width >= 0.028 and
            box.size[2] <= min(0.075, 0.40 * length)):
        return None
    if box.partial and length > 0.30:
        return None
    height, columns = frame.raw_depth.shape
    indices = np.flatnonzero((observation.pixels >= 0) & (observation.pixels < height * columns))
    y, x = np.divmod(observation.pixels[indices], columns)
    depth = frame.raw_depth[y, x]
    pose = frame.T_map_camera
    z = (observation.xyz[indices] - pose[:3, 3]) @ pose[:3, 2]
    valid = np.isfinite(depth) & (depth > 0.1) & (np.abs(depth - z) < 0.043 + 0.010 * z)
    if box.partial:
        # The depth comparison uses a 3-by-3 neighborhood. For a cropped item,
        # keep only the samples whose neighborhoods were captured in full.
        valid &= (x >= 1) & (x < columns - 1) & (y >= 1) & (y < height - 1)
    if frame.person_mask is not None and len(depth):
        person = frame.person_mask[y, x]
        if np.mean(person) > 0.12:
            return None
        valid &= ~person
    rows = np.flatnonzero(valid)
    if len(rows) < _MIN_SAMPLES:
        return None
    if len(rows) > 96:
        rows = rows[np.linspace(0, len(rows) - 1, 96, dtype=int)]
    x, y, depth = x[rows], y[rows], depth[rows]
    pixels = np.column_stack((x, y, np.ones(len(x))))
    camera_points = pixels @ np.linalg.inv(frame.K).T * depth[:, None]
    xyz = camera_points @ pose[:3, :3].T + pose[:3, 3]
    return _Patch(xyz, frame.rgb[y, x], box.center, np.array((width, length)),
                  pose[:3, 3].copy(), pose[:3, 2].copy(), frame.stamp_ns, box.partial)


def _similar_view(patch, origin, forward):
    return np.linalg.norm(origin - patch.camera_origin) <= 0.055 and float(forward @ patch.camera_forward) >= 0.9985


def _same_footprint(a, b):
    if (a.partial or b.partial) and not _similar_view(a, b.camera_origin, b.camera_forward):
        return False
    change = float(np.linalg.norm(a.center - b.center))
    scale = np.minimum(a.sizes, b.sizes) / np.maximum(a.sizes, b.sizes)
    return change <= max(0.035, 0.23 * a.sizes[1]) and scale[0] >= 0.48 and scale[1] >= 0.73


def remember_thin_observation(previous: ThinReference | None, observation: Observation,
                              frame: Frame) -> ThinReference | None:
    """Refresh a stable witness from compatible matched observations."""
    if previous is not None and frame.stamp_ns <= (previous.pending or previous.patch).stamp_ns:
        return previous
    patch = _capture_patch(observation, frame)
    if patch is None:
        return previous
    if previous is None:
        return ThinReference(patch)
    old = previous.patch
    if _same_footprint(old, patch):
        if previous.stable and not old.partial and patch.partial:
            return previous
        return ThinReference(patch, stable=True)
    if _similar_view(old, patch.camera_origin, patch.camera_forward):
        # A different footprint from the same viewpoint is often the
        # exposed support or a nearby part, even if tracking accepted it.
        return previous
    if previous.pending is not None and _same_footprint(previous.pending, patch):
        return ThinReference(patch, stable=True)
    return ThinReference(old, previous.stable, pending=patch)


def _sample(reference: ThinReference | None, frame: Frame):
    if reference is None or not reference.stable or frame.rgb is None:
        return None
    patch = reference.patch
    pose = frame.T_map_camera
    if not _similar_view(patch, pose[:3, 3], pose[:3, 2]):
        return None
    xyz = (patch.xyz - pose[:3, 3]) @ pose[:3, :3]
    if np.any(xyz[:, 2] <= 0.08):
        return None
    pixels = np.rint((xyz @ frame.K[:2].T) / xyz[:, 2, None]).astype(np.intp)
    height, width = frame.raw_depth.shape
    x, y = pixels.T
    inside = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    if np.count_nonzero(inside) < max(_MIN_SAMPLES, 0.70 * len(x)):
        return None
    pixels = pixels[inside]
    neighbors = pixels[:, None, :] + _NEIGHBORS
    nx, ny = np.moveaxis(neighbors, -1, 0)
    sensor = frame.raw_depth[ny, nx]
    valid = np.isfinite(sensor) & (sensor > 0.1)
    valid_neighborhood = valid.sum(axis=1) >= 6
    minimum = np.min(np.where(valid, sensor, np.inf), axis=1)
    delta = minimum - xyz[inside, 2]
    colors = frame.rgb[ny, nx].astype(np.float32)
    dcolor = colors - patch.rgb[inside, None]
    change = np.sqrt(np.min(np.sum(dcolor * dcolor, axis=2), axis=1))
    person = (np.zeros(len(pixels), dtype=bool) if frame.person_mask is None
              else frame.person_mask[ny, nx].any(axis=1))
    return pixels, delta, change, valid_neighborhood, person


def thin_removal_evidence(reference: ThinReference | None, frame: Frame) -> dict | None:
    """Identify a changed surface behind a thin object in a comparable view."""
    sample = _sample(reference, frame)
    if sample is None:
        return None
    pixels, delta, change, depth_valid, person = sample
    eligible = depth_valid & ~person
    nearer = eligible & (delta < -0.040)
    if (np.mean(person) > 0.17 or np.mean(nearer) > 0.17 or
            np.count_nonzero(eligible) < max(_MIN_SAMPLES, 0.60 * len(eligible))):
        return None
    changed = eligible & (change >= 50.0)
    behind = changed & (delta > 0.008)
    if (np.count_nonzero(changed) < 0.69 * len(eligible) or
            np.count_nonzero(behind) < max(8, 0.43 * len(eligible))):
        return None
    if len(np.unique(pixels[behind] // 6, axis=0)) < 3:
        return None
    return {
        "evidence": "thin_surface_replaced",
        "reference_pixels": len(pixels),
        "color_changed": int(np.count_nonzero(changed)),
        "replaced_pixels": int(np.count_nonzero(behind)),
        "depth_clearance_m": round(float(np.median(delta[behind])), 4),
    }
