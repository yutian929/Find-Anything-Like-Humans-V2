"""Check whether depth evidence covers an instance's recorded position."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..frontend.rgbd import camera_rays
from ..models import Frame, Observation
from .shape import axes


_NEIGHBORS = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
_MIN_SAMPLES = 14


def _ray_scale(x, y, intrinsics):
    """Convert optical-axis depth to distance along the camera ray."""
    return np.linalg.norm(camera_rays(x, y, intrinsics), axis=1)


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


@dataclass
class ClearanceHistory:
    revision: int
    samples: deque = field(default_factory=deque)


def surface_clearance(track, projected, frame, delta, valid, person, config):
    """Accumulate independent depth rays against the same measured surface rows."""
    history = track.clearance_history
    if history is not None and history.revision != track.geometry_revision:
        history = track.clearance_history = None
    stamp = frame.stamp_ns
    window_ns = int((config.removal_evidence_window_s or config.absence_reset_s) * 1e9)
    if history is not None:
        while history.samples and stamp - history.samples[0][0] > window_ns:
            history.samples.popleft()
        if history.samples and stamp < history.samples[-1][0]:
            history = track.clearance_history = None

    z_squared = projected.depth ** 2
    tolerance = 0.028 + 0.013 * z_squared
    available = valid & projected.measured & ~person
    count = int(np.count_nonzero(available))
    minimum = max(config.min_depth_samples, _MIN_SAMPLES)
    reference_count = np.count_nonzero(track.surface.measured)
    foreground = valid & (delta < -tolerance)
    if (count < max(minimum, 0.46 * reference_count)
            or np.count_nonzero(foreground | person) > 0.15 * len(valid)):
        track.clearance_history = None
        return None
    released = available & (delta > tolerance)
    if np.count_nonzero(released) < max(minimum, 0.40 * count):
        track.clearance_history = None
        return None

    # Distance-squared allowance limits spurious clearance from range noise.
    # A small depth difference also needs a visible change from the stored
    # surface. Very clear rays work with depth alone.
    strong = released & (delta > 0.065 + 0.016 * z_squared)
    deep = strong & (delta > 0.14 + 0.018 * z_squared)
    n_strong = np.count_nonzero(strong)
    if n_strong < 0.29 * count or (n_strong < 0.56 * count and np.count_nonzero(deep) < 0.13 * count):
        return None
    if frame.rgb is not None:
        color = frame.rgb.reshape(-1, 3)[projected.pixels].astype(np.int16)
        old_color = track.colors[projected.rows].astype(np.int16)
        similar = (np.abs(color - old_color).max(axis=1) <= 35)
        if np.count_nonzero(available & similar & (np.abs(delta) <= tolerance)) >= 0.26 * count:
            track.clearance_history = None
            return None
        released &= strong | ~similar
        # Use the configured ray quorum when almost all historical measured
        # support is visible. The physical size of the object is immaterial.
        if (not track.box.partial and count >= 0.80 * reference_count
                and n_strong >= 0.40 * count and np.count_nonzero(deep) >= max(3, 0.16 * count)
                and np.count_nonzero(released) >= 0.55 * count
                and np.count_nonzero(foreground | person) < 0.10 * len(valid)):
            minimum = config.min_depth_samples
    else:
        released = strong
    if np.count_nonzero(released) < max(minimum, 0.41 * count):
        return None
    rows = projected.rows[released]
    if history is None:
        history = track.clearance_history = ClearanceHistory(track.geometry_revision)
    needed = max(3, config.absence_checks)
    if not history.samples or stamp - history.samples[-1][0] >= int(config.absence_interval_s * 1e9):
        history.samples.append((stamp, rows))
        if len(history.samples) > needed:
            history.samples.popleft()
    if len(history.samples) < needed:
        return None

    votes = np.bincount(np.concatenate([sample_rows for _, sample_rows in history.samples]),
                        minlength=len(track.xyz))
    repeated = released & (votes[projected.rows] >= 2)
    verified_count = int(np.count_nonzero(repeated))
    if verified_count < max(minimum, 0.38 * count) or len(np.unique(projected.cells[repeated])) < 2:
        return None
    # Reject isolated strips and clipped projections with a narrow view of
    # the model. The world-space check additionally protects large objects.
    y, x = np.divmod(projected.pixels, frame.raw_depth.shape[1])
    samples = np.column_stack((x, y))
    low, high = np.quantile(samples[available], (0.05, 0.95), axis=0)
    cleared_low, cleared_high = np.quantile(samples[repeated], (0.05, 0.95), axis=0)
    if (np.any(cleared_high - cleared_low < 0.48 * (high - low))
            or not body_cleared(track.xyz, track.surface.measured, projected.rows[repeated], track.box)):
        return None
    return dict(evidence="repeated_surface_clearance", projected=len(valid), valid=count,
                farther=int(np.count_nonzero(released)), repeated=verified_count,
                absence_checks=len(history.samples))


def repaired_surface_clearance(pixels, depth, frame):
    """Verify free space around a projection whose old depth was mostly repaired."""
    y, x = np.divmod(pixels, frame.raw_depth.shape[1])
    height, width = frame.raw_depth.shape
    inside = np.flatnonzero((x > 0) & (x < width - 1) & (y > 0) & (y < height - 1))
    if len(inside) < _MIN_SAMPLES:
        return np.empty(0, dtype=np.intp)
    dx, dy = _NEIGHBORS.T
    nx, ny = x[inside, None] + dx, y[inside, None] + dy
    raw = frame.raw_depth[ny, nx]
    prior = depth[inside, None]
    scale = _ray_scale(x[inside], y[inside], frame.K)[:, None]
    clearance = (raw - prior) * scale
    farther = np.isfinite(raw) & (clearance > np.maximum(0.14, 0.09 + 0.016 * prior * scale))
    nearer = np.isfinite(raw) & (raw > 0.1) & (raw < prior - 0.10)
    if frame.person_mask is not None:
        nearer |= frame.person_mask[ny, nx]
    if np.count_nonzero(nearer.any(axis=1)) > 0.10 * len(pixels):
        return np.empty(0, dtype=np.intp)
    return inside[farther[:, 4] & (farther.sum(axis=1) >= 7) & ~nearer.any(axis=1)]


def observed_support_plane(pixels, frame):
    """Find a measured horizontal surface continuing around a projected footprint."""
    height, width = frame.raw_depth.shape
    y, x = np.divmod(pixels, width)
    left, right, top, bottom = x.min(), x.max(), y.min(), y.max()
    span = max(right - left, bottom - top)
    rim = int(np.clip(span * 0.3, 8, 16))
    if min(left, top, width - 1 - right, height - 1 - bottom) < rim:
        return None
    step = max(3, int(span // 36))
    u, v = np.meshgrid(np.arange(left - rim, right + rim + 1, step),
                       np.arange(top - rim, bottom + rim + 1, step))
    sides = ((u < left) & (v >= top) & (v <= bottom),
             (u > right) & (v >= top) & (v <= bottom),
             (v < top) & (u >= left) & (u <= right),
             (v > bottom) & (u >= left) & (u <= right))
    border = np.flatnonzero(np.logical_or.reduce(sides))
    if len(border) < 24:
        return None
    u, v = np.r_[u.flat[border], x], np.r_[v.flat[border], y]
    depth = frame.raw_depth[v, u]
    valid = np.isfinite(depth) & (depth > 0.1)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask[v, u]
    n = len(border)
    if np.count_nonzero(valid[:n]) < 0.70 * n:
        return None
    rays = camera_rays(u, v, frame.K)
    pose = frame.T_map_camera
    heights = (rays @ pose[2, :3]) * depth + pose[2, 3]
    level = float(np.median(heights[:n][valid[:n]]))
    on_plane = valid & (np.abs(heights - level) < 0.022)
    if (np.count_nonzero(on_plane[:n]) < 0.65 * n
            or sum(np.count_nonzero(on_plane[:n] & side.flat[border]) >= max(4, 0.55 * side.sum())
                   for side in sides) < 3):
        return None
    return level, on_plane[n:]


def exposed_support_clearance(pixels, depth, cells, measured, old_height, frame):
    """Test whether clear rays reach the empty support underneath a modeled body."""
    support = observed_support_plane(pixels, frame)
    if support is None:
        return None
    level, on_plane = support
    body = measured & (old_height > level + 0.035)
    count = np.count_nonzero(body)
    if count < max(_MIN_SAMPLES, 0.42 * np.count_nonzero(measured)):
        return None
    delta = frame.raw_depth.flat[pixels] - depth
    clear = body & on_plane & (delta > 0.05)
    confirmed = np.count_nonzero(clear)
    if (confirmed < 0.76 * count or np.count_nonzero(body & (delta < -0.045)) > 0.10 * count
            or len(np.unique(cells[clear])) < max(3, 0.65 * len(np.unique(cells[body])))):
        return None
    return dict(evidence="exposed_support", projected=len(pixels), body_samples=count, cleared_body=confirmed,
                support_height_m=round(level, 4))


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
    thickness, width, length = np.sort(box.size)
    if not (width >= 0.028 and length >= 0.065 and thickness <= min(0.075, 0.40 * width)):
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
    camera_points = camera_rays(x, y, frame.K) * depth[:, None]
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


def _sample(patch: _Patch, frame: Frame):
    pose = frame.T_map_camera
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
    delta = (minimum - xyz[inside, 2]) * _ray_scale(pixels[:, 0], pixels[:, 1], frame.K)
    colors = frame.rgb[ny, nx].astype(np.float32)
    dcolor = colors - patch.rgb[inside, None]
    change = np.sqrt(np.min(np.sum(dcolor * dcolor, axis=2), axis=1))
    person = (np.zeros(len(pixels), dtype=bool) if frame.person_mask is None
              else frame.person_mask[ny, nx].any(axis=1))
    return pixels, delta, change, valid_neighborhood, person


def thin_removal_evidence(reference: ThinReference | None, frame: Frame) -> dict | None:
    """Identify a changed surface behind a thin object in a comparable view."""
    if reference is None or not reference.stable or frame.rgb is None:
        return None
    patch = reference.patch
    pose = frame.T_map_camera
    same_heading = _similar_view(patch, pose[:3, 3], pose[:3, 2])
    # Turning in place moves the projection across the sensor without
    # appreciably changing the line of sight to a complete world-space patch.
    same_position = np.linalg.norm(patch.camera_origin - pose[:3, 3]) <= 0.025
    if not same_heading and (patch.partial or not same_position):
        return None
    sample = _sample(patch, frame)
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
    evidence = "thin_surface_replaced"
    count = len(eligible)
    if (not same_heading or np.count_nonzero(changed) < 0.69 * count
            or np.count_nonzero(behind) < max(8, 0.43 * count)):
        # Similar-colored support needs broader depth clearance from almost
        # the same viewpoint and visible change across the old footprint.
        if patch.partial or not same_position:
            return None
        clearance = eligible & (delta > 0.035)
        changed = eligible & (change >= 24.0)
        behind = clearance & changed
        if (np.count_nonzero(clearance) < 0.80 * count
                or np.count_nonzero(behind) < max(_MIN_SAMPLES, 0.45 * count)
                or np.any(np.ptp(pixels[behind], axis=0) < 0.55 * np.ptp(pixels[eligible], axis=0))):
            return None
        evidence = "thin_surface_low_contrast"
    if len(np.unique(pixels[behind] // 6, axis=0)) < 3:
        return None
    return {
        "evidence": evidence,
        "reference_pixels": len(pixels),
        "color_changed": int(np.count_nonzero(changed)),
        "replaced_pixels": int(np.count_nonzero(behind)),
        "depth_clearance_m": round(float(np.median(delta[behind])), 4),
    }
