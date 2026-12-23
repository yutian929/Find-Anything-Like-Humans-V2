"""Verify new object surfaces against independent, measured views."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .cleared_strip import _stationary
from .observed_geometry import _box_support
from .refresh import changed_view
from .shape import axes


def _static(track):
    return (track.global_id is not None and not track.negative_hits and not track.box_review_reason
            and not track.resume_pending and track.support is None and track.articulation is None
            and track.motion_origin is None and _stationary(track))


def _shared_skin(source, target, height, fraction, *, min_width=.032):
    """A join needs a distributed, non-planar patch, not contact at one edge."""
    points = source.measured_xyz
    distance, index = target.measured_tree.query(points, distance_upper_bound=.055)
    close = np.isfinite(distance)
    if close.sum() < max(60, fraction * len(points)) or (distance < .03).sum() < .38 * close.sum():
        return False
    paired = index[close]
    patch = points[close]
    offsets = target.measured_xyz[paired] - patch
    if (np.linalg.norm(np.median(offsets, axis=0)) > .014
            or np.ptp(patch[:, 2]) < .58 * height
            or np.linalg.eigvalsh(np.cov(patch[:, :2].T))[0] < min_width**2):
        return False
    # Auto-exposure changes brightness between close and distant views.
    def chroma(rgb):
        return rgb / np.maximum(60., rgb.sum(axis=1, keepdims=True))
    delta = chroma(source.colors[source.measured][close]) - chroma(target.colors[target.measured][paired])
    return np.median(np.max(np.abs(delta), axis=1)) <= .075


def _nested(near, far, separate):
    x, y = near.box, far.box
    if (near.first_seen_ns >= far.first_seen_ns or near.last_seen_ns <= far.last_seen_ns
            or near.semantic_feature.shape != far.semantic_feature.shape
            or not (near.semantic_feature @ far.semantic_feature >= .83)
            or abs(x.center[2] - y.center[2]) + .5 * abs(x.size[2] - y.size[2]) > .105
            or np.linalg.norm(x.center[:2] - y.center[:2]) > .35 * max(x.size[:2])
            or separate(near, far)):
        return False
    u = near.last_view.observer - x.center
    v = far.last_view.observer - x.center
    a, b = np.linalg.norm(u), np.linalg.norm(v)
    if a >= b or u @ v < .77 * a * b:
        return False
    # Two close passes may split off a thinner core. It must be explained
    # by both the accumulated outer body and the current observation.
    area_ratio = np.prod(y.size[:2]) / np.prod(x.size[:2])
    h = min(x.size[2], y.size[2])
    if (area_ratio <= .65 and near.semantic_feature @ far.semantic_feature >= .88
            and np.linalg.norm(x.center[:2] - y.center[:2]) < .25 * min(x.size[:2])):
        return (_shared_skin(near.surface, far.surface, h, .40)
                and _shared_skin(far.surface, near.surface, h, .60)
                and _shared_skin(near.last_view.surface, far.surface, h, .55)
                and _shared_skin(far.last_view.surface, near.surface, h, .25, min_width=.020))
    if b < max(3., 1.55 * a) or area_ratio < 1.55:
        return False
    # Both cumulative maps and the last independent observations must agree.
    return (_shared_skin(near.surface, far.surface, h, .36)
            and _shared_skin(far.surface, near.surface, h, .20)
            and _shared_skin(near.last_view.surface, far.surface, h, .23)
            and _shared_skin(far.last_view.surface, near.surface, h, .10))


def reobserved_volumes(tracks, stamp, separate):
    """Match a diffuse distant track bracketed by close views of the same volume."""
    eligible = [t for t in tracks if t.hits >= 6 and t.box.size[2] >= .45
                and min(t.box.size[:2]) >= .18 and not t.box.partial and _static(t)
                and t.semantic_feature is not None and t.surface.measured_count >= 250
                and t.surface.measured_fraction >= .75 and t.last_view is not None
                and t.last_view.observer is not None
                and t.last_view.cell_support.size
                and t.last_view.surface.measured_count >= 100
                and t.last_view.surface.measured_fraction >= .75]
    current = [t for t in eligible if t.state == "present" and t.last_seen_ns == stamp]
    if not current:
        return
    dormant = [t for t in eligible if t.state != "present" and stamp - t.last_seen_ns > 2_000_000_000]
    matches = [(a, b) for a in current for b in dormant if _nested(a, b, separate)]
    for a, b in matches:
        if sum(x is a or y is b for x, y in matches) != 1:
            continue
        # The distant contour is broadened by range noise. Keep only actual
        # samples confirmed by the closer observation against the stable track.
        source = b.surface
        rows = source.measured & _box_support(source.xyz, a.box, .025)
        d = a.last_view.surface.measured_tree.query(source.xyz[rows], distance_upper_bound=.045)[0]
        rows[rows] = np.isfinite(d)
        if rows.sum() >= 24:
            yield a, b, rows


def lower_continuation(track, previous, view, frame):
    """Find connected new depth below a previously clipped, stationary body."""
    anchor, current = track.anchor, view.surface
    if (not anchor.partial or not _static(track) or not changed_view(previous, view)
            or view.observation.box.partial or previous.observation.box.partial
            or min(current.measured_fraction, previous.surface.measured_fraction) < .70
            or track.surface.measured_count < 80 or max(anchor.size[:2]) < .30
            or anchor.size[2] < .15):
        return None

    # A complete view can move the fitted center down by much more than a
    # voxel. The old top and a broad interior patch must stay put.
    bottom = anchor.center[2] - .5 * anchor.size[2]
    depth = bottom - current.xyz[:, 2]
    reach = min(.80, 1.4 * max(anchor.size[:2]))
    rows = current.measured & (depth <= reach)
    rows &= _box_support(current.xyz, anchor, [.10, .10, reach])
    if (rows & (depth > .14)).sum() < 12:
        return None
    if frame.person_mask is not None:
        pose = frame.T_map_camera
        cam = (current.xyz[rows] - pose[:3, 3]) @ pose[:3, :3]
        u, v = np.rint(cam @ frame.K[:2].T / np.maximum(.08, cam[:, 2, None])).astype(np.intp).T
        h, w = frame.person_mask.shape
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (cam[:, 2] > .08)
        ok[ok] = ~frame.person_mask[v[ok], u[ok]].astype(bool)
        rows[rows] = ok
    d = previous.surface.measured_tree.query(current.xyz[rows], distance_upper_bound=.045)[0]
    rows[rows] = np.isfinite(d)
    indices = np.flatnonzero(rows)
    points = current.xyz[indices]
    contact = track.surface.measured_tree.query(points, distance_upper_bound=.045)[0] < .045
    if contact.sum() < max(40, .15 * len(points)):
        return None
    # An end-on observation may see little of the long axis even when
    # it spans the whole visible face. Measure width across the sightline.
    dx, dy = (view.observer - anchor.center)[:2]
    distance = np.hypot(dx, dy)
    if distance < .20:
        return None
    tangent = np.array([-dy, dx, 0.]) / distance
    span = np.abs(tangent @ axes(anchor.yaw)[:, :2]) @ anchor.size[:2]
    if span < .16:
        return None
    overlap = points[contact]
    if (np.ptp(overlap @ tangent) < .50 * span or np.ptp(overlap[:, 2]) < .6 * anchor.size[2]
            or overlap[:, 2].max() < bottom + anchor.size[2] - .075):
        return None

    # Reject detached layers even when seen twice. Require a continuous
    # measured path into the old surface, plus spread across the footprint.
    tree = cKDTree(points)
    graph = tree.sparse_distance_matrix(tree, .055, output_type="coo_matrix")
    _, component = connected_components(graph, directed=False)
    supported = np.bincount(component[contact], minlength=component.max() + 1) >= 8
    growth = np.zeros(len(rows), bool)
    growth[indices] = supported[component] & (depth[indices] > 0)
    lower = current.xyz[growth & (depth > .14)]
    if len(lower) < 12 or np.ptp(lower @ tangent) < .35 * span:
        return None
    # Reject both flat and noisy floors. A few low outliers can hide a
    # dense slab in a height histogram, so also check footprint coverage.
    z = lower[:, 2]
    if np.mean(z < z.min() + .035) > .45:
        return None
    band = lower[z <= np.quantile(z, .20) + .05]
    local = (band - anchor.center) @ axes(anchor.yaw)[:, :2]
    grid = np.floor(4 * (local / np.maximum(.01, anchor.size[:2]) + .5)).astype(int)
    inside = grid[((grid >= 0) & (grid < 4)).all(axis=1)]
    counts = np.bincount(4 * inside[:, 0] + inside[:, 1])
    if (counts >= 2).sum() >= 8:
        return None
    return growth
