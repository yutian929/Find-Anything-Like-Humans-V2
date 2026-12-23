"""Local updates to an already associated surface. Never infer clearance from occlusion."""

import numpy as np
from scipy.spatial import cKDTree

from .observed_geometry import _subset


def changed_view(previous, view):
    return (previous is not None and previous.forward is not None and view.forward is not None
            and (previous.forward @ view.forward < .9997
                 or np.linalg.norm(previous.observer - view.observer) > .025))


def corroborated_rows(base, rows, frame):
    """A free pixel must represent an area, not a single ray on an edge."""
    pose = frame.T_map_camera
    cam = (base.xyz[rows] - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    u, v = np.rint((cam @ frame.K[:2].T) / z[:, None]).astype(np.intp).T
    raw = frame.raw_depth
    gap = raw[v, u] - z
    changed = np.isfinite(gap) & (gap > .10 + .012 * z**2)
    hint = getattr(frame, "depth_hint", None)
    if hint is not None:
        estimate = hint[v, u]
        changed &= (estimate > z + .045 + .01 * z**2) & np.isfinite(estimate)
    else:
        changed &= gap > .14 + .018 * z**2
    # _free_space has already checked all 3x3 raw depths and image bounds.
    if frame.person_mask is not None:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                changed &= ~frame.person_mask[v+dy, u+dx].astype(bool)
    return rows[changed]


def refresh_region(track, view, frame, free):
    """Keep an overlapping core. Replace only the part now seen through."""
    previous, current = track.surface, view.surface
    if (not len(free) or current.measured_count < 24
            or track.support is not None or track.articulation is not None):
        return None
    # A few flying voxels can set the entire depth extent of a dense cloud.
    # Don't require a percentage of the cloud to disappear at once. Instead,
    # for small corrections demand agreement of both depth sources and a
    # strongly matched, complete observation of the surviving core.
    quorum = max(5, .015 * len(previous.xyz))
    # Sparse pruning protects large extents from distant outliers.
    # Compact items still changing shape need the normal clearance quorum.
    # Promoting a sparse prune to their anchor can expand an unrelated edge
    # and prevent the next pair of compact views from refining the fit.
    allow_sparse = (max(track.box.size) > .40 and not view.observation.box.partial
                    and current.measured_fraction >= .75 and frame.depth_hint is not None
                    and previous.measured_count >= 24)
    if len(free) < max(5, .018 * len(previous.xyz)) and not allow_sparse:
        return None
    removed = corroborated_rows(previous, free, frame)
    # union_extent needs two cleared samples to contract an edge. A lone
    # ray cannot shrink any edge, but promoting its refit to the anchor can
    # expand the envelope and turn a compact item into a support surface.
    # Leave singletons to the normal multi-frame free-space checks.
    if len(removed) < 2 or len(removed) > .65 * len(previous.xyz):
        return None
    if len(removed) < quorum:
        if not allow_sparse:
            return None
        # Bound the cost of the extra overlap check for large observations.
        step = (current.measured_count + 127) // 128
        core = previous.measured_tree.query(current.measured_xyz[::step], distance_upper_bound=.05)[0]
        if np.isfinite(core).mean() < .75:
            return None
    else:
        # A clipped patch may be far smaller than the whole instance.
        core = previous.tree.query(current.measured_xyz, distance_upper_bound=.06)[0]
        if np.isfinite(core).mean() < .46:
            return None
    keep = np.ones(len(previous.xyz), dtype=bool)
    keep[removed] = False
    track.free_cells.clear()
    return _subset(previous, keep), previous.xyz[removed]


def replace_patch(track, current, frame, cleared, admit):
    """Accept a changed patch on the same rays even when it was absent in the preceding view."""
    if (len(cleared) < max(12, .12*len(track.xyz)) or track.support is not None
            or track.articulation is not None or current.measured_fraction < .65):
        return
    rows = np.flatnonzero(current.measured & ~admit)
    if len(rows) < 8:
        return
    pose = frame.T_map_camera

    def projection(points):
        cam = (points-pose[:3, 3]) @ pose[:3, :3]
        return cam @ frame.K[:2].T / np.maximum(.08, cam[:, 2, None]), cam[:, 2]

    pixels, depth = projection(current.xyz[rows])
    old, z = projection(cleared)
    distance, nearest = cKDTree(old).query(pixels)
    gap = depth - z[nearest]
    u, v = np.rint(pixels).astype(np.intp).T
    h, w = frame.raw_depth.shape
    keep = ((u >= 0) & (u < w) & (v >= 0) & (v < h) & (distance < 3.)
            & (gap > .055) & (gap < min(.25, .35*track.box.diagonal)))
    y, x = v[keep], u[keep]
    aligned = np.abs(frame.raw_depth[y, x] - depth[keep]) < .035
    if frame.person_mask is not None:
        aligned &= ~frame.person_mask[y, x].astype(bool)
    if aligned.sum() >= 8:
        admit[rows[keep][aligned]] = True


def extra_samples(track, view, previous, admit, frame):
    """A second angle may reveal a surface missing from the preceding observation."""
    current = view.surface
    if (not changed_view(previous, view) or current.measured_count < 28 or
            track.support is not None or track.articulation is not None):
        return None
    inside = admit & current.measured
    if frame.person_mask is not None:
        pose = frame.T_map_camera
        cam = (current.xyz[inside] - pose[:3, 3]) @ pose[:3, :3]
        u, v = np.rint(cam @ frame.K[:2].T / np.maximum(.08, cam[:, 2, None])).astype(np.intp).T
        h, w = frame.person_mask.shape
        keep = (u >= 0) & (v >= 0) & (u < w) & (v < h) & (cam[:, 2] > .08)
        keep[keep] = ~frame.person_mask[v[keep], u[keep]].astype(bool)
        inside[inside] = keep
    if inside.sum() < max(24, .65 * current.measured_count):
        return None
    dist = track.surface.tree.query(current.xyz[inside], distance_upper_bound=.12)[0]
    if np.mean(dist < .06) < .40:
        return None
    inside[inside] = np.isfinite(dist)
    return inside
