"""Check motion and compact geometry using neighboring views."""

import numpy as np
from ..models import Box
from .shape import axes
from .refresh import changed_view
from .observed_geometry import (
    _box_support, _clear_view, _subset, _different_surface_color, _mutual_overlap, _project, _free_space,
)


def _person_overlap(view, frame):
    if frame.person_mask is None:
        return False
    pixels = view.observation.pixels
    return (
        np.any(pixels < 0) or np.any(pixels >= frame.person_mask.size) or frame.person_mask.flat[pixels].any()
    )


def shared_motion(matches, views, stamp):
    """Screen matched displacements shared by spatially separate scene features."""
    if len(matches) < 4 or stamp is None:
        return set()
    batch = [
        (i, t.last_view, views[i])
        for i, t in matches.items()
        if t.global_id is not None
        and t.last_seen_ns == stamp
        and not t.pending_move
        and t.articulation is None
        and _clear_view(t.last_view)
        and _clear_view(views[i])
    ]
    if len(batch) < 4 or not changed_view(batch[0][1], batch[0][2]):
        return set()
    xyz = np.array([a.observation.box.center for _, a, b in batch])
    now = np.array([b.observation.box.center for _, a, b in batch])
    offsets = now - xyz
    length = np.linalg.norm(offsets, axis=1)
    # Each motion needs two other votes including one from a distant feature.
    candidate = np.flatnonzero((length > 0.018) & (length < 0.16))
    if len(candidate) < 3:
        return set()
    difference = np.linalg.norm(offsets[candidate, None] - offsets[None], axis=2)
    proximity = np.linalg.norm(xyz[candidate, None] - xyz[None], axis=2)
    close = difference < np.maximum(0.043, 0.91 * length[candidate, None])
    agree = close & (offsets[candidate] @ offsets.T > 0.13 * length[candidate, None] ** 2)
    return {
        batch[i][0]
        for k, i in enumerate(candidate)
        if agree[k].sum() >= 3 and (agree[k] & (proximity[k] > 0.42)).any()
    }


def recover_compact(tracks, matches, deferred, views, frame):
    """Bridge a viewpoint gap only for a unique, near-coincident compact return."""
    claimed = {t.local_track_id for t in matches.values()}
    sources = [
        t
        for t in tracks
        if t.global_id is not None
        and t.left_view
        and t.local_track_id not in claimed
        and t.replacement is None
        and t.articulation is None
        and t.support is None
        and t.hits >= 5
        and max(t.box.size) <= 0.36
        and not t.box.partial
        and t.last_view.forward is not None
        and frame.stamp_ns - t.last_seen_ns > 750_000_000
    ]
    if not sources:
        return []
    choices = []
    for i, v in enumerate(views):
        b = v.observation.box
        if (
            i in matches
            or i in deferred
            or not _clear_view(v)
            or v.feature is None
            or max(b.size) > 0.32
            or v.surface.measured_count < 12
        ):
            continue
        if _person_overlap(v, frame):
            continue
        for t in sources:
            a = t.box
            displacement = np.linalg.norm(a.center - b.center)
            extended = displacement > min(0.125, 0.55 * b.diagonal)
            if (
                displacement > min(0.145, 0.75 * b.diagonal)
                or abs(a.center[2] - b.center[2]) > 0.046
                or not changed_view(t.last_view, v)
            ):
                continue
            if extended and (np.linalg.norm(t.last_view.observer - v.observer) < .15
                             or v.surface.measured_fraction < .75):
                continue
            x, y = np.sort(a.size), np.sort(b.size)
            ratio = min((np.minimum(x, y) + 0.03) / (np.maximum(x, y) + 0.03))
            if ratio < 0.40 or _different_surface_color(t.surface, v.surface):
                continue
            similarity = max(
                (float(f @ v.feature) for f in t.features if f.shape == v.feature.shape), default=0.0
            )
            if extended and (ratio < .65 or similarity < .88):
                continue
            if similarity < (0.90 if ratio < 0.50 else 0.82):
                continue
            radius = .050 if extended else .044
            alignment = _mutual_overlap(t.surface, v.surface, radius, b.center - a.center, measured=True)
            if alignment < (.75 if extended else .60):
                continue
            choices.append((i, t))
    return [(i, t) for i, t in choices if sum(j == i or other is t for j, other in choices) == 1]


def compact_update(track, previous, view, frame):
    """Refine old surfaces that project beyond a repeatedly measured compact silhouette."""
    # On very small parts a single displaced view can be a whole body width away.
    # Replace only a repeatedly tracked part with consistent appearance.
    if (
        max(track.box.size) < 0.10
        and max(view.observation.box.size) < 0.10
        and track.hits >= 5
        and track.support is None
        and track.articulation is None
        and not track.settling_geometry
        and not view.observation.box.partial
        and changed_view(track.last_view, view)
        and view.surface.measured_count >= 6
        and view.surface.measured_fraction >= 0.85
        and track.last_view.feature is not None
        and view.feature is not None
        and track.last_view.feature.shape == view.feature.shape
        and view.feature @ track.last_view.feature > 0.85
        and 0.02 < np.linalg.norm(track.box.center - view.observation.box.center) < 0.09
        and not _person_overlap(view, frame)
    ):
        return view.surface, np.zeros(len(view.surface.xyz), bool)
    if (
        track.support is not None
        or track.articulation is not None
        or track.settling_geometry
        or max(track.box.size) > 0.40
        or not _clear_view(view)
        or previous is None or not _clear_view(previous)
    ):
        return None
    a, b = previous.observation.box, view.observation.box
    stationary = not changed_view(previous, view)
    if stationary and not _stable_pair(track, previous, view, frame):
        return None
    if (
        max(b.size) > 0.34
        or max(a.size) > 0.34
        or min(previous.surface.measured_count, view.surface.measured_count) < 12
    ):
        return None
    if np.linalg.norm(a.center - b.center) > 0.078 or _different_surface_color(
        previous.surface, view.surface
    ):
        return None
    sa, sb = np.sort(a.size), np.sort(b.size)
    if ((np.minimum(sa, sb) + 0.025) / (np.maximum(sa, sb) + 0.025)).min() < 0.55:
        return None
    if np.linalg.norm(track.box.center - b.center) > 0.14 or max(track.box.size) > 1.65 * max(b.size) + 0.035:
        return None
    pose = frame.T_map_camera
    cam = (track.xyz - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    if np.any(z < 0.15):
        return None
    h, w = frame.raw_depth.shape
    x, y = np.rint(cam @ frame.K[:2].T / z[:, None]).astype(np.intp).T
    if min(x.min(), y.min(), w - 1 - x.max(), h - 1 - y.max()) < 1:
        return None
    if frame.person_mask is not None and frame.person_mask[y, x].any():
        return None
    pixels = frame.raw_depth[y, x]
    valid = np.isfinite(pixels) & (pixels > 0.10)
    hidden = valid & (pixels < z - 0.055 - 0.012 * z)
    if valid.mean() < 0.72 or hidden.mean() > (.25 if stationary else .18):
        return None
    x0, y0, x1, y1 = view.observation.mask_bbox
    margin = 0.5
    outside = (x < x0 - margin) | (x >= x1 + margin) | (y < y0 - margin) | (y >= y1 + margin)
    free = valid & (pixels > z + 0.035 + 0.008 * z)
    bad = valid & ~hidden & (outside | free)
    # Trim the depth tails only when two measured envelopes agree and
    # the old sample is isolated from the new surface.
    if (
        np.linalg.norm(a.center - b.center) < 0.046
        and min(view.surface.measured_fraction, previous.surface.measured_fraction) > 0.80
    ):
        slab = ~_box_support(track.xyz, b, 0.018) & ~_box_support(track.xyz, a, 0.023)
        bad |= (
            valid
            & (pixels >= z - 0.105)
            & slab
            & (view.surface.tree.query(track.xyz, distance_upper_bound=0.04)[0] > 0.04)
        )
    if stationary and bad.mean() < .12:
        return None
    # A stationary camera can repeatedly see past a displaced, oversized prior.
    # Require actual depth clearance as well as two agreeing complete surfaces
    # before rebuilding. A narrow mask alone cannot replace the old cloud.
    if (stationary and free.mean() > .23 and bad.mean() > .30 and valid.mean() > .85
            and _mutual_overlap(track.surface, view.surface, .045,
                                b.center - track.box.center, measured=True) >= .52):
        base = previous.surface
        if base.measured_count < len(base.xyz):
            base = _subset(base, base.measured)
        return base, view.surface.measured
    if bad.sum() < max(2, 0.04 * len(z)) or bad.mean() > 0.80:
        return None
    keep = ~bad
    return _subset(track.surface, keep), view.surface.measured


def already_supported(track, view, frame):
    """Check a tentative short motion against the accumulated surface after a camera turn."""
    if (not changed_view(track.motion_origin, view)
            or np.linalg.norm(track.box.center - view.observation.box.center) > .070
            or track.last_motion_ns is not None or track.hits < 6
            or _mutual_overlap(track.surface, view.surface, .05, measured=True) < .68):
        return False
    proj = _project(track.surface, frame)
    if len(proj.cells) < 12 or np.mean(view.cell_support[proj.cells]) < .75:
        return False
    return len(_free_space(track.surface, view.surface, frame)) < max(4, .12 * track.surface.measured_count)


_HEADINGS = np.linspace(0, np.pi / 2, 15, endpoint=False)


def refit_compact(track, view, frame):
    """Fit a robust footprint after fusion, leaving the full integration anchor intact."""
    box = track.box
    if (track.support is not None or track.articulation is not None or track.settling_geometry
            or box.partial or max(box.size) > .40 or max(view.observation.box.size) > .35
            or len(track.xyz) < 24 or not _clear_view(view) or _person_overlap(view, frame)):
        return
    if not changed_view(track.last_view, view) and not _stable_pair(track, track.last_view, view, frame):
        return
    # Elongated depth noise can turn a close-fitting surface into a wide box
    # when viewed obliquely. Prefer compact footprints with less empty width
    # across the line of sight. Preserve orientation for near ties.
    ray = box.center - view.observer
    bearing = np.arctan2(ray[1], ray[0])
    angles = np.concatenate(([box.yaw, bearing], _HEADINGS))
    c, s = np.cos(angles), np.sin(angles)
    x, y, z = track.xyz.T
    xy = np.column_stack((x[:, None] * c + y[:, None] * s,
                          y[:, None] * c - x[:, None] * s, z))
    k = int(.035 * len(x))
    ends = (k, len(x) - k - 1)
    low, high = np.partition(xy, ends, axis=0)[list(ends)]
    span = np.maximum(high - low, .01)
    a, b = np.split(span[:-1], 2)
    width = a * np.abs(np.sin(bearing - angles)) + b * np.abs(np.cos(bearing - angles))
    cost = (a + .02) * (b + .02) * (width + .01) ** .7
    best = cost.argmin()
    if cost[best] >= .90 * cost[0]:
        best = 0
    yaw = float(angles[best])
    cols = [best, best + len(angles), -1]
    center = (.5 * (low[cols] + high[cols])) @ axes(yaw).T
    # Equivalent rectangles have four headings. Avoid a 90-degree jump when
    # the depth and transverse axes swap on a near-square object.
    turns = round((box.yaw - yaw) / (np.pi / 2))
    if turns % 2:
        cols[0], cols[1] = cols[1], cols[0]
    track.box = Box(center, span[cols], yaw + turns * (np.pi / 2), False)


def _stable_pair(track, previous, view, frame):
    """Confirm a repeated measurement without depending on a class name."""
    if (previous is None or previous.observation is view.observation
            or previous.forward is None or view.forward is None):
        return False
    a, b = previous.observation, view.observation
    if (track.hits < 5 or track.pending_move or track.motion_origin or a.box.partial or b.box.partial
            or min(previous.surface.measured_count, view.surface.measured_count) < 15
            or min(previous.surface.measured_fraction, view.surface.measured_fraction) < .80
            or np.linalg.norm(b.box.center - a.box.center) > .028
            or _person_overlap(view, frame)):
        return False
    if (previous.feature is None or view.feature is None or previous.feature.shape != view.feature.shape
            or previous.feature @ view.feature < .88):
        return False
    return _mutual_overlap(previous.surface, view.surface, .036, measured=True) >= .80
