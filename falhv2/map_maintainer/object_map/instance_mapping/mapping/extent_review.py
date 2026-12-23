"""Check whether a small unsupported end is stretching an otherwise compact surface."""

import numpy as np

from .cleared_strip import _stationary
from .observed_geometry import _fit_box, _free_space, _project, _subset
from .refresh import corroborated_rows
from .shape import axes


def _end_cluster(track, voxel):
    """Separate a detached end or a narrow spike above a flat patch."""
    box, xyz = track.box, track.xyz
    major = int(np.argmax(box.size[:2]))
    length = box.size[major]
    direction = axes(box.yaw)[:, major]
    along = xyz @ direction
    if length >= 8 * voxel:
        ordered = np.sort(along)
        gaps = np.diff(ordered)
        cut = int(gaps.argmax())
        if gaps[cut] >= max(6 * voxel, .25 * length):
            tail = along <= ordered[cut]
            if tail.sum() > len(xyz) // 2:
                tail = ~tail
            if tail.mean() <= .15 and np.ptp(along[~tail]) < .65 * length:
                return tail, False

    if box.size[2] < 4 * voxel or len(xyz) < 24:
        return None
    z = xyz[:, 2]
    tail = z > np.median(z) + 1.6 * voxel
    if (not 5 <= tail.sum() <= .25 * len(xyz) or np.ptp(z[~tail]) > 2 * voxel
            or np.ptp(along[~tail]) > .75 * length):
        return None
    # A second panel can be perpendicular to the base. Only a streak at
    # one end may be removed, never a panel spanning the width of the base.
    across = xyz @ axes(box.yaw)[:, 1 - major]
    if (np.ptp(across[tail]) > .5 * np.ptp(across[~tail])
            or np.ptp(along[tail]) > .35 * length):
        return None
    return tail, True


def _agreements(surface, frame):
    projected = _project(surface, frame)
    measured = frame.raw_depth.ravel()[projected.pixels]
    matches = np.abs(measured - projected.depth) < .055
    if frame.person_mask is not None:
        matches &= ~frame.person_mask.ravel()[projected.pixels].astype(bool)
    return np.count_nonzero(matches & projected.measured)


def _isolated_sample(track, core, tip, frame, voxel):
    # A lone point may be a real depth return on a distant neighbour.
    # Require a new view independently covering the compact patch alone.
    if (track.last_seen_ns != frame.stamp_ns or track.last_view is None
            or track.last_view.surface.measured_count < 6 or core.measured_count < 5):
        return False
    latest = track.last_view.surface.measured_tree
    span = np.linalg.norm(core.upper - core.lower)
    distance = latest.query(tip.xyz[0])[0]
    return (distance > max(8 * voxel, 3 * span)
            and np.mean(latest.query(core.measured_xyz)[0] < 3 * voxel) >= .80
            and _agreements(core, frame) >= .75 * core.measured_count)


def compact_refit(track, frame, voxel):
    """Refit only on independent depth support, including views without a new mask."""
    box = track.box
    if (track.global_id is None or track.hits < 3 or box.partial or track.support is not None
            or track.combined_span is not None or track.box_review_reason is not None
            or track.negative_hits or not _stationary(track)
            or box.size[2] > .50 or not 5 * voxel <= max(box.size[:2]) <= 1.
            or track.surface.measured_count < 6 or track.surface.measured_fraction < .75):
        return False

    split = _end_cluster(track, voxel)
    if split is None:
        return False
    tail, spike = split
    core, tip = _subset(track.surface, ~tail), _subset(track.surface, tail)
    count = len(tip.xyz)
    if count == 1:
        if not _isolated_sample(track, core, tip, frame, voxel):
            return False
    else:
        free = _free_space(tip, core, frame)
        if len(free) < 5:
            return False
        clear = corroborated_rows(tip, free, frame)
        if (len(clear) < max(5, (.65 if spike else .45) * count)
                or _agreements(tip, frame) or _agreements(core, frame) < .45 * core.measured_count):
            return False
    fitted = _fit_box(core, box.yaw, box.partial)
    if not spike and count > 1 and fitted.size[2] < .65 * box.size[2]:
        return False
    _replace_surface(track, core, fitted, frame.stamp_ns)
    return True


def _replace_surface(track, core, fitted, stamp):
    track.surface = core
    track.box = track.anchor = fitted
    track.articulation = track.face_checked_anchor = track.recent_support = None
    track.free_cells.clear()
    track.geometry_revision += 1
    track.box_fitted_revision = track.geometry_revision
    track.last_box_refit_ns = stamp


def _edge_limit(points, distance, middle, peers, length, voxel):
    """Find a boundary where an independent neighbour takes over the surface."""
    outside = distance > .20 * length
    minimum = max(24, .06 * len(points))
    if outside.sum() < minimum or not peers:
        return None
    edge = points[outside]
    shared = np.zeros(len(edge), bool)
    strongest = []
    half_voxel = min(.5 * voxel, .015)
    for peer in peers:
        tree = peer.surface.measured_tree
        gap = tree.query(edge, distance_upper_bound=.055 + 3 * half_voxel)[0]
        near = gap < .055
        if near.sum() < .10 * minimum:
            continue
        # A broad support plane, enclosing body or duplicate explaining
        # the central patch cannot establish a boundary at the end.
        if np.isfinite(tree.query(middle, distance_upper_bound=.055)[0]).mean() > .20:
            continue
        shared |= near
        # A voxel retains only one sample. A second full, measured view of
        # this same neighbour may fill the narrow boundary gaps left by
        # sampling, but cannot establish a new owner or cut on its own.
        last = peer.last_view
        if (peer.hits >= 3 and last is not None and last.surface is not peer.surface
                and not last.observation.box.partial and last.surface.measured_count >= 40
                and last.surface.measured_fraction >= .85 and near.sum() >= .50 * minimum):
            recent = last.surface.measured_tree
            overlap = tree.query(last.surface.measured_xyz, distance_upper_bound=.035)[0]
            if (np.isfinite(overlap).mean() >= .85
                    and np.isfinite(recent.query(middle, distance_upper_bound=.055)[0]).mean() <= .20):
                recent_gap = recent.query(edge, distance_upper_bound=.055 + half_voxel)[0]
                shared |= np.isfinite(recent_gap) & np.isfinite(gap)
        strongest.append((near, gap < .030))
    if shared.sum() < .85 * minimum:
        return None
    offsets = distance[outside]
    for cut in np.arange(.20 * length, .35 * length, voxel):
        end = offsets >= cut
        if end.sum() < minimum:
            break
        # Require support up to the cut, not just at the very tip. One
        # neighbour must explain a majority, including close measurements.
        inner = end & (offsets < cut + 2 * voxel)
        if (inner.sum() >= 6 and shared[inner].mean() >= .70 and shared[end].mean() >= .85
                and any(near[end].mean() >= .50 and close[end].mean() >= .25
                        and close[inner].mean() >= .25
                        for near, close in strongest)):
            return cut + voxel
    return None


def _shared_ends(track, peers, voxel):
    box = track.box
    major = int(np.argmax(box.size[:2]))
    length = box.size[major]
    direction = axes(box.yaw)[:, major]
    points = track.surface.measured_xyz
    distance = (points - box.center) @ direction
    middle = points[np.abs(distance) <= .20 * length]
    if len(middle) < .25 * len(points):
        return None
    # Each side requires a different owner independently seen outside the
    # lifetime of this mask. Neither side alone justifies trimming a solid.
    offsets = [(p, (p.box.center - box.center) @ direction) for p in peers]
    cuts = []
    for sign in (-1, 1):
        side = [p for p, offset in offsets if sign * offset >= .25 * length]
        cut = _edge_limit(points, sign * distance, middle, side, length, voxel)
        if cut is None:
            return None
        cuts.append(cut)
    # A solid continuing at full height through both end regions may be
    # a genuine long object observed in sections. Require relief at one tip.
    ends = (points[distance < -cuts[0]], points[distance > cuts[1]])
    if all(len(end) < 12 or np.ptp(np.quantile(end[:, 2], (.05, .95))) > .55 * box.size[2]
           for end in ends):
        return None
    along = (track.xyz - box.center) @ direction
    keep = (along >= -cuts[0]) & (along <= cuts[1])
    if keep.mean() < .60:
        return None
    core = _subset(track.surface, keep)
    fitted = _fit_box(core, box.yaw, False)
    if fitted.size[1 - major] < .85 * box.size[1 - major] or fitted.size[2] < .85 * box.size[2]:
        return None
    return core, fitted


def review_shared_ends(tracks, stamp, voxel, withheld, result):
    """Review settled, volumetric objects on a later sighting of their neighbours."""
    peers = [t for t in tracks if t.global_id is not None and t.global_id not in withheld
             and t.hits >= 2 and not t.box.partial and not t.negative_hits
             and not t.box_review_reason and t.surface.measured_count >= 40
             and t.surface.measured_fraction >= .75 and _stationary(t)]
    active = [t for t in peers if t.last_seen_ns == stamp]
    if not active:
        return
    for track in peers:
        x, y, z = track.box.size
        length, width = max(x, y), min(x, y)
        if (track.hits < 6 or track.surface.measured_count < 160
                or stamp - track.last_seen_ns < 1_000_000_000
                or track.support is not None or track.combined_span is not None
                or not .45 <= length <= 1.1 or not .33 * length <= width <= .70 * length
                or not .22 * length <= z <= .60 * length):
            continue
        low, high = track.surface.lower - .055, track.surface.upper + .055
        def touches(peer):
            return (not np.any(peer.surface.lower > high) and not np.any(peer.surface.upper < low))
        if not any(touches(p) for p in active):
            continue
        neighbours = [p for p in peers if (p.first_seen_ns < track.first_seen_ns
                      or p.last_seen_ns > track.last_seen_ns) and touches(p)]
        if len(neighbours) < 2:
            continue
        fit = _shared_ends(track, neighbours, voxel)
        if fit is not None:
            _replace_surface(track, *fit, stamp)
            result.changed_tracks.add(track.local_track_id)
            result.events.append(dict(type="shared_end_refit", track=track.key))
