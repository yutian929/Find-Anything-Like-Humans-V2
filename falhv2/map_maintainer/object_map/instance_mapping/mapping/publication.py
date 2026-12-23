"""Reversible exclusions from the published map, leaving tracker identities intact."""

from itertools import product
from weakref import ref

import numpy as np

from .observed_geometry import _box_support, matches_measured_patch
from .shape import axes, split_depth_layers


DEPTH_REASON = "inconsistent_range"
PANEL_REASON = "overlapping_panel"
FRAGMENT_REASON = "reobserved_fragment"


def _streak(points, observer):
    # A long object is not in itself suspect. Check shape along the viewing ray.
    if len(points) < 40:
        return False
    xyz = points - observer
    ray = xyz.mean(axis=0)
    distance = np.linalg.norm(ray)
    if distance < 3.:
        return False
    ray /= distance
    right = np.array([-ray[1], ray[0], 0.])
    norm = np.linalg.norm(right)
    if norm < .5:
        return False
    right /= norm
    depth = xyz @ ray
    span = np.ptp(depth)
    width = max(np.ptp(xyz @ right), np.ptp(xyz @ np.cross(right, ray)))
    if span < max(.85, 1.5 * width):
        return False
    if np.max(np.diff(np.sort(depth))) > .45:
        return True
    return span > 2.7 * width and np.ptp(np.quantile(depth, [.05, .95])) > 1.8 * width


def _panel(track):
    if track.semantic_feature is None or track.hits < 3:
        return False
    length, thickness = sorted(track.box.size[:2], reverse=True)
    return (length >= .45 and thickness < min(.25, .35 * length)
            and track.box.size[2] >= .28 and len(track.xyz) >= 100)


def _same_panel(a, b):
    # Flat objects on the same wall must also cover the same patch. Require
    # aligned planes, a similar extent and agreement of the measured surfaces.
    x, y = a.box, b.box
    direction = axes(x.yaw)[:, np.argmax(x.size[:2])]
    if abs(direction @ axes(y.yaw)[:, np.argmax(y.size[:2])]) < .98:
        return False
    delta = x.center - y.center
    along = abs(delta @ direction)
    normal = abs(delta @ np.array([-direction[1], direction[0], 0.]))
    shorter, longer = sorted([max(x.size[:2]), max(y.size[:2])])
    if (shorter < .75 * longer or along > .25 * shorter or normal > .12
            or abs(delta[2]) > .35 * max(x.size[2], y.size[2])):
        return False
    if a.semantic_feature.shape != b.semantic_feature.shape or a.semantic_feature @ b.semantic_feature < .95:
        return False
    if np.max(np.abs(a.surface.median_color - b.surface.median_color)) > 35:
        return False
    for one, other in ((a, b), (b, a)):
        sample = one.xyz[::max(1, len(one.xyz) // 160)]
        distances = other.surface.tree.query(sample, distance_upper_bound=.09)[0]
        if np.isfinite(distances).mean() < .35:
            return False
    return True


def _unsettled(track, stamp, cutoff):
    # Resume eligibility only after sustained stationary observations.
    # Leaving the field of view is not evidence that motion stopped.
    last = getattr(track, "last_motion_ns", None)
    if (track.state == "moving" or getattr(track, "pending_move", None) is not None
            or getattr(track, "replacement", None) is not None
            or (last is not None and track.last_seen_ns - last < stamp - cutoff)):
        return True
    motion = getattr(track, "articulation", None)
    if motion is None:
        return False
    fresh = motion.pending is not None and motion.pending_ns >= cutoff
    return motion.side != 0 or motion.angle != 0 or fresh


def _verified_face(track):
    # A flat surface receives a provisional hinge model automatically.
    # Only a verified, stationary face may anchor a matching fragment.
    motion = getattr(track, "articulation", None)
    return motion is not None and motion.verified


def _supported_inside(parent, child):
    """Reject a neighbour that a coarse mask accidentally fused into its side."""
    if min(child.box.size) < .06 or child.box.diagonal >= .65 * parent.box.diagonal:
        return True
    # Remove only the matching patch from a *sample*. The remainder should
    # still reach the child's centre horizontally. Ignore height because a
    # genuine top fragment can extend well above the rest of the object.
    points = parent.surface.measured_xyz
    if len(points) > 256:
        points = points[np.arange(256) * len(points) // 256]
    distance = child.surface.measured_tree.query(points, distance_upper_bound=.05)[0]
    rest = points[~np.isfinite(distance), :2]
    if len(rest) < 24:
        return True
    center = child.surface.measured_xyz[:, :2].mean(axis=0)
    delta = center - rest.mean(axis=0)
    length = np.linalg.norm(delta)
    return length <= .04 or np.quantile((rest - center) @ (delta / length), .98) >= -.04


def _clipped_patch(old, current):
    """A clipped, shadowed patch may be brighter in the later full view."""
    a, b = old.surface, current.surface
    if (not old.box.partial or current.box.partial or old.hits > 12
            or current.hits < max(12, 2 * old.hits) or old.last_seen_ns >= current.first_seen_ns
            or old.last_motion_ns is not None or current.last_motion_ns is not None
            or old.label != current.label or not old.label
            or not 100 <= a.measured_count <= .35 * b.measured_count
            or min(a.measured_fraction, b.measured_fraction) < .8
            or min(old.box.size) < .08 or old.box.diagonal > .75 * current.box.diagonal
            or old.semantic_feature is None or current.semantic_feature is None
            or old.semantic_feature.shape != current.semantic_feature.shape
            or old.semantic_feature @ current.semantic_feature < .83
            or np.any(a.lower > b.upper + .025) or np.any(b.lower > a.upper + .025)):
        return False
    match = _agreement(a, b)
    if match is None:
        return False
    near, broad, offset, color = match
    if near < .90 or broad < .98 or offset > .010 or color > 48:
        return False
    pts = a.measured_xyz
    return (_box_support(pts, current.box, .025).mean() >= .95
            and np.mean(b.measured_tree.query(pts, distance_upper_bound=.03)[0] < .03) >= .80
            and _supported_inside(current, old))


def _covered_fragment(old, current):
    """Recheck short-lived pieces when a later, complete view has filled the map."""
    a, b = old.surface, current.surface
    # A clipped sliver may persist for many frames at a stationary camera.
    # Demand higher coverage and a substantial later view in that case.
    persistent = old.hits > 12
    required_hits = max(20, .75 * old.hits) if persistent else max(15, 3 * old.hits)
    if (current.last_seen_ns <= old.last_seen_ns or current.hits < required_hits
            or current.box.partial
            or a.measured_count > .40 * b.measured_count
            or np.any(a.lower > b.upper + .05) or np.any(b.lower > a.upper + .05)):
        return False
    return (matches_measured_patch(b, a, radius=.05, min_overlap=.90 if persistent else .85)
            and _supported_inside(current, old))


def _agreement(source, target):
    # Surfaces are replaced on fusion. A weak reference avoids retaining
    # large obsolete clouds, and reloading simply recomputes the evidence.
    cache = getattr(source, "_surface_matches", None)
    if cache is None:
        cache = source._surface_matches = {}
    entry = cache.get(id(target))
    if entry is not None and entry[0]() is target:
        return entry[1]
    result = _compare(source, target)
    if len(cache) >= 8:
        cache.clear()
    cache[id(target)] = ref(target), result
    return result


def _compare(source, target):
    """Fraction of a measured surface covered at two radii, plus local consistency."""
    rows = np.flatnonzero(source.measured)
    if len(rows) > 256:
        rows = rows[np.arange(256) * len(rows) // 256]
    xyz = source.xyz[rows]
    distance, index = target.measured_tree.query(xyz, distance_upper_bound=.10)
    close = distance < .05
    if close.sum() < .16 * len(rows):
        return None
    nearest = index[close]
    offset = target.measured_xyz[nearest] - xyz[close]
    colors = target.colors[target.measured][nearest].astype(np.int16)
    error = np.max(np.abs(colors - source.colors[rows[close]]), axis=1)
    return close.mean(), np.isfinite(distance).mean(), np.linalg.norm(np.median(offset, axis=0)), np.median(error)


def _top_patch(child, parent):
    """A clipped upper view can be denser than the full object seen from the side."""
    x, y = child.box, parent.box
    top = y.center[2] + .5 * y.size[2]
    if (y.size[2] < .4 or not .30 * y.size[2] <= x.size[2] <= .85 * y.size[2]
            or abs(x.center[2] + .5 * x.size[2] - top) > .05
            or min(child.surface.measured_count, parent.surface.measured_count) < 100):
        return False
    # Compare the top band in both views. Limit the influence of the seat,
    # legs or support that the first view cannot possibly explain.
    a, b = child.surface, parent.surface
    rows = np.flatnonzero(b.measured & (b.xyz[:, 2] >= top - .5 * x.size[2]))
    if len(rows) < 50:
        return False
    if len(rows) > 256:
        rows = rows[np.arange(256) * len(rows) // 256]
    distance, index = a.measured_tree.query(b.xyz[rows], distance_upper_bound=.05)
    close = np.isfinite(distance)
    if close.mean() < .70 or (distance < .03).mean() < .50:
        return False
    nearest = index[close]
    points = b.xyz[rows[close]]
    offset = a.measured_xyz[nearest] - points
    if (np.linalg.norm(np.median(offset, axis=0)) > .016
            or np.ptp(points[:, 2]) < .25 * x.size[2]
            or np.linalg.norm(np.ptp(points[:, :2], axis=0)) < .4 * max(x.size[:2])):
        return False
    # Backlighting can change brightness between the front and side views.
    def chroma(colors):
        return colors / np.maximum(60., colors.sum(axis=1, keepdims=True))

    delta = chroma(a.colors[a.measured][nearest]) - chroma(b.colors[rows[close]])
    return np.median(np.abs(delta).max(axis=1)) < .065


def _compact_glimpse(track):
    size = track.box.size
    return (track.hits <= 5 and track.surface.measured_count >= 100
            and min(size) >= max(.10, .4 * max(size)))


def _inset_face(child, parent):
    """An edge-on glimpse can stretch into an apparent second, full-height face.

    Its depth may be noisier than an ordinary clipped patch. Require the
    points to be *inside* a much better supported body in a subsequent view.
    An adjacent panel, even with the same appearance, is not such evidence.
    """
    x, y = child.box, parent.box
    major = int(x.size[1] > x.size[0])
    if (child.hits > 6 or parent.hits < 24 or parent.last_seen_ns <= child.last_seen_ns
            or parent.articulation is not None or min(y.size[:2]) < .30
            or x.size[major] < .35 or x.size[1-major] > .15 * x.size[major]
            or y.size[2] < .8 or abs(x.size[2] - y.size[2]) > .12 * y.size[2]
            or abs(x.center[2] - y.center[2]) > .08 * y.size[2]
            or not 100 <= child.surface.measured_count <= .25 * parent.surface.measured_count):
        return False
    ray = x.center[:2] - child.last_view.observer[:2]
    if abs(ray @ axes(x.yaw)[:2, major]) < .97 * max(.1, np.linalg.norm(ray)):
        return False
    match = _agreement(child.surface, parent.surface)
    if match is None:
        return False
    near, broad, offset, color = match
    if near < .60 or broad < .85 or offset > .025 or color > 40:
        return False
    points = child.surface.measured_xyz
    local = (points[:, :2] - y.center[:2]) @ axes(y.yaw)[:2, :2]
    return np.mean(np.all(np.abs(local) < .5 * y.size[:2] - .04, axis=1)) >= .75


def _interleaved(fragment, body):
    # A 5 cm neighbourhood can span adjacent fittings. Require interleaved
    # measurements on both local frames and the line between their means.
    # Trim the extreme sample so one stray point cannot bridge a gap.
    x, y = fragment.box, body.box
    a, b = fragment.surface, body.surface
    directions = np.column_stack((axes(x.yaw), axes(y.yaw)[:, :2]))
    delta = a.measured_xyz.mean(0) - b.measured_xyz.mean(0)
    length = np.linalg.norm(delta)
    if length > .01:
        directions = np.column_stack((directions, delta / length))
    u, v = (np.sort(surface.measured_xyz @ directions, axis=0) for surface in (a, b))
    overlap = np.minimum(u[-2], v[-2]) - np.maximum(u[1], v[1])
    return np.all(overlap >= np.maximum(.008, .15 * np.minimum(u[-2] - u[1], v[-2] - v[1])))


def _duplicate(child, parent):
    """Confirm either a nested observation or two views of the same solid body."""
    a, b = child.surface, parent.surface
    if (child.semantic_feature.shape != parent.semantic_feature.shape
            or np.any(a.lower > b.upper + .03) or np.any(b.lower > a.upper + .03)):
        return False
    similarity = child.semantic_feature @ parent.semantic_feature
    same = child.label == parent.label
    if similarity < (.82 if same else .94):
        return False
    simultaneous = child.last_seen_ns == parent.last_seen_ns
    if max(child.box.diagonal, parent.box.diagonal) <= .20:
        # Two tiny co-visible detections may fit inside the same depth tolerance.
        if simultaneous or child.first_seen_ns == parent.first_seen_ns or not _interleaved(child, parent):
            return False
    if simultaneous and same and similarity < .94:
        # The broad mask can include a separately detected neighbour.
        return False
    if same and similarity >= .92 and _inset_face(child, parent):
        return True
    if (same and child.box.partial and not simultaneous and similarity >= .88
            and _top_patch(child, parent)):
        return True
    small = child.box.diagonal < .65 * parent.box.diagonal
    if small:
        if parent.articulation is not None and parent.articulation.verified and not same:
            return False
        if a.measured_count > .5 * b.measured_count or parent.hits < child.hits:
            return False
        # A matching name alone cannot distinguish a mounted part from its support.
        # Across labels demand a shared detection name or strong visual agreement.
        if not same and min(child.box.size) < max(.10, .4 * max(child.box.size)):
            return False
        if not same and not (child.labels.keys() & parent.labels.keys()):
            if not _compact_glimpse(child) or similarity < .95 or simultaneous:
                return False
    elif not same or similarity < .85 or child.box.diagonal > 1.25 * parent.box.diagonal:
        return False
    match = _agreement(a, b)
    if match is None:
        return False
    near, broad, offset, color = match
    if small:
        return (offset < .015 and broad >= .92 and
                ((near >= .70 and color <= 40) or (same and near >= .97 and color <= 48))
                and _supported_inside(parent, child))
    if color > 40 or offset > .025 or min(child.box.size) < .025:
        return False
    reverse = _agreement(b, a)
    if reverse is None:
        return False
    back, wide, shift, error = reverse
    if error > 40 or shift > .025:
        return False
    if max(near, back) >= .80 and min(near, back) >= .5 and min(broad, wide) >= .72:
        # Small fittings can disagree by a voxel. Thin adjacent panels cannot.
        return (max(offset, shift) < .016 or
                (similarity >= .98 and parent.box.diagonal < .22 and min(parent.box.size) > .06))
    # Opposing views of tall furniture share less surface. Require coincident
    # heights, aligned footprints and close measurements in both directions.
    x, y = child.box, parent.box
    return (min(x.size[2], y.size[2]) > 1.2 and abs(x.size[2] - y.size[2]) < .15
            and min(*x.size[:2], *y.size[:2]) > .25
            and abs(x.center[2] - y.center[2]) < .12
            and np.linalg.norm(x.center[:2] - y.center[:2]) < .35 * min(max(x.size[:2]), max(y.size[:2]))
            and abs(axes(x.yaw)[:, np.argmax(x.size[:2])] @ axes(y.yaw)[:, np.argmax(y.size[:2])]) > .96
            and min(broad, wide) >= .45 and max(broad, wide) >= .65
            and min(near, back) >= .18 and max(offset, shift) < .016)


def _cells(surface):
    # Every positive test below requires points within 9 cm. Pad both
    # surfaces by 5 cm so a cell boundary cannot separate a valid match.
    cells = getattr(surface, "_publication_cells", None)
    if cells is None:
        lo = np.floor(surface.lower - .05).astype(int)
        hi = np.floor(surface.upper + .05).astype(int)
        counts = hi - lo + 1
        # An anomalous depth streak must not allocate a room-sized grid.
        cells = () if max(counts) > 64 or counts.prod() > 128 else tuple(
            product(*(range(a, b + 1) for a, b in zip(lo, hi))))
        surface._publication_cells = cells
    return cells


class _Neighbours:
    """Sparse metre grid of surface bounds, rebuilt from current tracks."""
    def __init__(self):
        self.buckets = {}
        self.large = set()
        self.all_ids = set()

    def add(self, track):
        key = track.global_id
        self.all_ids.add(key)
        cells = _cells(track.surface)
        if not cells:
            self.large.add(key)
        for cell in cells:
            self.buckets.setdefault(cell, set()).add(key)

    def nearby(self, track):
        cells = _cells(track.surface)
        if not cells:
            return self.all_ids
        result = self.large.copy()
        for cell in cells:
            result.update(self.buckets.get(cell, ()))
        return result


def _local_group(group):
    if len(group) <= 12:
        return lambda track: group
    index = _Neighbours()
    by_id = {track.global_id: track for track in group}
    for track in group:
        index.add(track)
    return lambda track: (by_id[key] for key in index.nearby(track))


def _same_component(a, b):
    """A repeated detail must explain its peer, not just lie on the same body."""
    if (a.label != b.label or a.semantic_feature.shape != b.semantic_feature.shape
            or a.semantic_feature @ b.semantic_feature < .85):
        return False
    # A fleeting mask can climb the housing, reducing coverage of the
    # component. Require a strong peer and stricter parent support below.
    brief = a.hits <= 6
    if brief and (b.hits < 3 * a.hits or a.semantic_feature @ b.semantic_feature < .95):
        return False
    best = 0.
    for source, target in ((a.surface, b.surface), (b.surface, a.surface)):
        match = _agreement(source, target)
        if match is None:
            return False
        near, broad, offset, color = match
        if brief:
            if near < .55 or broad < .75 or offset > .020 or color > 24:
                return False
        elif near < .70 or offset > .012 or color > 28:
            return False
        best = max(best, near)
    return best >= (.70 if brief else .95)


def _review_components(candidates, parents, index, blocked, stamp, separate):
    # Two masks of a component can have different extents even when their
    # common detail is nearly exact. Keep the stronger ID AND its parent.
    components = [t for t in candidates if (t.global_id in parents or t.hits <= 6)
                  and t.global_id not in blocked and not t.box.partial
                  and t.box.diagonal <= .50 and not _verified_face(t)]
    for old in sorted(components, key=lambda t: -t.hits):
        if old.state == "present" or stamp - old.last_seen_ns < 1_000_000_000:
            continue
        nearby = index.nearby(old)
        peers = []
        for key in nearby:
            peer = parents[key][0]
            if (key not in blocked and peer.last_seen_ns > old.last_seen_ns
                    and peer.hits >= 1.5 * old.hits and not _verified_face(peer)
                    and _same_component(old, peer) and not (separate and separate(old, peer))):
                peers.append(peer)
        if len(peers) != 1:
            continue
        peer = peers[0]
        extent = max(old.box.diagonal, peer.box.diagonal)
        count = max(old.surface.measured_count, peer.surface.measured_count)
        bodies = []
        for key in nearby:
            body = parents[key][0]
            if (key in blocked or body.label == old.label or body.box.diagonal < 2 * extent
                    or body.surface.measured_count < 4 * count):
                continue
            if all(matches_measured_patch(body.surface, part.surface, radius=.035, min_overlap=.85)
                   for part in (old, peer)):
                bodies.append(body)
        if len(bodies) != 1:
            continue
        if old.hits <= 6 and not matches_measured_patch(
                bodies[0].surface, old.surface, radius=.025, min_overlap=.90):
            continue
        blocked[old.global_id] = FRAGMENT_REASON


def _small_copy(fragment, body):
    """Look for a brief second identity during a longer track's observation gap."""
    if (body.hits < max(16, 4 * fragment.hits) or body.first_seen_ns >= fragment.first_seen_ns
            or body.last_seen_ns <= fragment.last_seen_ns or body.box.diagonal > .20
            or body.surface.measured_fraction < .80 or _verified_face(body)
            or body.semantic_feature.shape != fragment.semantic_feature.shape):
        return False
    # Distinct names can alternate on the same small object. A label seen
    # once in a long history, or merely a similar colour, is not enough.
    same = body.label == fragment.label
    if not same and (body.labels.get(fragment.label, 0) < max(2, .15 * body.hits)
                     or fragment.labels.get(body.label, 0) < 2):
        return False
    if body.semantic_feature @ fragment.semantic_feature < (.97 if same else .92):
        return False
    x, y = fragment.box, body.box
    scale = min(x.diagonal, y.diagonal)
    if (np.linalg.norm(x.center - y.center) > min(.065, .62 * scale)
            or scale < .70 * max(x.diagonal, y.diagonal)):
        return False
    if not _interleaved(fragment, body):
        return False
    a, b = fragment.surface, body.surface
    best = 0.
    for source, target in ((a, b), (b, a)):
        match = _agreement(source, target)
        if match is None:
            return False
        near, broad, offset, color = match
        if near < .65 or broad < .95 or offset > .03 or color > 40:
            return False
        best = max(best, near)
    return best >= .85


def _patch_support(fragment, body):
    # Cache geometry only. Surfaces and fitted boxes are replaced on update.
    entry = getattr(fragment.surface, "_patch_support", None)
    if (entry is not None and entry[0]() is body.surface and entry[1]() is body.box
            and entry[2]() is fragment.box):
        return entry[3]
    support = _measure_patch(fragment, body)
    fragment.surface._patch_support = ref(body.surface), ref(body.box), ref(fragment.box), support
    return support


def _measure_patch(fragment, body):
    """Compare material and spatial extent on the measured patch despite backlighting."""
    a, b = fragment.surface, body.surface
    rows = np.flatnonzero(a.measured)
    if len(rows) > 192:
        rows = rows[np.arange(192) * len(rows) // 192]
    points = a.xyz[rows]
    distance, index = b.measured_tree.query(points, distance_upper_bound=.15)
    close = distance < .05
    if close.mean() < .40:
        return None
    # Reject a narrow contact where the rest of the object is unsupported.
    if np.ptp(points[close, 2]) < .65 * np.ptp(points[:, 2]):
        return None

    def chroma(rgb):
        return rgb / np.maximum(60., rgb.sum(axis=1, keepdims=True))

    colors = b.colors[b.measured][index[close]]
    delta = chroma(a.colors[rows[close]]) - chroma(colors)
    if np.median(np.max(np.abs(delta), axis=1)) > .075:
        return None
    inside = _box_support(points, body.box, .025).mean()
    return (inside, (distance < .03).mean(), np.isfinite(distance).mean(),
            _supported_inside(body, fragment))


def _upright_repeat(old, body, similarity):
    """Sparse vertical structures can have very different fitted headings."""
    x, y = old.box, body.box
    if (old.label != body.label or similarity < .94 or old.box.partial
            or old.last_seen_ns >= body.last_seen_ns or not 4 <= old.hits <= .5 * body.hits
            or min(x.size[2], y.size[2]) < 1.6 * max(*x.size[:2], *y.size[:2])
            or min(*x.size[:2], *y.size[:2]) < .20
            or abs(x.center[2] - y.center[2]) + .5 * abs(x.size[2] - y.size[2]) > .07
            or np.linalg.norm(x.center[:2] - y.center[:2]) > .30 * min(*x.size[:2], *y.size[:2])):
        return False
    # Require support at both ends AND the middle. A shared base, a shared
    # crosspiece or two neighbouring uprights are insufficient on their own.
    for source, target in ((old, body), (body, old)):
        match = _agreement(source.surface, target.surface)
        if match is None:
            return False
        near, wide, shift, color = match
        if near < .45 or wide < .65 or shift > .01 or color > 55:
            return False
        points = source.surface.measured_xyz
        if len(points) > 256:
            points = points[np.arange(256) * len(points) // 256]
        height = (points[:, 2] - source.box.center[2]) / source.box.size[2]
        distance = target.surface.measured_tree.query(points, distance_upper_bound=.05)[0]
        for band in (height < -.25, np.abs(height) <= .25, height > .25):
            if band.sum() < 20 or np.isfinite(distance[band]).mean() < .33:
                return False
    return True


def _revisit_match(old, body, similarity):
    """Require fresh measurements in addition to coincident accumulated clouds."""
    x, y = old.box, body.box
    if (similarity < .85 or abs(x.center[2] - y.center[2] + .5 * (x.size[2] - y.size[2])) > .06
            or min(old.last_view.surface.measured_count, body.last_view.surface.measured_count) < 40):
        return False
    if old.first_seen_ns > body.last_seen_ns:
        # A few measurements can spill outside the fitted box. The visible
        # strip must span the full height and touch the same measured skin.
        if (body.hits < max(9, 3 * old.hits) or old.label != body.label or similarity < .88
                or x.diagonal > .60 * y.diagonal or abs(x.size[2] - y.size[2]) > .15 * y.size[2]):
            return False
        match = _agreement(old.surface, body.surface)
        recent = _agreement(old.last_view.surface, body.surface)
        if (match is None or recent is None or match[0] < .90 or recent[0] < .60
                or max(match[2], recent[2]) > .01):
            return False
        patch = _patch_support(old, body)
        return patch is not None and patch[0] >= .90 and patch[1] >= .80 and patch[3]
    if (old.last_seen_ns >= body.last_seen_ns or min(old.hits, body.hits) < 6
            or min(x.size[2], y.size[2]) < .45 or body.hits < .6 * old.hits):
        return False
    if old.label == body.label:
        # Distant spread and a more recent close view. The base can be
        # occluded in the close view, but the top and footprint must agree.
        if (min(np.sort(x.size[:2]) / np.maximum(.01, np.sort(y.size[:2]))) < 1.6
                or y.size[2] < .70 * x.size[2]
                or np.linalg.norm(x.center[:2] - y.center[:2]) > .30 * max(y.size[:2])
                or np.linalg.norm(old.last_view.observer - x.center) < max(
                    3., 1.8 * np.linalg.norm(body.last_view.observer - y.center))):
            return False
        match = _agreement(body.surface, old.surface)
        reverse = _agreement(old.surface, body.surface)
        recent = _agreement(body.last_view.surface, old.surface)
        if (match is None or reverse is None or recent is None or match[0] < .60
                or reverse[0] < .20 or recent[0] < .50 or max(match[2], reverse[2], recent[2]) > .01):
            return False
        patch = _patch_support(body, old)
        return patch is not None and patch[0] >= .95 and patch[2] >= .90
    # Two interrupted tracks with different primary names must repeatedly
    # agree on another name, and each last view must independently support
    # the opposite surface. Neighbouring items or an attached part rarely do.
    if similarity < .92 or min(x.diagonal, y.diagonal) < .75 * max(x.diagonal, y.diagonal):
        return False
    def repeated_names(t):
        return {name for name, n in t.labels.most_common(2) if n >= max(2, .20 * t.hits)}

    if repeated_names(old).isdisjoint(repeated_names(body)):
        return False
    for source, target in ((old, body), (body, old)):
        match = _agreement(source.surface, target.surface)
        recent = _agreement(source.last_view.surface, target.surface)
        if (match is None or recent is None or match[0] < .55 or match[1] < .75 or match[3] > 30
                or recent[0] < .30 or recent[1] < .65 or recent[3] > 30 or max(match[2], recent[2]) > .01):
            return False
        patch = _patch_support(source, target)
        if patch is None or patch[0] < .65 or patch[1] < .40 or patch[2] < .90:
            return False
    return True


def _obscured_copy(old, current):
    """Recover a narrow occluded view or replace a diffuse, distant one."""
    a, b = old.surface, current.surface
    x, y = old.box, current.box
    if (current.first_seen_ns >= old.first_seen_ns or current.last_seen_ns == old.last_seen_ns
            or current.last_seen_ns == old.first_seen_ns
            or current.last_motion_ns is not None
            or _verified_face(current) or b.measured_fraction < .80
            or b.measured_count < 300 or current.semantic_feature.shape != old.semantic_feature.shape
            or np.any(a.lower > b.upper) or np.any(b.lower > a.upper)):
        return False
    similarity = old.semantic_feature @ current.semantic_feature
    if _revisit_match(old, current, similarity):
        return True
    if current.hits < max(12, old.hits) or old.label not in current.labels:
        return False
    if min(x.size[2], y.size[2]) >= 1. and _upright_repeat(old, current, similarity):
        return True
    # A long-range return can encompass the sharper, later track. Require it
    # to be bracketed in time, with matching top and bottom, and observations
    # of the same material at several heights in both directions.
    if x.diagonal > y.diagonal:
        if (similarity < .84 or old.hits < 10 or old.last_seen_ns >= current.last_seen_ns
                or current.labels[old.label] < 2 or y.size[2] < .5
                or min(np.sort(x.size[:2]) / np.maximum(.01, np.sort(y.size[:2]))) < 1.35
                or abs(x.size[2] - y.size[2]) + abs(x.center[2] - y.center[2]) > .12
                or np.linalg.norm(x.center[:2] - y.center[:2]) > .35 * max(y.size[:2])):
            return False
        far = np.linalg.norm(old.last_view.observer - x.center)
        near = np.linalg.norm(current.last_view.observer - y.center)
        if far < max(3., 1.65 * near):
            return False
        forward, reverse = _agreement(b, a), _agreement(a, b)
        if (forward is None or reverse is None or forward[0] < .45 or forward[1] < .75
                or reverse[0] < .20 or reverse[1] < .40 or max(forward[2], reverse[2]) > .01):
            return False
        support = _patch_support(current, old)
        return support is not None and support[0] >= .95 and support[2] >= .90

    if (similarity < .87 or a.measured_count > .4 * b.measured_count
            or x.diagonal > .75 * y.diagonal or x.size[2] < .35 * y.size[2]
            or abs((x.center[2] - y.center[2]) + .5 * (x.size[2] - y.size[2])) > .08):
        return False
    match = _agreement(a, b)
    if match is None or match[2] > .010:
        return False
    support = _patch_support(old, current)
    if support is None or not support[3]:
        return False
    inside, tight, wide, _ = support
    # A brief re-detection must be almost wholly enclosed. Across labels,
    # insist on a much closer surface match and a shared visual identity.
    if old.hits <= 5 and current.hits >= 3 * old.hits and inside >= .95:
        if old.label == current.label:
            return (match[0] >= .85 and match[1] >= .98 and tight >= .60
                    and abs(x.size[2] - y.size[2]) <= .20 * y.size[2])
        # For a different label a single broad mask could contain a separate
        # accessory. Require a vertical strip seen again on the same skin.
        if (similarity < .93 or match[0] < .97 or tight < .85
                or x.size[2] < 2 * max(x.size[:2]) or old.last_view.surface.measured_count < 40):
            return False
        recent = _agreement(old.last_view.surface, current.last_view.surface)
        return recent is not None and recent[0] >= .85 and recent[2] < .015
    # A longer upper fragment may include some stray depth. Confirm the
    # upper crosspiece in the other direction before withholding it.
    if (old.last_seen_ns >= current.last_seen_ns or current.label not in old.labels
            or similarity < .90 or inside < .70 or tight < .45 or wide < .90
            or match[0] < .65 or match[1] < .80 or max(x.size[:2]) < .7 * max(y.size[:2])):
        return False
    top = b.measured_xyz
    top = top[top[:, 2] >= y.center[2] + .35 * y.size[2]]
    if len(top) < 80:
        return False
    distance = a.measured_tree.query(top[::max(1, len(top) // 192)], distance_upper_bound=.05)[0]
    return np.isfinite(distance).mean() >= .60


def _review_obscured(candidates, parents, index, blocked, stamp, separate):
    proposals = {}
    # Shorter histories may participate only in the fresh-view verification.
    for t in candidates:
        if (6 <= t.hits < 12 and not t.box.partial and t.surface.measured_count >= 300
                and t.global_id not in blocked and t.box_review_reason in (None, FRAGMENT_REASON)):
            index.add(t)
            parents[t.global_id] = t, {name for name, n in t.labels.items() if n >= max(2, .2 * t.hits)}
    for old in candidates:
        if (old.global_id in blocked or old.box_review_reason not in (None, FRAGMENT_REASON)
                or old.state == "present" or stamp - old.last_seen_ns < 1_000_000_000
                or old.last_motion_ns is not None or _verified_face(old)
                or old.surface.measured_count < 80 or old.surface.measured_fraction < .80
                or old.box.diagonal < .30 or min(old.box.size) < .075):
            continue
        name = old.label
        common = {k for k, n in old.labels.most_common(2) if n >= max(2, .20 * old.hits)}
        matches = [key for key in index.nearby(old)
                   if key not in blocked and (name in parents[key][0].labels
                                              or not common.isdisjoint(parents[key][1]))
                   and _obscured_copy(old, parents[key][0])
                   and not (separate and separate(old, parents[key][0]))]
        if len(matches) == 1:
            proposals[old.global_id] = matches[0]
    for child, body in proposals.items():
        if body not in proposals:
            blocked[child] = FRAGMENT_REASON


def _review_copies(candidates, blocked, stamp, sparse=(), separate=None):
    # Process complete, dense bodies first. A withheld fragment can never
    # stand in for its parent or form a transitive bridge to another object.
    parents = {}
    index = _Neighbours()

    def rank(t):
        # A verified closed face of a cabinet is a stronger anchor than
        # a broader return that may include the background beside it.
        return t.box.partial, not _verified_face(t), -t.surface.measured_count, t.global_id

    # Present parents must be considered for ambiguity even when sparser.
    # They may veto a match, but cannot displace a better-supported body.
    for child in sorted(candidates, key=lambda t: (t.state != "present", rank(t))):
        if child.global_id in blocked or child.box_review_reason not in (None, FRAGMENT_REASON):
            continue
        names = {name for name, hits in child.labels.items() if hits >= max(2, .10 * child.hits)}
        names.add(child.label)
        if (not _verified_face(child) and child.state != "present"
                and stamp - child.last_seen_ns >= 1_000_000_000):
            glimpse = _compact_glimpse(child)
            matches = []
            for key in index.nearby(child):
                parent, labels = parents[key]
                if names.isdisjoint(labels) and not (
                        glimpse and parent.surface.measured_count >= 2 * child.surface.measured_count):
                    continue
                if _duplicate(child, parent) and not (separate and separate(child, parent)):
                    matches.append(parent)
                    if len(matches) > 1:
                        break
            if len(matches) == 1 and rank(matches[0]) < rank(child):
                blocked[child.global_id] = FRAGMENT_REASON
                continue
        if not child.box.partial and child.hits >= 12:
            index.add(child)
            parents[child.global_id] = child, names
    _review_components(candidates, parents, index, blocked, stamp, separate)
    _review_obscured(candidates, parents, index, blocked, stamp, separate)
    # The extra sparse returns are never allowed to act as parents. Recheck
    # current geometry each time, so an independent sighting restores the ID.
    for old in sparse:
        if (old.global_id in blocked or old.state == "present"
                or old.box_review_reason not in (None, FRAGMENT_REASON)
                or stamp - old.last_seen_ns < 1_000_000_000):
            continue
        if sum(_small_copy(old, parents[key][0]) and not (separate and separate(old, parents[key][0]))
               for key in index.nearby(old)
               if key not in blocked) == 1:
            blocked[old.global_id] = FRAGMENT_REASON


def publication_checks(tracks, stamp, *, check_panels=True, motion_gap_s=1.8, separate=None):
    """Check both the accumulated cloud and the latest single-view footprint."""
    cutoff = stamp - int(motion_gap_s * 1e9)
    blocked = {}
    candidates = []
    sparse = []
    panels = []
    groups = {}
    for track in tracks:
        if track.global_id is None or track.state == "absent":
            continue
        view = track.last_view
        if max(track.box.size) >= .80 and max(view.observation.box.size) >= .80:
            if ((_streak(view.surface.xyz, view.observer) and _streak(track.xyz, view.observer))
                    or (split_depth_layers(view.surface, view.observer)
                        and split_depth_layers(track.surface, view.observer))):
                blocked[track.global_id] = DEPTH_REASON
                continue
        # A moving track must not hide its neighbour or be hidden by it.
        # Apply this once, before any of the duplicate checks.
        if not check_panels or _unsettled(track, stamp, cutoff):
            continue
        if track.semantic_feature is not None and getattr(track, "label", ""):
            if track.surface.measured_count >= 20 and track.surface.measured_fraction >= .65:
                candidates.append(track)
            if (3 <= track.hits <= 6 and not track.box.partial and track.box.diagonal <= .20
                    and 12 <= track.surface.measured_count <= 64 and track.surface.measured_fraction >= .80
                    and not _verified_face(track)):
                sparse.append(track)
        if _verified_face(track):
            continue
        if _panel(track):
            panels.append(track)
        if track.box.diagonal >= .20 and track.surface.measured_count >= 20:
            groups.setdefault(getattr(track, "label", ""), []).append(track)
    # A partial observation can be confirmed before its parent is visible
    # again. Withhold only unambiguous copies; keep the ID for later recovery.
    for label, group in groups.items():
        if not label or len(group) < 2:
            continue
        nearby = _local_group(group)
        for old in group:
            if ((old.hits > 12 and not old.box.partial) or old.state == "present"
                    or old.global_id in blocked or stamp - old.last_seen_ns < 1_000_000_000):
                continue
            if sum((_covered_fragment(old, t) or _clipped_patch(old, t)) and not (separate and separate(old, t))
                   for t in nearby(old)
                   if t.global_id not in blocked and not t.box_review_reason) == 1:
                blocked[old.global_id] = FRAGMENT_REASON
    # Only suppress an old, unconfirmed copy against a better supported panel.
    # Never merge IDs, transfer features, or lock out a later independent sighting.
    nearby = _local_group(panels)
    for old in panels:
        held = old.box_review_reason == PANEL_REASON
        if ((old.state != "unknown" and not held) or old.state == "present"
                or stamp - old.last_seen_ns < 2_000_000_000):
            continue
        for current in nearby(old):
            if ((current.state == "present" or held)
                    and current.last_seen_ns > old.last_seen_ns and _same_panel(old, current)
                    and not (separate and separate(old, current))):
                blocked[old.global_id] = PANEL_REASON
                break
    _review_copies(candidates, blocked, stamp, sparse, separate)
    return blocked
