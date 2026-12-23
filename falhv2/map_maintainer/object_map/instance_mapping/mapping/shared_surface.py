"""Reversible review of a second track on an already measured surface."""

import numpy as np
from scipy.spatial import cKDTree

from .consolidation import _view_cells
from .observed_geometry import _box_support
from .publication import FRAGMENT_REASON, _Neighbours, _agreement, _patch_support, _unsettled, _verified_face


def _repeated_volume(part, body, match):
    # Two short overlapping tracks can trade places at a mask split. A
    # label switch is common. Require co-location in both directions and
    # a consistent local colour, not just two intersecting bounding boxes.
    a, b = part.box, body.box
    if (part.last_seen_ns == body.last_seen_ns or min(a.size) < .06
            or abs(a.diagonal - b.diagonal) > .28 * b.diagonal
            or np.linalg.norm(a.center - b.center) > .25 * a.diagonal):
        return False
    reverse = _agreement(body.surface, part.surface)
    return (reverse is not None and max(match[0], reverse[0]) >= .78
            and all(near >= .55 and broad >= .90 and offset < .012 and color <= 30
                    for near, broad, offset, color in (match, reverse)))


def _shared_base(part, body, match):
    """Two views of an upright surface with a common horizontal base.

    Upper returns can move along the ray on a glossy angled face. The
    lower face must still coincide over an area, not just along a seam.
    """
    a, b = part.box, body.box
    if (part.label != body.label or part.first_seen_ns == body.first_seen_ns
            or body.surface.measured_count < 1.5 * part.surface.measured_count
            or part.last_seen_ns != body.last_seen_ns
            or min(part.hits, body.hits) < 6 or min(a.size[2], b.size[2]) < .15
            or abs(a.center[2] - b.center[2]) + .5 * abs(a.size[2] - b.size[2]) > .055
            or match[0] < .30 or match[1] < .60 or match[2] > .018):
        return False
    points = part.surface.measured_xyz
    if _box_support(points, b, .04).mean() < .88:
        return False
    height = points[:, 2] - (a.center[2] - .5 * a.size[2])
    lower = points[height < .25 * a.size[2]]
    upper = points[height > .70 * a.size[2]]
    if min(len(lower), len(upper)) < max(24, .12 * len(points)):
        return False
    tree = body.surface.measured_tree
    distance, idx = tree.query(lower, distance_upper_bound=.045)
    near = np.isfinite(distance)
    if near.mean() < .78 or (distance < .025).mean() < .45:
        return False
    shared = lower[near]
    if (np.linalg.eigvalsh(np.cov(shared[:, :2].T))[0] < .025**2
            or np.median(np.abs(shared[:, 2] - body.surface.measured_xyz[idx[near], 2])) > .018):
        return False
    # The upper patch must also be contained horizontally. Do not hide
    # an item merely resting on another flat object.
    other = body.surface.measured_xyz
    band = other[other[:, 2] >= b.center[2] + .15 * b.size[2]]
    if len(band) < 24:
        return False
    return (cKDTree(band).query(upper, distance_upper_bound=.15)[0] < .15).mean() >= .80


def _shared_skin(part, body, match):
    """Different scales of one object need distributed, same-material support."""
    near, broad, offset, color = match
    x, y = part.box, body.box
    if (body.hits < 10 or not .25 * y.diagonal <= x.diagonal <= .78 * y.diagonal
            or body.surface.measured_count < 1.5 * part.surface.measured_count
            or near < .68 or broad < .93 or offset > .012):
        return False
    # A nested patch rendered by the same surface must also agree in
    # colour. An independently coloured item lying on it stays visible.
    if (near >= .97 and color <= 28 and offset <= .006 and min(x.size) <= .04
            and min(x.size) <= .15 * max(x.size)
            and min(part.hits, body.hits) >= 4 and body.hits >= part.hits
            and part.first_seen_ns >= body.first_seen_ns):
        xyz = part.surface.measured_xyz
        if (_box_support(xyz, y, .025).mean() >= .98
                and (body.surface.measured_tree.query(xyz, distance_upper_bound=.025)[0] < .025).mean() >= .85):
            return _connected(part.surface, body.surface)
    # For a less exact match require relief and an unbroken measured
    # connection on the larger object. This guards against a second
    # detached object contained in a broad segmentation mask.
    if (x.diagonal < .24 or min(x.size) < .10 or part.first_seen_ns <= body.first_seen_ns
            or part.last_seen_ns > body.last_seen_ns or part.surface.measured_count < 100):
        return False
    support = _patch_support(part, body)
    if support is None or support[0] < .88 or not support[3]:
        return False
    brief = (part.hits <= 4 and body.hits >= 4 * part.hits
             and part.last_seen_ns < body.last_seen_ns and x.size[2] >= .6 * y.size[2])
    # A broad mask can also include a real object in front of it or
    # resting on it. Only allow a secondary contour forming the top
    # of the same upright volume, centred over its measured lower part.
    top = (abs(x.center[2] - y.center[2] + .5 * (x.size[2] - y.size[2])) < .045
           and x.size[2] < .50 * y.size[2] and y.size[2] > 1.5 * max(y.size[:2])
           and np.linalg.norm(x.center[:2] - y.center[:2]) < .25 * min(y.size[:2])
           and part.hits >= body.hits and part.last_seen_ns == body.last_seen_ns
           and np.max(np.abs(part.surface.measured_chroma - body.surface.measured_chroma)) < .035)
    if not brief and not (top and color <= 32 and support[1] >= .40):
        return False
    return _connected(part.surface, body.surface)


def _connected(patch, whole):
    # The full observation needs points bridging the shared region and
    # the rest. Isolated islands inside one wide mask are not a connection.
    xyz = whole.measured_xyz
    close = patch.measured_tree.query(xyz, distance_upper_bound=.055)[0] < .055
    if min(close.sum(), (~close).sum()) < 24:
        return False
    gap = cKDTree(xyz[~close]).query(xyz[close], distance_upper_bound=.055)[0]
    return (gap < .055).sum() >= max(12, .10 * len(gap))


def _wider_view(part, body, match):
    """A late view of a short track bridges its initial patch and a complete object."""
    if (part.last_view is None or part.hits > 6 or body.hits < 3 * part.hits
            or not part.first_seen_ns < body.first_seen_ns <= part.last_seen_ns < body.last_seen_ns
            or body.first_seen_ns - part.first_seen_ns > 2_000_000_000
            or part.box.diagonal > .65 * body.box.diagonal or part.last_view.observation.box.partial
            or part.last_view.observation.box.diagonal < 2 * part.box.diagonal
            or part.semantic_feature is None or body.semantic_feature is None
            or part.semantic_feature.shape != body.semantic_feature.shape
            or not part.semantic_feature @ body.semantic_feature >= .95
            or match[0] < .90 or match[1] < .98 or match[2] > .008):
        return False
    view = part.last_view.surface
    if view.measured_count < 80 or view.measured_fraction < .8:
        return False
    def overlap(source, target):
        d = target.measured_tree.query(source.measured_xyz, distance_upper_bound=.055)[0]
        return np.isfinite(d).mean()
    return (_box_support(part.surface.measured_xyz, body.box, .025).mean() >= .95
            and overlap(part.surface, view) >= .75 and overlap(view, body.surface) >= .70
            and overlap(body.surface, view) >= .30 and _connected(part.surface, body.surface))


def _explained(part, body):
    if (body.surface.measured_count < part.surface.measured_count
            or part.first_seen_ns > body.last_seen_ns or body.first_seen_ns > part.last_seen_ns
            or body.box.partial or body.support is not None
            or np.any(part.surface.lower > body.surface.upper)
            or np.any(body.surface.lower > part.surface.upper)):
        return False
    match = _agreement(part.surface, body.surface)
    if match is None:
        return False
    return (_repeated_volume(part, body, match) or _shared_skin(part, body, match)
            or _shared_base(part, body, match) or _wider_view(part, body, match))


class NestedViews:
    """Distinguish repeated one-way containment from two independent masks.

    A small mask rarely contains the entire parent, even if every one
    of its pixels belongs to the parent. Bidirectional agreement of the
    outlines alone is therefore a poor test of whether a patch is separate.
    """

    def __init__(self):
        self.votes = {}

    def observe(self, tracks, stamp):
        current = [t for t in tracks if t.global_id is not None and t.last_seen_ns == stamp
                   and t.last_view is not None and t.last_motion_ns is None
                   and t.state == "present" and t.last_view.cell_support.size]
        for part in current:
            if part.last_view.surface.measured_count < 4:
                continue
            x = _view_cells(part.last_view)
            count = np.count_nonzero(x)
            if count < 4:
                continue
            for body in current:
                if body.box.diagonal <= 0 or not .25 * body.box.diagonal <= part.box.diagonal <= .70 * body.box.diagonal:
                    continue
                y = _view_cells(body.last_view)
                if np.count_nonzero(y) < 2 * count or np.count_nonzero(x & y) < .95 * count:
                    continue
                a, b = part.last_view.surface, body.last_view.surface
                if b.measured_count < 24:
                    continue
                near = b.measured_tree.query(a.measured_xyz, distance_upper_bound=.045)[0]
                if np.isfinite(near).mean() < .60:
                    continue
                key = part.local_track_id, body.local_track_id
                n, prev = self.votes.get(key, (0, None))
                if prev is None or stamp - prev >= 100_000_000:
                    self.votes[key] = n + 1, stamp
        if len(self.votes) > 2 * len(tracks):
            live = {t.local_track_id for t in tracks if t.state != "absent"}
            self.votes = {pair: v for pair, v in self.votes.items() if all(i in live for i in pair)}

    def explains(self, part, body):
        votes, _ = self.votes.get((part.local_track_id, body.local_track_id), (0, None))
        if (votes >= max(3, .7 * part.hits) and part.box.diagonal < .20
                and body.hits >= 2 * part.hits and body.first_seen_ns < part.first_seen_ns
                and part.last_seen_ns == body.last_seen_ns and part.last_view is not None
                and body.last_view is not None and part.last_view.observation.box.partial
                and body.last_view.observation.box.partial and _verified_face(body)
                and _flush_plane(part.surface, body.surface)):
            return True
        if (votes < max(5, .50 * part.hits) or part.hits > body.hits
                or body.first_seen_ns > part.first_seen_ns or part.last_seen_ns > body.last_seen_ns
                or part.semantic_feature is None or body.semantic_feature is None
                or part.semantic_feature.shape != body.semantic_feature.shape
                or not part.semantic_feature @ body.semantic_feature >= .94
                or body.surface.measured_count < 2 * part.surface.measured_count):
            return False
        # Full-height items and separate objects sitting on top of the
        # support cannot be explained by a mark on an interior surface.
        if (part.box.size[2] > .60 * body.box.size[2]
                or part.box.center[2] + .50 * part.box.size[2] > body.box.center[2] + .5 * body.box.size[2] - .02):
            return False
        match = _agreement(part.surface, body.surface)
        if match is None or match[0] < .98 or match[2] > .005:
            return False
        xyz = part.surface.measured_xyz
        dist = body.surface.measured_tree.query(xyz, distance_upper_bound=.025)[0]
        return (_box_support(xyz, body.box, .025).mean() >= .98 and np.isfinite(dist).mean() >= .85
                and _connected(part.surface, body.surface))


def _flush_plane(part, body):
    """Require a thin mark on an established plane, including the local surface normal."""
    if part.measured_count < 12 or body.measured_count < 80:
        return False
    def fit(points):
        center = points.mean(0)
        _, s, axes = np.linalg.svd(points - center, full_matrices=False)
        return center, s / np.sqrt(len(points)), axes[-1]
    points = part.measured_xyz
    _, scale, axis = fit(points)
    center, other, normal = fit(body.measured_xyz)
    return (scale[1] > .012 and scale[2] < .003 and other[2] < .012
            and abs(axis @ normal) > .995
            and np.mean(np.abs((points - center) @ normal) < .016) > .90
            and (body.measured_tree.query(points, distance_upper_bound=.045)[0] < .045).mean() >= .90)


def _consistent_view(track):
    # A short observation assigned to a much taller object under a
    # different label is not evidence for rejecting a future match.
    view = track.last_view.observation
    return (view is None or track.hits < 4 or view.label == track.label
            or view.box.size[2] >= .60 * track.box.size[2])


def observe_distinct_masks(tracks, stamp, history):
    """Remember co-visible neighbours even before either has a global ID.

    Disjoint 3D surfaces skip the usual consolidation votes. This matters for
    two rows of similar small objects with the same spacing in both rows.
    """
    active = [t for t in tracks if t.last_seen_ns == stamp and t.last_view is not None
              and t.state != "absent" and t.box.diagonal < .55 and _consistent_view(t)]
    for i, a in enumerate(active):
        for b in active[i+1:]:
            if np.linalg.norm(a.box.center - b.box.center) > .30:
                continue
            x, y = _view_cells(a.last_view), _view_cells(b.last_view)
            if np.count_nonzero(x & y) < .35 * min(np.count_nonzero(x), np.count_nonzero(y)):
                history.add(tuple(sorted((a.local_track_id, b.local_track_id))))
    if len(history) > 2 * len(tracks):
        live = {t.local_track_id for t in tracks if t.state != "absent"}
        history.intersection_update({(a, b) for a, b in history if a in live and b in live})


def review_shared_surfaces(tracks, stamp, separate, withheld, distinct_masks=None,
                           nested=None, independent_views=None):
    """Only published, settled bodies can explain an inactive second track.

    Recompute ownership at each review. The full observation history and
    original ID remain available for an independent sighting or motion.
    """
    if distinct_masks is not None:
        observe_distinct_masks(tracks, stamp, distinct_masks)

    if nested is not None:
        nested.observe(tracks, stamp)

    def independent(a, b):
        return (separate(a, b) or (distinct_masks is not None
                and tuple(sorted((a.local_track_id, b.local_track_id))) in distinct_masks))

    def explained(part, body):
        if part.box.diagonal >= .20 and _explained(part, body) and not independent(part, body):
            return True
        if (nested is None or independent_views is None or independent_views(part, body)
                or (distinct_masks and tuple(sorted((part.local_track_id, body.local_track_id))) in distinct_masks)):
            return False
        return nested.explains(part, body)

    candidates = [
        t for t in tracks if t.global_id is not None and t.global_id not in withheld
        and not t.resume_pending and t.state != "absent" and t.box_review_reason in (None, FRAGMENT_REASON)
        and t.hits >= 2 and ((t.box.diagonal >= .20 and t.surface.measured_count >= 48)
                          or (nested is not None and .10 <= t.box.diagonal < .20
                              and t.surface.measured_count >= 12 and t.last_view is not None
                              and t.last_view.observation.box.partial))
        and t.surface.measured_fraction >= .80 and t.last_motion_ns is None
        and not t.negative_hits and not t.settling_geometry and t.motion_step is None
        and not _unsettled(t, stamp, stamp - 2_000_000_000)
    ]
    index, owners, protected = _Neighbours(), {}, set()
    for tr in sorted(candidates, key=lambda t: (-t.surface.measured_count, -t.hits, t.global_id)):
        if (tr.state != "present" and stamp - tr.last_seen_ns >= 500_000_000
                and not _verified_face(tr) and tr.support is None):
            matches = [owners[k] for k in index.nearby(tr)
                       if explained(tr, owners[k])]
            if len(matches) == 1:
                protected.add(matches[0].global_id)
                withheld[tr.global_id] = FRAGMENT_REASON
                continue
        if tr.hits >= 3 and tr.box.diagonal >= .20 and not tr.box.partial and tr.support is None:
            owners[tr.global_id] = tr
            index.add(tr)
    _review_offsets(candidates, stamp, independent, withheld, protected)


def _offset(first, second):
    """A candidate local position error, never inferred from a single match."""
    a, b = first.box, second.box
    if (first.label != second.label or first.hits < 1.5 * second.hits
            or not first.first_seen_ns < second.first_seen_ns <= first.last_seen_ns < second.last_seen_ns
            or second.last_seen_ns - first.last_seen_ns > 4_000_000_000
            or not .08 < np.linalg.norm(a.center - b.center) < .22
            or min(a.size[2], b.size[2]) < .10
            or abs(a.size[2] - b.size[2]) > .04 or abs(a.center[2] - b.center[2]) > .04
            or min(a.diagonal, b.diagonal) < .55 * max(a.diagonal, b.diagonal)):
        return None
    src, dst = second.surface, first.surface
    if np.max(np.abs(src.measured_chroma - dst.measured_chroma)) > .05:
        return None
    shift = np.median(dst.measured_xyz, axis=0) - np.median(src.measured_xyz, axis=0)
    shift[2] = 0.
    if not .08 < np.linalg.norm(shift) < .20:
        return None
    return shift


def _explains_offset(first, second, shift):
    a, b = first.surface, second.surface
    for source, target, delta in ((b, a, shift), (a, b, -shift)):
        before = target.measured_tree.query(source.measured_xyz, distance_upper_bound=.055)[0]
        if np.isfinite(before).mean() > .20:
            return False
        after = target.measured_tree.query(source.measured_xyz + delta, distance_upper_bound=.055)[0]
        if np.isfinite(after).mean() < .65 or np.median(after) >= .04:
            return False
    return True


def _review_offsets(candidates, stamp, separate, withheld, protected):
    # A shift must be independently explained by a second landmark seen on
    # the same pass. Use the other pair's shift, not a fitted self-alignment.
    stable = [t for t in candidates if t.global_id not in withheld and not t.box.partial
              and t.state != "present" and t.support is None and not _verified_face(t)
              and t.hits >= 3 and .20 <= t.box.diagonal < .50 and stamp - t.last_seen_ns >= 1_000_000_000]
    groups = {}
    for t in stable:
        groups.setdefault(t.label, []).append(t)
    proposals, used = {}, set()
    for group in groups.values():
        if len(group) < 2:
            continue
        for later in group:
            matches = []
            for early in group:
                delta = _offset(early, later)
                if delta is not None and not separate(early, later):
                    matches.append((early, later, delta))
            if len(matches) == 1 and later.global_id not in protected:
                first = matches[0][0]
                if first.global_id in used:
                    proposals.pop(first.global_id, None)
                    continue
                used.add(first.global_id)
                proposals[first.global_id] = matches[0]
    by_stamp = {}
    for link in proposals.values():
        first, later, _ = link
        if later.global_id not in used:
            by_stamp.setdefault(first.last_seen_ns, []).append(link)
    for matches in by_stamp.values():
        for i, (a, b, shift) in enumerate(matches):
            for x, y, other in matches[i+1:]:
                if (len({a.global_id, b.global_id, x.global_id, y.global_id}) != 4
                        or not .50 < np.linalg.norm(a.box.center - x.box.center) < 2.
                        or np.linalg.norm(shift - other) > .05
                        or max(b.first_seen_ns, y.first_seen_ns) > min(b.last_seen_ns, y.last_seen_ns)):
                    continue
                if _explains_offset(a, b, other) and _explains_offset(x, y, shift):
                    withheld[b.global_id] = withheld[y.global_id] = FRAGMENT_REASON
