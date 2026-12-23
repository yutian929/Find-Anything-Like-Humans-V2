"""Join clipped pieces of a stationary upright surface on repeated continuous views."""

import numpy as np

from .observed_geometry import _fit_box
from .shape import axes, union_extent
from .structural_review import STRUCTURE_REASON
from .surface_fusion import _merge_surface


_WINDOW_NS = 15_000_000_000


def _fixed(t, *, fragment=False):
    hinge = t.articulation
    return (t.global_id is not None and t.state not in ("moving", "absent")
            and not t.negative_hits and not t.resume_pending and not t.registration_pending
            and (not t.box_review_reason or (fragment and t.box_review_reason == STRUCTURE_REASON))
            and t.last_motion_ns is None and t.motion_step is None and t.pending_move is None
            and t.support is None and t.replacement is None and not t.settling_geometry
            and t.semantic_feature is not None and t.last_view is not None
            and t.surface.measured_count >= 180 and t.surface.measured_fraction >= .80
            and (hinge is None or (hinge.whole and not hinge.side and not hinge.angle
                 and (hinge.pending is None or not hinge.pending.side)
                 and hinge.moving_points is None and hinge.point_surface is None and hinge.interior is None)))


def _bridge(local, first, second):
    """In multiple horizontal bands, the same mask must span both measured patches."""
    bounds = [np.quantile(local[match, 2], [.05, .95]) for match in (first, second)]
    low, high = max(pair[0] for pair in bounds), min(pair[1] for pair in bounds)
    if high - low < .50:
        return False
    votes = 0
    for z in np.linspace(low, high, 4)[:-1]:
        band = (local[:, 2] >= z) & (local[:, 2] <= z + (high - low) / 3)
        if min(np.count_nonzero(band & patch) for patch in (first, second)) < 8:
            continue
        left, right = sorted(np.median(local[band & patch, 0]) for patch in (first, second))
        # A break in depth also separates two neighbouring, parallel faces.
        section = local[band & (local[:, 0] >= left) & (local[:, 0] <= right), :2]
        if right - left < .18 or len(section) < 3:
            continue
        ordered = section[np.argsort(section[:, 0])]
        if (ordered[0, 0] - left <= .09 and right - ordered[-1, 0] <= .09
                and np.linalg.norm(np.diff(ordered, axis=0), axis=1).max() <= .09):
            votes += 1
    return votes >= 2


def _witness(body, piece, observed=None):
    a, b = body.box, piece.box
    major = int(np.argmax(a.size[:2]))
    basis = axes(a.yaw)[:, [major, 1-major, 2]]
    axis = axes(b.yaw)[:, np.argmax(b.size[:2])]
    offset = (b.center - a.center) @ basis
    if (max(b.size[:2]) > .75 * a.size[major] or abs(axis @ basis[:, 0]) < .95
            or abs(offset[1]) > .16 or abs(offset[0]) > a.size[major]
            or abs(offset[2]) + .5 * b.size[2] > .5 * a.size[2] + .25
            or body.semantic_feature.shape != piece.semantic_feature.shape
            or not body.semantic_feature @ piece.semantic_feature >= .75):
        return None
    # A clip of an already enlarged sheet can be too small to win
    # association. Accept its *geometry* as evidence only inside the sheet,
    # with a strong appearance match to both parts and no competing owner.
    if observed is not None:
        if (abs(offset[0]) + .5 * max(b.size[:2]) > .5 * a.size[major]
                or observed.feature is None or observed.feature.shape != body.semantic_feature.shape
                or not min(observed.feature @ track.semantic_feature for track in (body, piece)) >= .90):
            return None
    view = (observed or body.last_view).surface
    if view.measured_count < 200 or view.measured_fraction < .80:
        return None
    points = view.measured_xyz
    local = (points - a.center) @ basis
    if np.ptp(local[:, 1]) > .22:
        return None
    first, second = (s.measured_tree.query(points, distance_upper_bound=.065)[0]
                     for s in (body.surface, piece.surface))
    main, part = np.isfinite(first), np.isfinite(second)
    if (main.mean() < .30 or part.sum() < 80 or (second < .035).sum() < 35
            or (first < .035).sum() < 40
            or np.ptp(local[part, 0]) < .2 or not _bridge(local, main, part)):
        return None
    # A quick glimpse may corroborate a second broad view, but it cannot
    # authorize a join on its own.
    d = view.measured_tree.query(piece.surface.measured_xyz, distance_upper_bound=.065)[0]
    return np.isfinite(d).mean()


def _fuse(body, piece, config):
    old = body.box
    major = int(np.argmax(old.size[:2]))
    normal = axes(old.yaw)[:, 1-major]
    admit = piece.surface.measured & (np.abs((piece.xyz-old.center) @ normal) < .18)
    if admit.mean() < .80:
        return None
    merged = _merge_surface(body.surface, piece.surface, admit, config)
    if merged is body.surface:
        return None
    fitted = union_extent(old, _fit_box(merged, old.yaw, False), partial=False)
    limit = body.combined_span or old.diagonal
    if fitted.size[1-major] > .30 or fitted.diagonal > 1.40 * limit:
        return None
    return merged, fitted, limit


class SheetFragments:
    def __init__(self):
        self.previous = {}

    def joins(self, tracks, stamp, separate, config, unassigned=()):
        self.previous = {key: v for key, v in self.previous.items() if stamp - v[0] < _WINDOW_NS}
        views = []
        for body in tracks:
            if (body.box.partial or body.hits < 6 or body.box.size[2] < 1.
                    or max(body.box.size[:2]) < .75 or min(body.box.size[:2]) > .28 or not _fixed(body)):
                continue
            if body.last_seen_ns == stamp and body.state == "present":
                views.append((body, None))
            elif body.combined_span and 0 < stamp - body.last_seen_ns < _WINDOW_NS:
                views.extend((body, view) for view in unassigned if view.observation.box.partial)
        if not views:
            return
        for piece in list(tracks):
            if (not piece.box.partial or piece.hits < 3 or stamp - piece.last_seen_ns < 2_000_000_000
                    or piece.box.size[2] < .75 or min(piece.box.size[:2]) > .25
                    or not _fixed(piece, fragment=True)):
                continue
            matches = []
            for body, observed in views:
                if separate(body, piece):
                    continue
                ratio = _witness(body, piece, observed)
                if ratio is not None and ratio >= (.90 if observed is not None else .20):
                    matches.append((body, ratio, observed or body.last_view))
            if len(matches) != 1:
                continue
            body, ratio, view = matches[0]
            key = (body.local_track_id, piece.local_track_id)
            old = self.previous.get(key)
            if view.observer is None:
                continue
            if old is None or old[1] != piece.last_seen_ns:
                self.previous[key] = (stamp, piece.last_seen_ns, view.observer, view.forward)
                continue
            if (old[0] >= stamp or ratio < .50
                    or (np.linalg.norm(old[2] - view.observer) < .08
                        and (old[3] is None or view.forward is None or np.linalg.norm(old[3] - view.forward) < .08))):
                continue
            fused = _fuse(body, piece, config)
            if fused is not None:
                del self.previous[key]
                yield body, piece, fused
