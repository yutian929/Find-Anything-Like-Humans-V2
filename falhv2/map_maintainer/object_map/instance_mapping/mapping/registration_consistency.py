"""Check whether a stationary surface can accept measurements in map coordinates."""

import numpy as np

from .observed_geometry import _project


def _sample(surface):
    # Bound work on dense surfaces. Query the full reference even when sampling.
    xyz = surface.measured_xyz
    if len(xyz) <= 192:
        return xyz
    return xyz[np.arange(192) * len(xyz) // 192]


def _coverage(tree, points, radius):
    d = tree.query(points, distance_upper_bound=radius)[0]
    return np.isfinite(d).mean()


def _middle(points):
    """Centre of the robust horizontal extent, independent of fitted box yaw."""
    return np.quantile(points[:, :2], (.025, .975), axis=0).mean(axis=0)


def inconsistent_registration(track, view, voxel):
    """Do not turn an association into a second, displaced surface.

    A partial observation can explain only part of the model, or the model
    can explain a subset of a more complete view. Either direction suffices.
    When neither does, compare the nominal fit to a translation hypothesis.
    Translation is a *veto*, never a correction inferred from a single object.
    """
    old, new = track.surface, view.surface
    if (not track.has_established_extent or track.anchor.partial or track.hits < 6
            or track.settling_geometry or track.pending_move is not None
            or track.support is not None or track.articulation is not None
            or min(old.measured_count, new.measured_count) < 24):
        return False
    radius = np.clip(2.25 * voxel, .045, .065)
    if not track.registration_pending:
        # Recheck continuity after a change in viewpoint. Successive views
        # from the same pose are not independent evidence of displacement.
        # Do not freeze a noisy or incomplete model on a closer approach.
        previous = track.last_view
        if (previous is None or previous.observer is None or view.observer is None
                or np.linalg.norm(view.observer - previous.observer) < .60
                or previous.surface.measured_count < 24
                or _coverage(old.measured_tree, _sample(previous.surface), radius) < .85):
            return False
    observed = _sample(new)
    forward = _coverage(old.measured_tree, observed, radius)
    if forward >= .70:
        return False
    known = _sample(old)
    reverse = _coverage(new.measured_tree, known, radius)
    if reverse >= .60:
        return False
    # During a conflict require a positive fit to the stable surface.
    # Matching the preceding displaced view only confirms continuity.
    # Little support on either side of a previously reliable surface
    # leaves no stationary core from which to extend the model.
    if track.registration_pending or max(forward, reverse) < .40:
        return True

    # Compare robust horizontal extents, not centroids. Sampling density
    # varies with viewpoint and occlusion. Do not move points vertically.
    offset = np.r_[_middle(observed) - _middle(known), 0.]
    if not 1.3 * radius < np.linalg.norm(offset) <= .45:
        return False
    fit = _coverage(old.measured_tree, observed - offset, radius)
    return (fit >= .60 and fit - forward >= .20
            and _coverage(new.measured_tree, known + offset, radius) >= reverse + .08)


def local_reference(track, view, frame, radius):
    """Recover short-term continuity inside a disputed registration.

    Score only an independently measured, similar silhouette in the next
    view. It can carry an identity, but is never the map reference.
    """
    prev, now = track.last_view, view
    if (track.anchor is None or prev is None or frame is None or track.state not in ('present', 'unknown')
            or not 0 < frame.stamp_ns - track.last_seen_ns <= 4_000_000_000
            or track.motion_step is not None or track.pending_move is not None
            or prev.observation.box.partial or now.observation.box.partial
            or min(prev.surface.measured_count, now.surface.measured_count) < 24
            or min(prev.surface.measured_fraction, now.surface.measured_fraction) < .75
            or prev.feature is None or now.feature is None or prev.feature.shape != now.feature.shape
            or prev.feature @ now.feature < .78
            or not .70 < now.observation.box.diagonal / track.anchor.diagonal < 1.30):
        return None
    p, q = prev.surface, now.surface
    first = _coverage(p.measured_tree, _sample(q), radius)
    second = _coverage(q.measured_tree, _sample(p), radius)
    # A skipped view can leave a strong match in the last local frame.
    # Require agreement in both directions and an intact silhouette if
    # recovering from a gap. A weaker match needs direct mask confirmation.
    if min(first, second) < .40:
        return None
    stale = track.state != 'present' or frame.stamp_ns - track.last_seen_ns > 2_000_000_000
    if stale and (min(first, second) < .65 or prev.feature @ now.feature < .84
                  or np.linalg.norm(prev.observer - now.observer) > .40):
        return None
    projection = _project(p, frame)
    cells = projection.cells
    if len(cells) < 24 or now.cell_support[cells].mean() < .70:
        return None
    if stale or max(first, second) < .75:
        mask = now.observation.mask_cells
        if mask is None or mask[cells].mean() < .80 or prev.feature @ now.feature < .82:
            return None
    return projection


def coarser_repeat(track, view):
    """A distant look along a known ray should not thicken a compact model.

    Depth uncertainty grows with range. Only defer an update when the
    horizontal and vertical silhouette are already covered and several
    substantially closer views from this direction are available.
    """
    old, new = track.surface, view.surface
    if (track.global_id is None or track.anchor.partial or track.hits < 8
            or track.settling_geometry or track.pending_move or track.last_motion_ns is not None
            or track.motion_step is not None or track.articulation is not None or track.support is not None
            or track.box.size.max() > .40 or view.observation.box.partial or view.observer is None
            or track.box.size.min() < .045
            or old.measured_count < 40 or old.measured_fraction < .8 or new.measured_count < 12):
        return False
    box = view.observation.box
    ray = box.center - view.observer
    distance = np.linalg.norm(ray)
    if distance < 1. or np.linalg.norm(ray[:2]) < .2:
        return False
    step = np.pi / 12
    azimuth = round(np.arctan2(ray[1], ray[0]) / step) % 24
    elevation = round(np.arctan2(ray[2], np.linalg.norm(ray[:2])) / step)
    close = sum(az >= 0 and score > 0 and min(abs(az - azimuth), 24 - abs(az - azimuth)) <= 1
                and abs(el - elevation) <= 1 and distance > 1.30 * 2**(.5 * radius)
                for az, el, _, radius, score in track.reference_views)
    if close < 3 or _coverage(old.measured_tree, _sample(new), .035) >= .90:
        return False
    side = np.array([-ray[1], ray[0], 0.]) / np.linalg.norm(ray[:2])
    basis = np.column_stack((side, [0., 0., 1.]))
    def spans(points):
        return np.ptp(np.quantile(points @ basis, [.025, .975], axis=0), axis=0)
    return (np.all(spans(new.measured_xyz) <= spans(old.measured_xyz) + .025)
            and np.linalg.norm(box.center - track.box.center) < min(.12, .4 * track.box.diagonal))


def _handover(prior, current, frame):
    """Measure a shared patch immediately across a track switch.

    The entire comparison takes place in the two last views. A displaced
    model's world-space bounds are deliberately excluded from the fit.
    """
    a, b = prior.last_view, current.last_view
    if (not 0 < current.last_seen_ns - prior.last_seen_ns < 5_000_000_000
            or a is None or b is None or a.observer is None or b.observer is None
            or np.linalg.norm(a.observer - b.observer) > .85
            or a.feature is None or b.feature is None or a.feature.shape != b.feature.shape
            or a.observation.box.partial or b.observation.box.partial
            or b.observation.mask_cells is None or min(a.surface.measured_count, b.surface.measured_count) < 80
            or min(a.surface.measured_fraction, b.surface.measured_fraction) < .75):
        return False
    similarity = a.feature @ b.feature
    if similarity < .78:
        return False
    projected = _project(a.surface, frame)
    if len(projected.cells) < .60 * a.surface.measured_count:
        return False
    mask = b.observation.mask_cells[projected.cells]
    if mask.mean() < .65 or b.cell_support[projected.cells].mean() < .60:
        return False
    # Neither an edge contact nor a tiny detail on a broad mask suffices.
    p, q = a.surface, b.surface
    x, y = _sample(p), _sample(q)
    first = _coverage(q.measured_tree, x, .085)
    second = _coverage(p.measured_tree, y, .085)
    if min(first, second) > .45 and max(first, second) > .70 and mask.mean() >= .85:
        return True
    if similarity < .88 or min(first, second) < .12:
        return False
    # A jump in the camera pose can shift the whole patch. Even then
    # demand mutual 3-D support after the same bounded offset.
    if first >= .50 and second >= .30:
        return True
    delta = np.r_[_middle(q.measured_xyz) - _middle(p.measured_xyz), 0.]
    if np.linalg.norm(delta) > .55:
        return False
    return (_coverage(q.measured_tree, x + delta, .085) >= .50
            and _coverage(p.measured_tree, y - delta, .085) >= .30)


class DisputedViews:
    """Keep track of a short-lived local ID split during a registration conflict.

    Only suppress the extra publication after re-acquiring the stable model.
    A later independent observation immediately revokes the decision.
    """
    def __init__(self):
        self.evidence = {}

    def review(self, tracks, frame, separate, withheld):
        from .cleared_strip import _stationary
        from .publication import FRAGMENT_REASON

        now = frame.stamp_ns
        # A tentative motion or hinge proposal suspends the decision. Only
        # confirmed motion, a new identity, or contrary evidence erases it.
        known = {t.local_track_id: t for t in tracks if t.global_id and t.hits >= 3
                 and not t.resume_pending and t.support is None and t.last_motion_ns is None
                 and t.state not in ("absent", "moving") and t.replacement is None
                 and not t.settling_geometry and t.has_established_extent
                 and (t.articulation is None or not t.articulation.verified)}
        live = {i: t for i, t in known.items()
                if _stationary(t) and t.box_review_reason in (None, FRAGMENT_REASON)}
        for body in live.values():
            if not body.registration_pending:
                continue
            for piece in live.values():
                if (piece is body or piece.registration_pending or body.first_seen_ns >= piece.first_seen_ns
                        or body.hits < 1.5 * piece.hits or min(piece.box.size) < .10
                        or piece.box.diagonal < .50 * body.box.diagonal
                        or piece.box.diagonal > 1.25 * body.box.diagonal
                        or np.linalg.norm(piece.box.center - body.box.center) > .50 * body.box.diagonal
                        or max(body.last_seen_ns, piece.last_seen_ns) != now
                        or min(body.last_seen_ns, piece.last_seen_ns) == now or separate(body, piece)):
                    continue
                prior, current = sorted((body, piece), key=lambda t: t.last_seen_ns)
                if not _handover(prior, current, frame):
                    continue
                key = (body.local_track_id, piece.local_track_id)
                self.evidence[key] = (piece.last_seen_ns, current is body)

        owners = {}
        for key, (last, returned) in list(self.evidence.items()):
            body, piece = (known.get(i) for i in key)
            if (body is None or piece is None or separate(body, piece)
                    or (returned and last != piece.last_seen_ns)
                    or (not returned and piece.last_seen_ns - last > 12_000_000_000)):
                del self.evidence[key]
                continue
            if (key[0] not in live or key[1] not in live or body.registration_pending
                    or body.last_seen_ns <= piece.last_seen_ns):
                continue
            if (body.global_id in withheld or piece.state == "present" or body.hits < 2 * piece.hits
                    or piece.last_seen_ns - piece.first_seen_ns > 15_000_000_000
                    or piece.negative_hits or body.negative_hits):
                continue
            self.evidence[key] = (piece.last_seen_ns, True)
            owners.setdefault(piece.global_id, []).append(body)
        for gid, candidates in owners.items():
            if len(candidates) == 1:
                withheld.setdefault(gid, FRAGMENT_REASON)
