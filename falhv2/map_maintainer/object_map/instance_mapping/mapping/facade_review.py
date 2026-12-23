"""Recover an upright front split by an occluder across successive views."""

import numpy as np

from .observed_geometry import _fit_box
from .shape import axes
from .surface_fusion import _merge_surface


FRONT_REASON = "covered_front"


def _front(t):
    if (t.global_id is None or t.state in ("absent", "moving") or t.negative_hits
            or t.hits < 6 or t.box.partial or t.last_view is None or t.support is not None
            or t.last_motion_ns is not None or t.pending_move is not None or t.motion_step is not None
            or t.settling_geometry or t.replacement is not None or t.combined_span is not None
            or t.semantic_feature is None or t.surface.measured_count < 300
            or t.surface.measured_fraction < .8 or t.last_view.surface.measured_count < 60):
        return False
    # Even a stationary front can have an automatic hinge hypothesis. Never
    # pool tracks or discard their motion history to resolve a split mask.
    h = t.articulation
    return (not (h and (h.side or h.angle or (h.pending is not None and h.pending.side)))
            and t.box.size[2] >= .45 and min(t.box.size[:2]) <= .25)


def _related(body, patch, separate):
    a, b = body.box, patch.box
    width, extent = max(a.size[:2]), max(b.size[:2])
    if (extent > .66 * width or abs(a.center[2] - b.center[2]) > .12
            or abs(a.size[2] - b.size[2]) > .18 or body.last_seen_ns == patch.last_seen_ns
            or min(body.last_seen_ns, patch.last_seen_ns) < max(body.first_seen_ns, patch.first_seen_ns)
            or patch.labels[body.label] < 2 or body.semantic_feature.shape != patch.semantic_feature.shape
            or not body.semantic_feature @ patch.semantic_feature >= .90 or separate(body, patch)):
        return False
    axis = axes(a.yaw)[:, np.argmax(a.size[:2])]
    if abs(axis @ axes(b.yaw)[:, np.argmax(b.size[:2])]) < .94:
        return False
    delta = b.center - a.center
    return (abs(axis @ delta) < .5 * width + .32
            and abs(axis[0] * delta[1] - axis[1] * delta[0]) < .24)


def _bridge(body, patch, config):
    """A recent partial observation must continuously span both measured ends."""
    v = patch.last_view.surface
    w = body.last_view.surface
    if (patch.last_seen_ns - body.last_seen_ns > 3_000_000_000
            or not patch.last_view.observation.box.partial or (body.articulation and body.articulation.verified)
            or not body.last_view.observation.box.partial or min(v.measured_count, w.measured_count) < 200
            or min(v.measured_fraction, w.measured_fraction) < .80
            or max(patch.box.size[:2]) > .36 * max(body.box.size[:2])):
        return None
    xyz = v.measured_xyz
    _, basis = np.linalg.eigh(np.cov(xyz[:, :2].T))
    axis = basis[:, 1]
    along = xyz[:, :2] @ axis
    if (np.ptp(along) < max(.50, 1.8 * max(patch.box.size[:2]))
            or np.max(np.diff(np.sort(along))) > .065
            or np.ptp(np.quantile(xyz[:, :2] @ basis[:, 0], [.02, .98])) > .11):
        return None
    # The preceding independent mask has to cross into the new one, too.
    overlap = w.measured_tree.query(xyz, distance_upper_bound=.10)[0] < .10
    end = patch.surface.measured_tree.query(xyz, distance_upper_bound=.065)[0] < .065
    near = body.surface.measured_tree.query(xyz, distance_upper_bound=.11)[0] < .11
    if (overlap.mean() < .6 or end.mean() < .18 or near.mean() < .12
            or np.ptp(along[overlap]) < .55 * np.ptp(along)
            or min(np.ptp(xyz[near, 2]), np.ptp(xyz[end, 2])) < .18
            or abs(along[end].mean() - along[near].mean()) < .45 * np.ptp(along)):
        return None
    # Admit only measured pixels from this single bridging mask. Do not fuse
    # an adjacent door's historical points or transfer its ID/hinge state.
    combined = _merge_surface(body.surface, v, v.measured, config)
    box = _fit_box(combined, np.arctan2(axis[1], axis[0]), False)
    width = max(body.box.size[:2])
    if width + .08 < box.size[0] <= 1.35 * width and box.size[1] <= .25:
        return combined, box


def _covered(body, patch):
    # Require a shared area, not just a line of contact. The latest partial
    # mask must still be explained when the small track is seen again.
    a, b = body.box, patch.box
    axis = axes(a.yaw)[:, np.argmax(a.size[:2])]
    if abs((b.center - a.center) @ axis) + .5 * max(b.size[:2]) > .5 * max(a.size[:2]) + .12:
        return False
    xyz = patch.surface.measured_xyz
    xyz = xyz[::max(1, len(xyz) // 200)]
    tree = body.surface.measured_tree
    d = tree.query(xyz, distance_upper_bound=.10)[0]
    common = xyz[d < .07]
    if (len(common) < .50 * len(xyz) or np.ptp(common[:, 2]) < .40 * b.size[2]
            or np.ptp(common @ axis) < .60 * max(b.size[:2])):
        return False
    latest = patch.last_view.surface.measured_xyz
    dist = tree.query(latest[::max(1, len(latest) // 96)], distance_upper_bound=.12)[0]
    return ((np.isfinite(d).mean() >= .88 and (dist < .10).mean() >= .65)
            or (np.isfinite(d).mean() >= .92 and (dist < .05).mean() >= .25
                and np.isfinite(dist).mean() >= .75)
            or (np.isfinite(d).mean() >= .60 and (dist < .045).mean() >= .92
                and max(patch.last_view.observation.box.size[:2]) >= 2 * max(b.size[:2])))


def review_fronts(tracks, stamp, separate, config, withheld, result):
    fronts = [t for t in tracks if t.global_id not in withheld and _front(t)]
    bodies = [t for t in fronts if max(t.box.size[:2]) >= .85 and t.hits >= 8 and not t.box_review_reason]
    # Consider possible parents before smaller fragments. A withheld parent
    # must not suppress a second, independent track via a chain of matches.
    for patch in sorted(fronts, key=lambda t: (-max(t.box.size[:2]), t.global_id)):
        if (patch.box_review_reason not in (None, FRONT_REASON)
                or not patch.last_view.observation.box.partial or min(patch.box.size[:2]) > .16):
            continue
        matches = [b for b in bodies if b.global_id not in withheld and _related(b, patch, separate)]
        if len(matches) != 1:
            continue
        body = matches[0]
        if patch.last_seen_ns == stamp and body.last_seen_ns < stamp:
            extended = _bridge(body, patch, config)
            if extended is not None:
                body.surface, body.box = extended
                body.anchor = body.box
                body.articulation = body.face_checked_anchor = body.recent_support = None
                body.free_cells.clear()
                body.geometry_revision += 1
                body.box_fitted_revision = body.geometry_revision
                body.last_box_refit_ns = stamp
                result.changed_tracks.add(body.local_track_id)
                result.events.append(dict(type="front_extended", track=body.key, source=patch.key))
        if _covered(body, patch):
            withheld[patch.global_id] = FRONT_REASON


def stationary_front_fit(track):
    """Refit a closed front whose initial viewing angle inflated its thickness.

    The hinge origin, depth reference and association anchor are kept in their
    original frame. Only tighten the envelope of the actual measured surface.
    """
    box, hinge = track.box, track.articulation
    if (hinge is None or not hinge.verified or box.size[2] < .80
            or min(box.size[:2]) < .18 or max(box.size[:2]) < .68
            or track.surface.measured_count < 512 or track.last_motion_ns is not None
            or track.last_view is None or track.last_view.surface.measured_count < 160
            or hinge.side or hinge.angle or (hinge.pending is not None and hinge.pending.side)
            or track.support is not None or track.settling_geometry or box.partial
            or track.pending_move is not None or track.replacement is not None
            or track.surface.measured_fraction < .85 or track.motion_step is not None):
        return None
    points = track.surface.measured_xyz
    _, basis = np.linalg.eigh(np.cov(points[:, :2].T))
    axis = basis[:, 1]
    if abs(hinge.face.tangent[:2] @ axis) < .94:
        return None
    # Check two independent horizontal bands and current measurements. A
    # large side return or a second depth layer must retain its actual depth.
    for band in (points[points[:, 2] < box.center[2]], points[points[:, 2] >= box.center[2]],
                 track.last_view.surface.measured_xyz):
        if len(band) < 100:
            return None
        span = np.ptp(np.quantile(band[:, :2] @ basis, [.02, .98], axis=0), axis=0)
        if span[0] > .16 or span[1] < .40 * max(box.size[:2]):
            return None
    fitted = _fit_box(track.surface, np.arctan2(axis[1], axis[0]), False)
    if (fitted.size[1] < .68 * min(box.size[:2]) and fitted.size[1] < .17
            and fitted.size[0] >= .90 * max(box.size[:2])
            and fitted.size[2] >= .90 * box.size[2]):
        return fitted
    return None
