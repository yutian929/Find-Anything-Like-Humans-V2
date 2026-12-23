"""Withhold stale published surfaces after seeing empty space in two views."""

import numpy as np

from .cleared_strip import _stationary


EMPTY_REASON = "vacant_projection"


def empty_projection(track, frame):
    """Check a padded footprint against the nearest valid raw depth.

    Do not infer vacancy from a few isolated rays, a depth hole in the
    centre, a partial view or a region occupied by a person.
    """
    camera = frame.T_map_camera
    xyz = (track.surface.measured_xyz - camera[:3, 3]) @ camera[:3, :3]
    z = xyz[:, 2]
    if not len(z) or z.min() < .25 or z.max() > 3.:
        return False
    pixels = (xyz @ frame.K[:2].T) / z[:, None]
    low, high = pixels.min(0), pixels.max(0)
    padding = np.ceil(.05 * np.diag(frame.K)[:2] / z.min()).astype(int)
    x, y = np.floor(low).astype(int) - padding
    r, b = np.ceil(high).astype(int) + padding + 1
    h, w = frame.raw_depth.shape
    if x < 0 or y < 0 or r > w or b > h:
        return False
    if frame.person_mask is not None and frame.person_mask[y:b, x:r].any():
        return False
    raw = frame.raw_depth[y:b, x:r]
    valid = (raw > .10) & np.isfinite(raw)
    if valid.mean() < .85 or np.any(valid & (raw < z.max() + .25)):
        return False
    u, v = np.rint(pixels).astype(int).T
    return bool(valid[v-y, u-x].mean() >= .70)


def review_empty_regions(tracks, current, previous, withheld):
    for track in tracks:
        key = track.global_id
        if (key is None or track.state == "absent" or track.last_seen_ns >= current.stamp_ns
                or not _stationary(track) or track.support is not None):
            continue
        if track.box_review_reason == EMPTY_REASON:
            # A new measurement of the old surface also reverses the veto
            # when no new mask has been associated yet.
            # Sparse objects may never reach the usual minimum sample
            # count. The presence test already excluded people and repairs.
            same = track.presence.get("same", 0)
            confirmed = same >= max(4, .80 * track.surface.measured_count)
            if track.presence.get("evidence") != "surface_depth_agrees" and not confirmed:
                withheld.setdefault(key, EMPTY_REASON)
            continue
        if (previous is None or track.last_seen_ns >= previous.stamp_ns
                or key in withheld or track.state in ("out_of_view", "occluded", "present")
                or track.box_review_reason is not None or track.box.partial
                or track.surface.measured_count < 4 or track.surface.measured_fraction < .8
                or not 150_000_000 <= current.stamp_ns - previous.stamp_ns <= 2_000_000_000):
            continue
        a, b = previous.T_map_camera, current.T_map_camera
        if a[:3, 2] @ b[:3, 2] > .99 and np.linalg.norm(a[:3, 3] - b[:3, 3]) < .10:
            continue
        if empty_projection(track, current) and empty_projection(track, previous):
            withheld[key] = EMPTY_REASON


DEPARTED_REASON = "cleared_body_and_detail"


def _appearance(track, frame):
    """Count independent sensor rays, ignoring repaired pixels and people."""
    from .observed_geometry import _project
    p = _project(track.surface, frame)
    raw = frame.raw_depth.ravel()[p.pixels]
    valid = p.measured & (raw > .1) & np.isfinite(raw)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask.ravel()[p.pixels].astype(bool)
    if valid.sum() < max(32, .60 * track.surface.measured_count, .85 * len(raw)):
        return None
    delta = (raw - p.depth)[valid]
    retained = None
    if getattr(frame, "rgb", None) is not None:
        colors = frame.rgb.reshape(-1, 3)[p.pixels[valid]].astype(float)
        same = np.max(np.abs(track.colors[p.rows[valid]] - colors), axis=1) <= 35
        retained = np.mean((np.abs(delta) <= .045) & same)
    return np.mean(delta > .075), np.mean(delta < -.075), retained


def _cleared(track, current, previous, fraction):
    a = _appearance(track, current)
    if a is None or a[2] is None or a[2] > .08 or a[0] < fraction or a[1] > .22:
        return False
    b = _appearance(track, previous)
    return b is not None and b[0] >= fraction and b[1] <= .22


def review_departures(tracks, current, previous, nested, withheld):
    """A support behind a removed object can still agree with part of the old depth.

    Require simultaneous loss of both an established interior detail and
    its host, and a unique, visually similar arrival at a different place.
    These are publication votes only, never an identity transfer.
    """
    for tr in tracks:
        if (tr.box_review_reason != DEPARTED_REASON or tr.last_seen_ns >= current.stamp_ns
                or not _stationary(tr) or tr.global_id is None):
            continue
        evidence = None if tr.state == "out_of_view" else _appearance(tr, current)
        if evidence is None or evidence[2] is None or evidence[2] < .35:
            withheld.setdefault(tr.global_id, DEPARTED_REASON)
    if (previous is None or getattr(current, "rgb", None) is None or not nested.votes
            or not 150_000_000 <= current.stamp_ns - previous.stamp_ns <= 2_000_000_000
            or np.linalg.norm(current.T_map_camera[:3, 3] - previous.T_map_camera[:3, 3]) < .10):
        return
    lookup = {tr.local_track_id: tr for tr in tracks if tr.global_id is not None}
    arrivals = [t for t in lookup.values() if t.last_seen_ns == current.stamp_ns
                and t.hits >= 4 and not t.box.partial and t.semantic_feature is not None
                and t.global_id not in withheld and t.state == "present"]
    if not arrivals:
        return
    for (small, large), (count, _) in nested.votes.items():
        if count < 8 or small not in lookup or large not in lookup:
            continue
        part, body = lookup[small], lookup[large]
        if (body.last_seen_ns != part.last_seen_ns or body.last_seen_ns >= previous.stamp_ns
                or any(t.state != "unknown" or not _stationary(t) or t.support is not None
                       or t.box.partial or t.surface.measured_fraction < .8 for t in (part, body))
                or body.box_review_reason is not None or body.global_id in withheld
                or not nested.explains(part, body)):
            continue
        matches = [t for t in arrivals if t.first_seen_ns > body.last_seen_ns and t.label == body.label
                   and t.semantic_feature.shape == body.semantic_feature.shape
                   and t.semantic_feature @ body.semantic_feature >= .89
                   and np.linalg.norm(t.box.center - body.box.center) > body.box.diagonal
                   and .6 <= t.box.diagonal / body.box.diagonal <= 1.4]
        if (len(matches) == 1 and _cleared(part, current, previous, .60)
                and _cleared(body, current, previous, .30)):
            withheld[body.global_id] = withheld[part.global_id] = DEPARTED_REASON
