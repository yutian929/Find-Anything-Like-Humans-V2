"""Reversible exclusions from the published map, leaving tracker identities intact."""

import numpy as np

from .observed_geometry import matches_measured_patch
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


def _motion_evidence(track, cutoff):
    # Flat surfaces receive a provisional hinge model automatically.
    # Only independent motion evidence protects a panel from suppression.
    motion = track.articulation
    if track.state == "moving":
        return True
    if motion is None:
        return False
    # Leaving the field of view stops updates, so a pending reading can
    # outlive the interval in which another frame could corroborate it.
    fresh = motion.pending is not None and motion.pending_ns >= cutoff
    return motion.verified or motion.side != 0 or motion.angle != 0 or fresh


def _covered_fragment(old, current, cutoff):
    """Recheck short-lived pieces when a later, complete view has filled the map."""
    a, b = old.surface, current.surface
    # A clipped sliver may persist for many frames at a stationary camera.
    # Demand higher coverage and a substantial later view in that case.
    persistent = old.hits > 12
    required_hits = max(20, .75 * old.hits) if persistent else max(15, 3 * old.hits)
    if (current.last_seen_ns <= old.last_seen_ns or current.hits < required_hits
            or current.box.partial or _motion_evidence(current, cutoff)
            or a.measured_count > .40 * b.measured_count
            or np.any(a.lower > b.upper + .05) or np.any(b.lower > a.upper + .05)):
        return False
    return matches_measured_patch(b, a, radius=.05, min_overlap=.90 if persistent else .85)


def publication_checks(tracks, stamp, *, check_panels=True, motion_gap_s=1.8):
    """Check both the accumulated cloud and the latest single-view footprint."""
    cutoff = stamp - int(motion_gap_s * 1e9)
    blocked = {}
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
        if check_panels and _panel(track):
            panels.append(track)
        if check_panels and track.box.diagonal >= .20 and track.surface.measured_count >= 20:
            groups.setdefault(getattr(track, "label", ""), []).append(track)
    # A partial observation can be confirmed before its parent is visible
    # again. Withhold only unambiguous copies; keep the ID for later recovery.
    for label, group in groups.items():
        if not label or len(group) < 2:
            continue
        for old in group:
            if ((old.hits > 12 and not old.box.partial) or old.state == "present" or _motion_evidence(old, cutoff)
                    or old.global_id in blocked or stamp - old.last_seen_ns < 1_000_000_000):
                continue
            if sum(_covered_fragment(old, t, cutoff) for t in group
                   if t.global_id not in blocked and not t.box_review_reason) == 1:
                blocked[old.global_id] = FRAGMENT_REASON
    # Only suppress an old, unconfirmed copy against a better supported panel.
    # Never merge IDs, transfer features, or lock out a later independent sighting.
    for old in panels:
        held = old.box_review_reason == PANEL_REASON
        if ((old.state != "unknown" and not held) or old.state == "present"
                or stamp - old.last_seen_ns < 2_000_000_000):
            continue
        for current in panels:
            if ((current.state == "present" or held)
                    and current.last_seen_ns > old.last_seen_ns and _same_panel(old, current)):
                blocked[old.global_id] = PANEL_REASON
                break
    return blocked
