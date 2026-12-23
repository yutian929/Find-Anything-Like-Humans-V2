"""Recover small disjoint fragments after revisiting a group from the other side."""

import numpy as np

from .observed_geometry import _box_support, _fit_box, _translated
from .surface_fusion import _merge_surface


def _fixed(t, min_points=16):
    return (t.global_id is not None and t.semantic_feature is not None and not t.box_review_reason
            and t.state != "moving" and t.last_motion_ns is None and t.replacement is None
            and t.motion_step is None and t.pending_move is None and t.articulation is None
            and not t.settling_geometry and t.surface.measured_count >= min_points
            and t.surface.measured_fraction >= .75 and t.last_view.observer is not None)


def _counterpart(parent, part, separate):
    # The first track must bracket the *whole* excursion. A persisting
    # neighbour, or a pair seen independently, is not registration evidence.
    if (parent.first_seen_ns >= part.first_seen_ns or parent.last_seen_ns <= part.last_seen_ns
            or parent.hits < 2 * part.hits or separate(parent, part)
            or parent.semantic_feature.shape != part.semantic_feature.shape
            or (parent.label not in part.labels and part.label not in parent.labels)
            or not parent.semantic_feature @ part.semantic_feature >= .83):
        return False
    u = parent.last_view.observer[:2] - parent.box.center[:2]
    v = part.last_view.observer[:2] - parent.box.center[:2]
    return np.linalg.norm(u - v) > .8 and u @ v < .25 * np.linalg.norm(u) * np.linalg.norm(v)


def _landmark(target, source):
    """A compact, similar object provides a bounded translation, never a yaw."""
    a, b = target.box, source.box
    delta = a.center - b.center
    if (a.partial or b.partial or source.labels[target.label] < 2
            or abs(delta[2]) > .045 or not .065 < np.linalg.norm(delta[:2]) < .21
            or min(a.size[2], b.size[2]) < .08
            or min(a.diagonal, b.diagonal) < .68 * max(a.diagonal, b.diagonal)
            or np.max(np.abs(target.surface.measured_color - source.surface.measured_color)) > 38):
        return None
    # Opposing visible skins can bias centre estimates by a voxel. Allow
    # a small reduction towards zero, never fit a free shift to the fragment.
    delta[2] = 0.
    step = delta * (.03 / np.linalg.norm(delta))
    for shift in (delta - step, delta):
        old, new = target.surface, source.surface
        if (np.mean(old.measured_tree.query(new.measured_xyz + shift)[0] < .055) >= .78
                and np.mean(new.measured_tree.query(old.measured_xyz - shift)[0] < .055) >= .78):
            return shift
    return None


def _aligned_patch(body, piece, shift):
    """Verify the hypothesis with a different, formerly disjoint surface."""
    a, b = body.surface, piece.surface
    if (piece.box.diagonal > .6 * body.box.diagonal or b.measured_count > .32 * a.measured_count
            or np.max(b.lower + shift - a.upper) > .05 or np.max(a.lower - shift - b.upper) > .05):
        return False
    pts = b.measured_xyz
    before = a.measured_tree.query(pts)[0]
    after = a.measured_tree.query(pts + shift)[0]
    if len(pts) < 16:
        # A sparse edge can only corroborate a second, dense support
        # match below. Every point must agree with the independent shift.
        return (b.measured_fraction >= .9 and np.max(after) < .040
                and np.median(after) < .030 and np.min(before) > .055
                and _box_support(pts + shift, body.box, .045).all())
    return (np.mean(before < .055) < .25 and np.median(after) + .035 < np.median(before)
            and np.mean(after < .065) >= .82 and np.median(after) <= .05
            and _box_support(pts + shift, body.box, .065).mean() >= .90)


def _same_visit(a, b):
    return (max(a.first_seen_ns, b.first_seen_ns) <= min(a.last_seen_ns, b.last_seen_ns)
            and np.linalg.norm(a.last_view.observer - b.last_view.observer) < .85
            and np.linalg.norm(a.box.center - b.box.center) < .85)


def _top_extension(body, piece, shift):
    """Validate the same broad top and an underside within its footprint."""
    a, b = body.surface, piece.surface
    if (min(body.box.size[:2]) < .22 or max(body.box.size[:2]) < .55
            or b.measured_count < 100 or b.measured_count > a.measured_count
            or piece.box.size[2] < .20):
        return False
    z = np.median(a.measured_xyz[:, 2])
    if np.mean(np.abs(a.measured_xyz[:, 2] - z) < .045) < .50:
        return False
    points = b.measured_xyz
    mask = np.abs(points[:, 2] - z) < .055
    top = points[mask]
    if (len(top) < max(60, .25 * len(points)) or np.ptp(top[:, :2], axis=0).min() <= .11
            or len(top) > .55 * a.measured_count or np.mean(points[:, 2] < z - .12) < .15
            or np.mean(points[:, 2] > z + .09) > .035):
        return False
    # A top-only parent has no meaningful lower boundary yet. Bound new
    # geometry laterally and require measurements down the connecting side.
    depth = np.quantile(z - points[:, 2], .98)
    if (depth > max(body.box.size[:2]) or
            np.max(np.diff(np.sort(points[:, 2]))) > .10
            or _box_support(points + shift, body.box, [.07, .07, depth + .12]).mean() < .90):
        return False
    distance, index = a.measured_tree.query(top + shift)
    coverage = np.mean(distance < .055)
    if np.any(shift):
        # A broad, featureless plane cannot constrain a shift by itself.
        # A separate landmark must also bring the patch back over an edge.
        before = a.measured_tree.query(top)[0]
        return (coverage >= .87 and np.mean(distance < .032) >= .55
                and coverage - np.mean(before < .055) > .095)
    # Directly overlapping clipped ends require no pose correction.
    colors = b.colors[b.measured][mask].astype(np.int16)
    return (coverage >= .95 and np.mean(distance < .032) >= .80
            and np.median(np.max(np.abs(colors - a.colors[a.measured][index]), axis=1)) <= 32)


def _direct_ends(current, parts, separate):
    supports = [t for t in current if t.hits >= 20 and t.surface.measured_count >= 400
                and max(t.box.size[:2]) >= .55 and min(t.box.size[:2]) >= .22]
    if not supports:
        return
    for part in parts:
        if not part.box.partial or part.box.size[2] < .20 or part.surface.measured_count < 100:
            continue
        for body in supports:
            if (body.hits < part.hits * 3 or body.last_seen_ns <= part.last_seen_ns
                    or body.labels[part.label] < 2 or part.labels[body.label] < 2
                    or np.linalg.norm(body.box.center - part.box.center) > body.box.diagonal
                    or body.semantic_feature.shape != part.semantic_feature.shape
                    or body.semantic_feature @ part.semantic_feature < .87 or separate(body, part)):
                continue
            if _top_extension(body, part, np.zeros(3)):
                yield body, part, np.zeros(3), True


def _reference(t):
    # A recently cleared landmark can still describe the camera that saw
    # the group. Only *active* pieces are eligible for retirement.
    if t.state != "absent":
        return not t.negative_hits
    return (t.presence.get("evidence") in ("repeated_surface_clearance", "visible_behind")
            and t.presence.get("absence_checks", 0) >= 2)


def registered_fragments(tracks, stamp, separate):
    """Join directly observed support ends or register a group with two landmarks."""
    tracks = list(tracks)
    current = [t for t in tracks if t.hits >= 12 and t.state != "absent"
               and 0 <= stamp - t.last_seen_ns < 2_000_000_000 and not t.negative_hits and _fixed(t)]
    small = [t for t in current if t.box.diagonal <= .36]
    if not current:
        return
    old = [t for t in tracks if 3 <= t.hits <= 12 and stamp - t.last_seen_ns >= 2_000_000_000
           and _fixed(t, min_points=8) and _reference(t)]
    parts = [t for t in old if t.state != "absent"]
    if not parts:
        return
    direct = list(_direct_ends(current, parts, separate))
    matches = []
    for ref in old:
        if not small:
            break
        if (ref.box.diagonal > .36 or ref.hits < 4 or ref.surface.measured_count < 16
                or ref.last_seen_ns - ref.first_seen_ns > 15_000_000_000):
            continue
        anchors = [t for t in small if ref.labels[t.label] >= 2 and _counterpart(t, ref, separate)]
        offsets = [(t, d) for t in anchors if (d := _landmark(t, ref)) is not None]
        if len(offsets) != 1:
            continue
        anchor, shift = offsets[0]
        neighbours = [t for t in old if t is not ref and _same_visit(t, ref)]
        bodies = [t for t in current if t is not anchor and t.box.diagonal > .36
                  and np.linalg.norm(t.box.center - anchor.box.center) < 1.25]
        found = []
        for piece in neighbours:
            # A second detection of the landmark itself is not an
            # independent vote for registration.
            if np.median(ref.surface.measured_tree.query(piece.surface.measured_xyz)[0]) <= .06:
                continue
            peers = [t for t in bodies if _counterpart(t, piece, separate)
                     and _aligned_patch(t, piece, shift)]
            if (len(peers) == 1 and np.linalg.norm(
                    peers[0].box.center - anchor.box.center) > .5 * anchor.box.diagonal):
                found.append((peers[0], piece, shift, False))
        if not found:
            continue
        extensions = []
        for piece in neighbours:
            if piece.state == "absent" or any(piece is p for _, p, _, _ in found):
                continue
            peers = [t for t in bodies if _counterpart(t, piece, separate)
                     and _top_extension(t, piece, shift)]
            if len(peers) == 1:
                if all(peers[0] is not parent for parent, *_ in found):
                    extensions.append((peers[0], piece, shift, True))
        if not extensions and all(item[1].surface.measured_count < 16 for item in found):
            continue
        matches.extend(item for item in found if item[1].state != "absent")
        matches.extend(extensions)
    # Retire at most one piece per body, prioritising a registered end
    # while the two landmarks are still available.
    matches.extend(direct)
    used = set()
    for body, piece, shift, support in sorted(matches, key=lambda m: (not m[2].any(), m[1].global_id)):
        if body.global_id not in used and sum(p is piece for _, p, _, _ in matches) == 1:
            used.add(body.global_id)
            yield body, piece, shift, support


def join_patch(body, piece, shift, support, config):
    surface = _translated(piece.surface, shift)
    padding = [.06, .06, piece.box.size[2] + .10] if support else .055
    admit = surface.measured & _box_support(surface.xyz, body.box, padding)
    if support:
        # Keep new legs below the measured top, not objects standing on it.
        admit &= surface.xyz[:, 2] <= np.median(body.surface.measured_xyz[:, 2]) + .04
    else:
        admit &= body.surface.measured_tree.query(surface.xyz)[0] < .045
    merged = _merge_surface(body.surface, surface, admit, config)
    box = _fit_box(merged, body.box.yaw, body.box.partial) if support else body.box
    return merged, box, body.combined_span
