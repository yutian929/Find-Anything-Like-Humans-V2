"""Use independent geometry to review repeated groups and isolated depth islands."""

from collections import Counter

import numpy as np

from .cleared_strip import _stationary
from .observed_geometry import _fit_box, _free_space, _subset
from .refresh import corroborated_rows
from .shape import axes, footprint_yaw


STRUCTURE_REASON = "overlapping_structure"


def _upright_parts(tracks):
    """Find a tall body ending on a separately measured compact base."""
    bodies, bases = [], []
    for t in tracks:
        if (t.global_id is None or t.hits < 6 or t.box.partial or t.semantic_feature is None
                or t.surface.measured_count < 160 or t.surface.measured_fraction < .7
                or t.box_review_reason not in (None, STRUCTURE_REASON) or t.negative_hits
                or not _stationary(t) or t.last_view is None or t.last_view.observer is None):
            continue
        x, y, z = t.box.size
        if z >= max(1., 1.6 * max(x, y)) and min(x, y) >= .18:
            bodies.append(t)
        elif .12 <= z <= .55 and min(x, y) >= .14 and max(x, y) <= .75:
            bases.append(t)
    return bodies, bases


def _stacks(bodies, bases):
    for body in bodies:
        foot = body.box.center[2] - .5 * body.box.size[2]
        for base in bases:
            if (body.label == base.label or abs(foot - base.box.center[2] - .5 * base.box.size[2]) > .14
                    or max(body.first_seen_ns, base.first_seen_ns) > min(body.last_seen_ns, base.last_seen_ns)
                    or np.linalg.norm(body.box.center[:2] - base.box.center[:2]) > .20
                    or np.linalg.norm(body.last_view.observer - base.last_view.observer) > .65):
                continue
            yield body, base


def _peer(far, near, separate):
    """The farther identity must have been seen both before and after the close pass."""
    if (far.label != near.label or far.first_seen_ns >= near.first_seen_ns
            or far.last_seen_ns <= near.last_seen_ns or separate(far, near)
            or far.semantic_feature.shape != near.semantic_feature.shape
            or not far.semantic_feature @ near.semantic_feature >= .88
            or abs(far.box.center[2] - near.box.center[2]) > .16
            or min(far.box.diagonal, near.box.diagonal) < .65 * max(far.box.diagonal, near.box.diagonal)):
        return False
    a = far.last_view.observer - far.box.center
    b = near.last_view.observer - near.box.center
    long, short = np.linalg.norm(a), np.linalg.norm(b)
    return long > max(4., 1.6 * short) and a @ b > .85 * long * short


def _aligned(target, source, shift):
    """Bound the cost with deterministic samples from the voxel-sorted clouds."""
    tree = target.surface.measured_tree
    xyz = source.surface.measured_xyz
    sample = xyz[::max(1, len(xyz) // 96)]
    after = tree.query(sample + shift, distance_upper_bound=.085)[0]
    coverage = np.isfinite(after).mean()
    if coverage < .60:
        return False
    before = tree.query(sample, distance_upper_bound=.085)[0]
    return coverage - np.isfinite(before).mean() > .25


def _shared_range(body, base):
    # Reference poses are bucketed by azimuth, elevation, heading and
    # twice the log2 of range. Elevation differs between the two parts.
    distance = np.linalg.norm(base.last_view.observer - base.box.center)
    bucket = round(2 * np.log2(max(.05, distance)))
    def poses(track):
        return Counter((az, heading) for az, _, heading, depth, quality in track.reference_views
                       if quality and depth == bucket and az >= 0)
    return sum((poses(body) & poses(base)).values()) >= 2


def _same_support(body, far, near):
    """The base alone split. Infer its offset independently at the body's foot."""
    if (body.label == far.label or body.first_seen_ns > far.first_seen_ns
            or body.last_seen_ns < far.last_seen_ns or body.last_view.observation.box.partial
            or np.linalg.norm(body.last_view.observer - far.last_view.observer) > .60
            or np.linalg.norm(body.box.center[:2] - near.box.center[:2]) > .25):
        return False
    bottom = body.box.center[2] - .5 * body.box.size[2]
    if (abs(bottom - near.box.center[2] - .5 * near.box.size[2]) > .12
            or not _shared_range(body, far) or not _shared_range(body, near)):
        return False
    limit = bottom + min(.22, .12 * body.box.size[2])
    old, current = body.surface.measured_xyz, body.last_view.surface.measured_xyz
    old = old[old[:, 2] <= limit]
    current = current[current[:, 2] <= limit]
    if len(old) < 40 or len(current) < 20:
        return False
    start, end = np.median(old, axis=0), np.median(current, axis=0)
    delta = end - start
    if (np.linalg.norm(start[:2] - near.box.center[:2]) >= .20
            or np.linalg.norm(end[:2] - far.box.center[:2]) >= .20
            or np.linalg.norm(delta[:2]) <= .16):
        return False
    if (np.linalg.norm(delta - (far.box.center - near.box.center)) < .14
            and _aligned(far, near, delta) and _aligned(near, far, -delta)):
        return True
    # Fused extents can contain a radial tail at long range. A second
    # estimate from individual measured views must agree with the motion
    # of the foot and align both the individual and accumulated surfaces.
    a, b = far.last_view, near.last_view
    if (a.observation.box.partial or b.observation.box.partial
            or min(a.surface.measured_count, b.surface.measured_count) < 100
            or min(a.surface.measured_fraction, b.surface.measured_fraction) < .8):
        return False
    shift = np.median(a.surface.measured_xyz, axis=0) - np.median(b.surface.measured_xyz, axis=0)
    return (np.linalg.norm(shift - delta) < .11
            and np.linalg.norm(shift - (far.box.center - near.box.center)) < .16
            and _aligned(a, b, shift) and _aligned(b, a, -shift)
            and _aligned(far, near, shift) and _aligned(near, far, -shift))


def _covers_panel(body, strip, separate):
    # The two surfaces must overlap across the narrow patch. Parallel
    # neighbours that merely meet along a seam are not interchangeable.
    a, b = body.box, strip.box
    if (body.label != strip.label or body.last_seen_ns == strip.last_seen_ns
            or max(a.size[:2]) < 2.2 * max(b.size[:2]) or a.size[2] < .9 * b.size[2]
            or body.semantic_feature.shape != strip.semantic_feature.shape
            or not body.semantic_feature @ strip.semantic_feature >= .86 or separate(body, strip)):
        return False
    axis = axes(a.yaw)[:, np.argmax(a.size[:2])]
    other = axes(b.yaw)[:, np.argmax(b.size[:2])]
    normal = np.array([-axis[1], axis[0], 0.])
    if (abs(axis @ other) < .96 or abs((a.center - b.center) @ normal) > .11
            or np.max(np.abs(body.surface.measured_color - strip.surface.measured_color)) > 24):
        return False
    # A partial view can be clipped out of the fused body. Require both a
    # shared patch there and broad coverage by an actual camera observation.
    points = strip.surface.measured_xyz
    points = points[::max(1, len(points) // 128)]
    measured = body.last_view.surface
    distances = measured.measured_tree.query(points, distance_upper_bound=.105)[0]
    if np.isfinite(distances).mean() < .84 or (distances < .07).mean() < .45:
        return False
    shared = body.surface.measured_tree.query(points, distance_upper_bound=.12)[0]
    return np.isfinite(shared).mean() >= .35


def _clipped_panels(tracks, stamp, separate):
    strips, panels = [], []
    for t in tracks:
        if (t.global_id is None or t.box.size[2] < .75 or t.surface.measured_count < 250
                or t.semantic_feature is None or t.state in ("absent", "moving") or t.negative_hits
                or t.last_motion_ns is not None or t.motion_step is not None or t.pending_move is not None
                or t.settling_geometry or t.replacement is not None or t.last_view is None
                or t.box_review_reason not in (None, STRUCTURE_REASON)):
            continue
        width, thickness = max(t.box.size[:2]), min(t.box.size[:2])
        if thickness > .21:
            continue
        if t.box.partial:
            if (width <= .70 and t.state != "present" and stamp - t.last_seen_ns > 1_000_000_000
                    and t.last_view.observation.box.partial and _stationary(t)):
                strips.append(t)
        elif (t.hits >= 8 and width >= .85 and t.last_view.surface.measured_count >= 250
              and max(t.last_view.observation.box.size[:2]) > .65 * width
              and not (t.articulation and (t.articulation.side or t.articulation.angle))):
            panels.append(t)
    return {s.global_id: STRUCTURE_REASON for s in strips
            if sum(_covers_panel(p, s, separate) for p in panels) == 1}


def structural_checks(tracks, stamp, separate):
    """Check for clipped panels and a shared displacement of a body and base.

    Keep all tracking identities intact. A later independent sighting, missing
    support, or incompatible motion restores the distant pair to publication.
    """
    tracks = tuple(tracks)
    suppressed = _clipped_panels(tracks, stamp, separate)
    bodies, bases = _upright_parts(tracks)
    stacks = list(_stacks(bodies, bases))
    copies = []
    for far, foot in stacks:
        for near, base in stacks:
            if far is near or foot is base or not _peer(far, near, separate) or not _peer(foot, base, separate):
                continue
            upper = far.box.center - near.box.center
            lower = foot.box.center - base.box.center
            shift = .5 * (upper + lower)
            if (not .15 < np.linalg.norm(shift[:2]) < .50 or np.linalg.norm(upper - lower) > .24
                    or not _aligned(far, near, shift) or not _aligned(near, far, -shift)
                    or not _aligned(foot, base, shift) or not _aligned(base, foot, -shift)):
                continue
            copies.append((far.global_id, foot.global_id, near.global_id, base.global_id))
    # Multiple plausible bases or bodies invalidate every ambiguous pairing.
    votes = Counter(key for pair in copies for key in pair)
    for pair in copies:
        if all(votes[key] == 1 for key in pair):
            suppressed.update(dict.fromkeys(pair[:2], STRUCTURE_REASON))
    # A single tall track may already span both visits. No constituent of
    # a matched or ambiguous stack can serve as a second registration.
    singles = []
    for far in bases:
        if far.global_id in votes or far.state == "present":
            continue
        for near in bases:
            if (near.global_id in votes or far is near or far.label != near.label
                    or not .18 < np.linalg.norm(far.box.center[:2] - near.box.center[:2]) < .48
                    or not _peer(far, near, separate)):
                continue
            for body in bodies:
                if body.global_id not in votes and _same_support(body, far, near):
                    singles.append((far.global_id, near.global_id, body.global_id))
    counts = Counter(key for match in singles for key in match)
    for match in singles:
        if all(counts[key] == 1 for key in match):
            suppressed[match[0]] = STRUCTURE_REASON
    return suppressed


def structural_refit(track, frame, voxel_m=.025):
    """Remove a small detached cluster only when fresh measured rays pass through it."""
    box = track.box
    if (track.last_seen_ns != frame.stamp_ns or track.hits < 3
            or track.support is not None or track.combined_span is not None
            or box.partial or box.size[2] < .70 or max(box.size[:2]) < .80
            or track.surface.measured_count < 200 or not _stationary(track)
            or track.last_view is None or track.last_view.surface.measured_count < 80):
        return False
    direction = axes(box.yaw)[:, np.argmax(box.size[:2])]
    depth = track.xyz @ direction
    ordered = np.sort(depth)
    gaps = np.diff(ordered)
    cut = int(np.argmax(gaps))
    if gaps[cut] < max(.18, .15 * max(box.size[:2])):
        return False
    island = depth <= ordered[cut]
    if island.sum() > len(depth) // 2:
        island = ~island
    count = int(island.sum())
    if not 4 <= count <= .05 * len(depth):
        return False
    detached = _subset(track.surface, island)
    free = _free_space(detached, track.last_view.surface, frame, measured_only=False)
    clear = len(corroborated_rows(detached, free, frame)) if len(free) else 0
    remove = clear >= .75 * count
    if not remove and (clear < 2 or count > .01 * len(depth)):
        return False
    kept = _subset(track.surface, ~island)
    if not remove:
        # Occlusion can leave too few visible rays for deletion. A sub-percent
        # island detached in BOTH footprint axes may be excluded from the fit
        # only if the new measurements agree with the principal surface.
        normal = np.array([-direction[1], direction[0], 0.])
        x, y = kept.xyz @ normal, detached.xyz @ normal
        if max(x.min() - y.max(), y.min() - x.max()) < .10:
            return False
        latest = track.last_view.surface.measured_xyz
        distances = kept.measured_tree.query(latest, distance_upper_bound=.09)[0]
        if np.isfinite(distances).mean() < .90:
            return False
    fitted = _fit_box(kept, box.yaw, box.partial)
    if fitted.size[2] < .85 * box.size[2]:
        return False
    # The removed island may also have set the old heading. Check the full
    # retained cloud before accepting a tighter orientation from sampled points.
    yaw = footprint_yaw(kept.xyz, fitted, voxel_m)
    if yaw is not None:
        rotated = _fit_box(kept, yaw, box.partial)
        if np.prod(rotated.size[:2]) < .88 * np.prod(fitted.size[:2]):
            fitted = rotated
    if remove:
        track.surface = kept
        track.anchor = fitted
        track.articulation = track.face_checked_anchor = track.recent_support = None
        track.free_cells.clear()
    elif np.prod(fitted.size[:2]) >= .75 * np.prod(box.size[:2]):
        return False
    track.box = fitted
    track.geometry_revision += 1
    track.box_fitted_revision = track.geometry_revision
    track.last_box_refit_ns = frame.stamp_ns
    return True
