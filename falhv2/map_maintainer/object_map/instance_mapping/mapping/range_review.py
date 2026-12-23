"""Reversible publication checks for stationary objects split during an approach."""

from collections import Counter

import numpy as np

from .cleared_strip import _stationary
from .publication import FRAGMENT_REASON


def _similar(left, right, minimum):
    return (left is not None and right is not None and left.shape == right.shape
            and left @ right >= minimum)


def _patch(source, target, height=None):
    """Require a distributed measured patch, including close colour-consistent points."""
    plane = height is None
    xyz = source.measured_xyz
    gaps, indices = target.measured_tree.query(xyz, distance_upper_bound=.055)
    near = np.isfinite(gaps)
    count = near.sum()
    minimum = max(32, .35 * len(xyz)) if plane else max(80, .08 * len(xyz))
    if count < minimum or (gaps < .03).sum() < (.25 if plane else .40) * count:
        return False
    points, pairs = xyz[near], indices[near]
    if plane:
        # A seam or contact line is insufficient, even at a clipped edge.
        small, large = np.linalg.eigvalsh(np.cov(points[:, :2].T))
        if small < .018**2 or large < .065**2:
            return False
    elif (np.ptp(points[:, 2]) < .55 * height
          or np.linalg.eigvalsh(np.cov(points.T))[0] < .025**2
          or np.linalg.norm(np.median(target.measured_xyz[pairs] - points, axis=0)) > .015):
        return False

    def chroma(colors):
        return colors / np.maximum(60., colors.sum(axis=1, keepdims=True))

    x = chroma(source.colors[source.measured][near])
    y = chroma(target.colors[target.measured][pairs])
    return np.median(np.max(np.abs(x - y), axis=1)) <= (.04 if plane else .075)


def _common_range(a, b):
    # The reference bank stores azimuth, elevation, heading and range.
    # Require repeated views at the handover distance, not just two
    # appearance descriptors of similar objects at different distances.
    def counts(track):
        return Counter((az, el, radius) for az, el, _, radius, quality in track.reference_views
                       if quality and az >= 0)
    return sum((counts(a) & counts(b)).values()) >= 2


def _approach(far, near):
    """A single close pass bracketed by farther sightings along the same ray."""
    a, b = far.box, near.box
    if (not far.first_seen_ns < near.first_seen_ns < near.last_seen_ns < far.last_seen_ns
            or not .65 * b.diagonal <= a.diagonal <= 1.5 * b.diagonal
            or not _similar(far.semantic_feature, near.semantic_feature, .90)):
        return False
    delta = a.center - b.center
    height = min(a.size[2], b.size[2])
    # Compare the actual vertical intervals. A shorter distant surface can
    # miss the bottom even while sharing most of its height with the close one.
    top = min(a.center[2] + .5 * a.size[2], b.center[2] + .5 * b.size[2])
    bottom = max(a.center[2] - .5 * a.size[2], b.center[2] - .5 * b.size[2])
    if top - bottom < .60 * height or abs(a.size[2] - b.size[2]) > .35 * height:
        return False
    u = far.last_view.observer - b.center
    v = near.last_view.observer - b.center
    first, second = np.linalg.norm(u), np.linalg.norm(v)
    if first < max(4., 1.8 * second) or u @ v < .90 * first * second:
        return False
    axis = u / first
    depth = delta @ axis
    if (depth <= .8 * np.linalg.norm(delta) or depth > .65 * min(a.diagonal, b.diagonal)
            or not _common_range(far, near)):
        return False
    return _patch(far.surface, near.surface, height) and _patch(near.surface, far.surface, height)


def _clipped_plane(body, fragment):
    """Use the last clipped observation to bridge a gap in the accumulated plane."""
    previous, latest = body.last_view, fragment.last_view
    a, b = body.box, fragment.box
    if (not 0 < fragment.first_seen_ns - body.last_seen_ns <= 2_500_000_000
            or not previous.observation.box.partial or not latest.observation.box.partial
            or body.hits < 2 * fragment.hits or max(a.size[2], b.size[2]) > .12
            or min(a.center[2] - previous.observer[2], b.center[2] - latest.observer[2]) < .40
            or abs(a.center[2] - b.center[2]) > .06
            or np.linalg.norm(previous.observer - latest.observer) > .60
            or not _similar(previous.feature, latest.feature, .88)
            or not _similar(body.semantic_feature, fragment.semantic_feature, .85)):
        return False
    # The last view must still touch the original plane across a broad
    # edge, otherwise a jump to a neighbouring panel could look continuous.
    points = previous.surface.measured_xyz
    contact = body.surface.measured_tree.query(points, distance_upper_bound=.055)[0]
    patch = points[np.isfinite(contact), :2]
    if (len(patch) < max(16, .15 * len(points))
            or np.linalg.norm(np.ptp(patch, axis=0)) < .5 * max(a.size[:2])):
        return False
    # The complete view owns the plane. Its final partial observation
    # must match both the fragment's accumulated and latest surfaces.
    return all(_patch(previous.surface, other) and _patch(other, previous.surface)
               for other in (fragment.surface, latest.surface))


def review_range_fragments(tracks, stamp, separate, withheld, distinct_masks=None):
    """Withhold only a unique inactive duplicate. Never fuse or remove its geometry."""
    eligible = [t for t in tracks if t.global_id is not None and t.global_id not in withheld
                and t.hits >= 3 and not t.negative_hits and not t.resume_pending and _stationary(t)
                and t.box_review_reason in (None, FRAGMENT_REASON)
                and t.surface.measured_count >= 64 and t.surface.measured_fraction >= .80
                and t.last_view is not None and t.last_view.observer is not None
                and t.last_view.surface.measured_fraction >= .75]
    volumes = [t for t in eligible if not t.box.partial and t.support is None
               and t.hits >= 8 and min(t.box.size) >= .15]
    planes = [t for t in eligible if t.box.size[2] <= .12 and t.last_view.observation.box.partial]
    owners = [t for t in planes if not t.box.partial and t.hits >= 6]
    matches = []
    for piece in volumes + [t for t in planes if t.box.partial]:
        if piece.state == "present" or stamp - piece.last_seen_ns < 1_000_000_000:
            continue
        check = _clipped_plane if piece.box.partial else _approach
        for owner in (owners if piece.box.partial else volumes):
            if (owner is piece or not check(owner, piece) or separate(owner, piece)
                    or (distinct_masks is not None
                        and tuple(sorted((owner.local_track_id, piece.local_track_id))) in distinct_masks)):
                continue
            matches.append((owner.global_id, piece.global_id))
    votes = Counter(key for pair in matches for key in pair)
    for owner, piece in matches:
        if votes[owner] == votes[piece] == 1:
            withheld[piece] = FRAGMENT_REASON
