"""Reversible review of small, displaced copies on a return pass."""

from collections import Counter, namedtuple

import numpy as np

from .cleared_strip import _stationary
from .publication import FRAGMENT_REASON


def _similar(a, b, minimum):
    return a is not None and b is not None and a.shape == b.shape and a @ b >= minimum


def _angular_step(a, b):
    delta = abs(a - b)
    return min(delta, 24 - delta)


def _two_angles(a, b):
    # Reference metadata uses 15-degree bins. One chance encounter on
    # the return pass cannot explain both views of two adjacent items.
    bearings = set()
    for (az, el, _, distance, quality), x in zip(a.reference_views, a.features):
        if az < 0 or not quality:
            continue
        for (other, height, _, depth, score), y in zip(b.reference_views, b.features):
            if (other >= 0 and score and _angular_step(az, other) <= 1
                    and abs(el - height) <= 1 and abs(distance - depth) <= 1 and _similar(x, y, .90)):
                if any(_angular_step(az, previous) >= 4 for previous in bearings):
                    return True
                bearings.add(az)
    return False


def _coverage(source, target, offset=0., radius=.04):
    gap = target.measured_tree.query(source.measured_xyz + offset, distance_upper_bound=radius)[0]
    return np.isfinite(gap).mean()


_Landmark = namedtuple("_Landmark", "key center feature surface")


def _neighbour(track, eligible):
    # Compare same-frame observations only. A neighbour's old fused
    # center can have exactly the positioning error under investigation.
    matches = [other for other in eligible if other is not track
               and other.last_seen_ns == track.last_seen_ns and other.hits >= 6
               and not other.last_view.observation.box.partial
               and other.last_view.surface.measured_count >= 20
               and other.last_view.observation.box.size[2] >= .06
               and .07 <= np.linalg.norm(other.last_view.observation.box.center
                                         - track.last_view.observation.box.center) <= .22]
    if len(matches) != 1:
        return None
    other = matches[0]
    view = other.last_view
    return _Landmark(other.local_track_id, view.observation.box.center, view.feature, view.surface)


def _remember(small, eligible, stamp, history):
    # Keep only the most recent same-frame reference of each eligible item.
    # Do not retain a full observation or turn an ambiguous pair into a unique
    # match just because one of the neighbours later left the frame.
    keys = {(t.local_track_id, t.last_seen_ns) for t in small}
    live = {t.local_track_id for t in eligible}
    for key, old in list(history.items()):
        if key not in keys:
            del history[key]
        elif old is not None and old.key not in live:
            history[key] = None
    current = [t for t in eligible if t.last_seen_ns == stamp]
    for item in small:
        if item.last_seen_ns == stamp:
            history[item.local_track_id, stamp] = _neighbour(item, current)


def _registered(a, b, eligible, history=None):
    left, right = a.last_view, b.last_view
    if (not 0 < b.last_seen_ns - a.last_seen_ns <= 4_000_000_000
            or np.linalg.norm(a.box.center - b.box.center) > .25
            or np.linalg.norm(left.observer - right.observer) > .20
            or not _similar(a.semantic_feature, b.semantic_feature, .93)
            or not _similar(left.feature, right.feature, .90) or not _two_angles(a, b)):
        return False
    p, q = _neighbour(a, eligible), _neighbour(b, eligible)
    if history is not None:
        before = history.get((a.local_track_id, a.last_seen_ns), p)
        after = history.get((b.local_track_id, b.last_seen_ns), q)
        if (before is None or after is None or (p is not None and p.key != before.key)
                or (q is not None and q.key != after.key)):
            return False
        # A saved measurement can replace a superseded view only when the
        # very same stationary landmark was observed on both passes.
        if p is None or q is None:
            if before.key != after.key or before.key in (a.local_track_id, b.local_track_id):
                return False
            p, q = before, after
    if p is None or q is None or not _similar(p.feature, q.feature, .90):
        return False
    shift = q.center - p.center
    if (not .035 <= np.linalg.norm(shift) <= .12 or abs(shift[2]) > .02
            or np.linalg.norm(left.observation.box.center + shift - right.observation.box.center) > .04
            or np.max(np.abs(p.surface.measured_color - q.surface.measured_color)) > 30
            or min(_coverage(p.surface, q.surface, shift), _coverage(q.surface, p.surface, -shift)) < .75):
        return False
    return (_coverage(left.surface, right.surface, shift) >= .80
            and _coverage(right.surface, left.surface, -shift) >= .60
            and _coverage(left.surface, right.surface, shift, .025) >= .60)


def review_small_revisits(tracks, stamp, separate, withheld, distinct_masks=None, history=None):
    """Withhold only the unsupported older map. Re-evaluate on every frame."""
    eligible = [t for t in tracks if t.global_id is not None and t.global_id not in withheld
                and t.hits >= 4 and not t.negative_hits and not t.resume_pending and _stationary(t)
                and t.box_review_reason in (None, FRAGMENT_REASON)
                and not t.box.partial and t.support is None and t.articulation is None
                and t.last_view is not None and t.last_view.observer is not None
                and t.last_view.cell_support.size and t.last_view.surface.measured_count >= 8
                and t.last_view.surface.measured_fraction >= .8]
    small = [t for t in eligible if max(t.box.size) <= .22 and t.box.size[2] <= .06
             and t.surface.measured_count >= 16 and t.surface.measured_fraction >= .80]
    if history is not None:
        _remember(small, eligible, stamp, history)
    stale = [t for t in small if t.state != "present" and stamp - t.last_seen_ns >= 1_000_000_000
             and _coverage(t.last_view.surface, t.surface, radius=.055) < .10]
    if not stale:
        return
    owners = [t for t in small if _coverage(t.last_view.surface, t.surface) >= .75]
    matches = [(a.global_id, b.global_id) for a in stale for b in owners
               if not separate(a, b) and not (distinct_masks and
                   tuple(sorted((a.local_track_id, b.local_track_id))) in distinct_masks)
               and _registered(a, b, eligible, history)]
    votes = Counter(key for pair in matches for key in pair)
    for a, b in matches:
        if votes[a] == votes[b] == 1:
            withheld[a] = FRAGMENT_REASON
