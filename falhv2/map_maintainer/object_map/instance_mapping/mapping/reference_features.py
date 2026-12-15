"""Bounded semantic reference sampling and merging for an instance."""

from collections import Counter
from hashlib import blake2b
from math import atan2, hypot, log, log2, pi, sqrt
from struct import pack

import numpy as np


def _normalized(feature):
    if feature is None:
        return None
    feature = np.asarray(feature, dtype=np.float32)
    norm = float(np.linalg.norm(feature))
    if feature.ndim == 1 and np.isfinite(norm) and norm > 1e-8:
        return feature / norm
    return None


_MAX_SEMANTIC_VIEWS = 64
_PER_VIEW = 12
_UNKNOWN_VIEW = (-1, 0, 0, 0, 0.)


def _view_key(view, quality):
    """Bucket nearby poses together, including turns and changes of distance."""
    if getattr(view, "observer", None) is None:
        return _UNKNOWN_VIEW
    x, y, z = view.observation.box.center - view.observer
    forward = getattr(view, "forward", None)
    step = pi / 12
    heading = round(atan2(forward[1], forward[0]) / step) % 24 if forward is not None else -1
    return (round(atan2(y, x) / step) % 24, round(atan2(z, hypot(x, y)) / step),
            heading, round(2 * log2(max(.05, hypot(x, y, z)))), quality)


def _reference_views(track):
    views = getattr(track, "reference_views", None)
    if views is None or len(views) != len(track.features):
        track.reference_views = [_UNKNOWN_VIEW] * len(track.features)
    return track.reference_views


def _reference_slot(views, priorities, incoming, priority):
    """Keep the two clearest samples per viewpoint, then sample by weight."""
    n = len(views)
    same = [i for i, v in enumerate(views) if v[:-1] == incoming[:-1]] if incoming[-1] else []
    if len(same) < _PER_VIEW and n < _MAX_SEMANTIC_VIEWS:
        return n
    if not incoming[-1]:
        # Legacy tracks have no pose metadata. Never evict known good views
        # when merging their reservoir into a newly observed track.
        legacy = [i for i, v in enumerate(views) if not v[-1]]
        worst = max(legacy, key=priorities.__getitem__, default=None)
        return worst if worst is not None and priority < priorities[worst] else None

    candidates = views + [incoming]
    keys = priorities + [priority]
    if len(same) >= _PER_VIEW:
        group = same + [n]
    else:
        # Make room for a new angle by thinning the most repeated group.
        counts = Counter(v[:-1] for v in candidates)
        largest = max(counts.values())
        if largest <= 2:
            # A bank of distinct views: reserve the clearest eight overall.
            by_quality = sorted(range(n+1), key=lambda i: -candidates[i][-1])
            slot = max(by_quality[8:], key=keys.__getitem__)
            return slot if slot != n else None
        crowded = max(counts, key=counts.get)
        group = [i for i, v in enumerate(candidates) if v[:-1] == crowded]
    by_quality = sorted(group, key=lambda i: (-candidates[i][-1], keys[i]))
    slot = max(by_quality[2:], key=keys.__getitem__)
    return slot if slot != n else None


def _reference_confidences(track):
    confidences = getattr(track, "feature_confidences", None)
    if confidences is None or len(confidences) != len(track.features):
        # An older reference bank has no trustworthy confidence-to-view
        # correspondence. Preserve its embeddings and mark those rows unknown.
        confidences = [float("nan")] * len(track.features)
        track.feature_confidences = confidences
    return confidences


def _keep_reference(track, feature, priority, confidence, detail=None, view=_UNKNOWN_VIEW):
    confidences = _reference_confidences(track)
    views = _reference_views(track)
    slot = _reference_slot(views, track.feature_priorities, view, priority)
    if slot is None:
        return
    if slot == len(track.features):
        views.append(view)
        track.features.append(feature)
        track.feature_priorities.append(priority)
        confidences.append(confidence)
    else:
        views[slot] = view
        track.features[slot] = feature
        track.feature_priorities[slot] = priority
        confidences[slot] = confidence
    if detail is not None:
        if not hasattr(track, "detail_features"):
            track.detail_features = {}
        track.detail_features[slot] = detail
    elif getattr(track, "detail_features", None):
        track.detail_features.pop(slot, None)


def _remember_feature(track, view, stamp):
    feature = view.feature
    if feature is None:
        return
    obs = view.observation
    left, top, right, bottom = obs.mask_bbox
    scale = sqrt(max(1, (right - left) * (bottom - top)))
    quality = min(2.5, max(0.15, scale / 80)) * (0.4 if obs.box.partial else 1.0)
    quality *= 0.5 + 0.5 * min(1.0, max(0.0, obs.confidence))

    # Keep the same weighted random key during merges. The reservoir is
    # bounded per viewpoint, while the association centroid uses every view.
    digest = blake2b(pack(">qq", stamp, obs.local_id), digest_size=8).digest()
    uniform = (int.from_bytes(digest, "big") + 1) / (2**64 + 1)
    detail = _normalized(getattr(obs, "detail_feature", None))
    _keep_reference(track, feature, -log(uniform) / quality, obs.confidence, detail, _view_key(view, quality))
    contribution = quality * feature
    if track.feature_sum is None:
        track.feature_sum = contribution
    else:
        track.feature_sum += contribution
    track.semantic_feature = _normalized(track.feature_sum)


def _merge_features(keeper, retired):
    if retired.feature_sum is None:
        return
    details = getattr(retired, "detail_features", {})
    references = zip(retired.features, retired.feature_priorities, _reference_confidences(retired),
                     _reference_views(retired), strict=True)
    for slot, (feature, priority, confidence, view) in enumerate(references):
        _keep_reference(keeper, feature, priority, confidence, details.get(slot), view)
    if keeper.feature_sum is None:
        keeper.feature_sum = retired.feature_sum.copy()
    else:
        keeper.feature_sum += retired.feature_sum
    keeper.semantic_feature = _normalized(keeper.feature_sum)
