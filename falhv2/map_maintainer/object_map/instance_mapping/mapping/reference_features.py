"""Bounded semantic reference sampling and merging for an instance."""

from hashlib import blake2b
from math import log, sqrt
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


def _reference_confidences(track):
    confidences = getattr(track, "feature_confidences", None)
    if confidences is None or len(confidences) != len(track.features):
        # An older reference bank has no trustworthy confidence-to-view
        # correspondence. Preserve its embeddings and mark those rows unknown.
        confidences = [float("nan")] * len(track.features)
        track.feature_confidences = confidences
    return confidences


def _keep_reference(track, feature, priority, confidence, detail=None):
    confidences = _reference_confidences(track)
    if len(track.features) < _MAX_SEMANTIC_VIEWS:
        slot = len(track.features)
        track.features.append(feature)
        track.feature_priorities.append(priority)
        confidences.append(confidence)
    else:
        slot = int(np.argmax(track.feature_priorities))
        if priority >= track.feature_priorities[slot]:
            return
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

    # Weighted reservoir sampling: each observation gets an independent,
    # repeatable draw. Keeping the smallest exponential keys also lets two
    # tracks merge their sampled histories without resampling either bank.
    digest = blake2b(pack(">qq", stamp, obs.local_id), digest_size=8).digest()
    uniform = (int.from_bytes(digest, "big") + 1) / (2**64 + 1)
    detail = _normalized(getattr(obs, "detail_feature", None))
    _keep_reference(track, feature, -log(uniform) / quality, obs.confidence, detail)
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
    references = zip(retired.features, retired.feature_priorities, _reference_confidences(retired), strict=True)
    for slot, (feature, priority, confidence) in enumerate(references):
        _keep_reference(keeper, feature, priority, confidence, details.get(slot))
    if keeper.feature_sum is None:
        keeper.feature_sum = retired.feature_sum.copy()
    else:
        keeper.feature_sum += retired.feature_sum
    keeper.semantic_feature = _normalized(keeper.feature_sum)
