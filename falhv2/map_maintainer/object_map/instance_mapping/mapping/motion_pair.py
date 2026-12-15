"""Check a potential relocation in both directions, using only measured depth."""

import numpy as np

from .observed_geometry import _clear_view, _different_surface_color, _mutual_overlap
from .planar_motion import depth_residual
from .presence import comparable_view


def _vacancy(points, frame):
    # Missing and person-covered samples cannot vote in either direction.
    error = depth_residual(points, frame)
    valid = np.isfinite(error)
    if valid.sum() < max(12, .30 * len(points)):
        return 0.
    depth = (points - frame.T_map_camera[:3, 3]) @ frame.T_map_camera[:3, 2]
    margin = .033 + .009 * depth**2
    passed = error > margin
    unchanged = valid & (np.abs(error) < .55 * margin)
    if unchanged.sum() > .30 * valid.sum() or passed.sum() < max(10, .16 * len(points)):
        return 0.
    return float(passed.sum() / valid.sum())


def confirmed_landings(departures, candidates, history, frame, config):
    """Use a freshly cleared body as evidence for publishing a new, independent track.

    At sparse capture rates a compact object can cross most of the image between
    updates. Check two earlier views of the destination, without transporting
    any old geometry or transferring an ID. Competing arrivals must wait.
    """
    if (not config.fast_clearance or not config.semantic_relocation_m or not departures
            or config.confirm_deadline_s is None or len(history) < 2
            or frame.stamp_ns-history[-1].stamp_ns < config.confirm_deadline_s*1e9):
        return {}
    horizon = (config.removal_evidence_window_s or config.candidate_timeout_s)*1e9
    options = []
    for row, view in candidates:
        item = view.observation
        target = view.surface
        if (not _clear_view(view) or view.feature is None or target.measured_fraction < .85
                or target.measured_count < max(18, config.min_depth_samples)
                or max(item.box.size) > .30 or item.confidence < .50):
            continue
        if frame.person_mask is not None:
            pixels = item.pixels
            if (np.any(pixels < 0) or np.any(pixels >= frame.person_mask.size)
                    or frame.person_mask.flat[pixels].any()):
                continue
        for old in departures:
            if (old.box.partial or old.articulation is not None or old.support is not None
                    or max(old.box.size) > .30 or frame.stamp_ns-old.last_seen_ns > horizon
                    or not comparable_view(old, frame, config)):
                continue
            offset = item.box.center-old.box.center
            if (np.linalg.norm(offset) < max(.15, old.box.diagonal)
                    or min(item.box.size[2], old.box.size[2]) < .65*max(item.box.size[2], old.box.size[2])
                    or _different_surface_color(old.surface, target)):
                continue
            similarity = max((float(ref @ view.feature) for ref in (*old.features, old.last_view.feature)
                              if ref is not None and ref.shape == view.feature.shape), default=0.)
            if similarity < .80:
                continue
            overlap = _mutual_overlap(old.surface, target, .04, offset, measured=True)
            if (overlap < .50 or (similarity < .89 and overlap < .75)
                    or (item.confidence < .65 and (similarity < .88 or overlap < .80))):
                continue
            if _vacancy(old.surface.measured_xyz, frame) < .50:
                continue
            checks = sum(_vacancy(target.measured_xyz, p) >= .60 for p in history
                         if 0 < frame.stamp_ns-p.stamp_ns <= horizon)
            if checks >= 2:
                options.append((row, old, dict(background_views=checks, similarity=round(similarity, 3),
                                               overlap=round(overlap, 3))))
    return {row:(old, proof) for row,old,proof in options
            if sum(i == row or source is old for i,source,_ in options) == 1}


def paired_moves(tracks, views, matches, deferred, managed, history, frame, config):
    """Accept unambiguous displacements with newly occupied and newly vacated surfaces."""
    sources = {ref.stamp_ns: ref for ref in history}
    taken = {t.local_track_id for t in matches.values()} | managed
    options = []
    candidates = [(i, v) for i, v in enumerate(views)
                  if ((i not in matches and i not in deferred)
                      or (i in matches and matches[i].global_id is None and matches[i].hits <= 2))
                  and _clear_view(v) and v.feature is not None and v.surface.measured_count >= 14]
    if not candidates:
        return []
    for track in tracks:
        source = sources.get(track.last_seen_ns)
        if (source is None or track.local_track_id in taken or track.global_id is None
                or track.box.partial or track.semantic_feature is None or track.left_view
                or frame.stamp_ns - source.stamp_ns > (config.removal_evidence_window_s or config.candidate_timeout_s) * 1e9
                or (track.articulation is not None and track.articulation.side)
                or not comparable_view(track, frame, config)):
            continue
        for row, view in candidates:
            if (view.feature.shape != track.semantic_feature.shape
                    or (row in matches and matches[row].first_seen_ns <= track.last_seen_ns)):
                continue
            similarity = float(view.feature @ track.semantic_feature)
            if similarity < .85:
                continue
            old, new = track.box, view.observation.box
            delta = new.center - old.center
            distance = np.linalg.norm(delta)
            if not max(.10, .20 * old.diagonal) <= distance <= config.semantic_relocation_m:
                continue
            a, b = np.sort(old.size), np.sort(new.size)
            if (np.min((np.minimum(a, b) + .02) / (np.maximum(a, b) + .02)) < .60
                    or _different_surface_color(track.surface, view.surface)):
                continue
            radius = np.clip(.10 * old.diagonal, .022, .065)
            overlap = _mutual_overlap(track.surface, view.surface, radius, delta, measured=True)
            if overlap < .40:
                continue
            left = _vacancy(track.last_view.surface.measured_xyz, frame)
            arrived = _vacancy(view.surface.measured_xyz, source)
            # A hand can hide the destination just as the source is lifted.
            # Only use an older depth image if it also sees the original body.
            if left >= .50 and arrived < .30 and similarity >= .90:
                for earlier in reversed(history):
                    if not 0 < source.stamp_ns - earlier.stamp_ns <= 2_500_000_000:
                        continue
                    error = depth_residual(track.surface.measured_xyz, earlier)
                    if np.mean(np.abs(error) < .055) >= .55:
                        arrived = max(arrived, _vacancy(view.surface.measured_xyz, earlier))
            if min(left, arrived) < .30 or max(left, arrived) < .50:
                continue
            if overlap < .65 and (similarity < .90 or left < .70 or arrived < .55):
                continue
            score = similarity + .25 * overlap + .10 * min(left, arrived)
            proof = dict(similarity=round(similarity, 3), overlap=round(overlap, 3),
                         vacated=round(left, 3), occupied=round(arrived, 3))
            options.append((score, row, track, proof))
    return [(row, track, proof) for score, row, track, proof in options
            if not any((i == row) != (t is track) and s >= score - .07
                       for s, i, t, _ in options)]
