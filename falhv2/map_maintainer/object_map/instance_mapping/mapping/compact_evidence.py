"""Recover compact neighbours when a common displacement confuses a spatial match."""

import numpy as np

from .observed_geometry import _clear_view, _different_surface_color, _mutual_overlap
from .view_consistency import _person_overlap


def _eligible(track):
    return (track.global_id is not None and track.hits >= 5 and max(track.box.size) <= .38
            and not track.box.partial and not track.pending_move and not track.settling_geometry
            and track.replacement is None and track.articulation is None and track.support is None
            and track.state not in ("moving", "absent") and track.last_motion_ns is None
            and not track.resume_pending and track.motion_origin is None and track.motion_step is None
            and track.last_view is not None and _clear_view(track.last_view))


def _aligned(track, view, frame):
    a, b = track.last_view, view.observation.box
    if (not _clear_view(view) or max(b.size) > .35 or view.surface.measured_count < 15
            or view.surface.measured_fraction < .80 or _person_overlap(view, frame)
            or view.feature is None or a.feature is None or a.feature.shape != view.feature.shape
            or abs(b.center[2] - track.box.center[2]) > .030
            or abs(b.size[2] - a.observation.box.size[2]) > .045
            or a.feature @ view.feature < .83 or _different_surface_color(a.surface, view.surface)):
        return False
    return _mutual_overlap(a.surface, view.surface, .040, b.center - a.observation.box.center,
                           measured=True) >= .80


def displaced_neighbours(tracks, matches, deferred, views, frame):
    """Require two independent correspondences with a unique common map offset."""
    claimed = {t.local_track_id for t in matches.values()}
    choices = []
    for row, track in matches.items():
        observed = views[row].observation.box
        reference = track.box
        if (abs(reference.size[2] - observed.size[2]) < .070
                or abs(reference.center[2] - observed.center[2]) < .035 or not _eligible(track)):
            continue
        for i, view in enumerate(views):
            if i in matches or i in deferred:
                continue
            delta = view.observation.box.center - reference.center
            if not .065 < np.linalg.norm(delta) < .21 or not _aligned(track, view, frame):
                continue
            for neighbour in tracks:
                if neighbour.local_track_id in claimed or not _eligible(neighbour):
                    continue
                if (np.linalg.norm(observed.center - neighbour.box.center - delta) > .05
                        or np.linalg.norm(reference.center - neighbour.box.center) > .35
                        or not _aligned(neighbour, views[row], frame)):
                    continue
                choices.append((row, neighbour, i, track))
    for row, neighbour, i, track in choices:
        if sum(r == row or other is neighbour or j == i for r, other, j, _ in choices) == 1:
            yield row, neighbour
            yield i, track


def hold_unreliable_depth(track, view):
    """Do not erase a well-sampled surface with a stretched range measurement."""
    if (not _eligible(track) or track.hits < 10 or not _clear_view(view)
            or view.surface.measured_count < 15 or track.surface.measured_count < 60):
        return False
    box = view.observation.box
    delta = box.center - track.box.center
    if not .05 <= np.linalg.norm(delta) < .20:
        return False
    old = track.surface
    xyz = view.surface.measured_xyz
    overlap = np.mean(old.measured_tree.query(xyz, distance_upper_bound=.035)[0] < .035)
    if overlap > .65:
        return False
    aligned = np.mean(old.measured_tree.query(xyz - delta, distance_upper_bound=.035)[0] < .035)
    if aligned < .45 or aligned < overlap + .20:
        return False
    ray = box.center[:2] - view.observer[:2]
    ray /= max(np.linalg.norm(ray), .01)
    depth = np.ptp(np.quantile(xyz[:, :2] @ ray, [.025, .975]))
    previous = np.ptp(np.quantile(old.measured_xyz[:, :2] @ ray, [.025, .975]))
    return depth >= max(previous + .05, previous * 1.5)


def _shared_offset(old, delta, matches, views, stamp):
    witnesses = []
    for row, neighbour in matches.items():
        if (neighbour.global_id is None or neighbour.last_seen_ns != stamp
                or neighbour.last_motion_ns is not None or neighbour.last_view is None
                or neighbour.pending_move or neighbour.state == "moving" or neighbour.resume_pending):
            continue
        a, b = neighbour.last_view, views[row]
        if (not _clear_view(a) or not _clear_view(b) or a.feature is None or b.feature is None
                or a.feature.shape != b.feature.shape or a.feature @ b.feature < .82
                or np.linalg.norm(a.observation.box.center - old.observation.box.center) < .30):
            continue
        after = _mutual_overlap(a.surface, b.surface, .05, delta, measured=True)
        if after > .60 and after > _mutual_overlap(a.surface, b.surface, .05, measured=True) + .15:
            center = a.observation.box.center
            if any(np.linalg.norm(center - prior) >= .30 for prior in witnesses):
                return True
            witnesses.append(center)
    return False


def continued_neighbours(tracks, matches, deferred, views, frame, stamp):
    """Bridge a single capture when the fused and immediately preceding surfaces disagree."""
    if stamp is None or frame.stamp_ns - stamp > 2_000_000_000:
        return []
    claimed = {t.local_track_id for t in matches.values()}
    choices = []
    for track in tracks:
        if track.last_seen_ns != stamp or track.local_track_id in claimed or not _eligible(track):
            continue
        old = track.last_view
        for row, view in enumerate(views):
            if row in matches or row in deferred or not _clear_view(view):
                continue
            box = view.observation.box
            delta = box.center - old.observation.box.center
            if (not .095 < np.linalg.norm(box.center - track.box.center) <= .22
                    or np.linalg.norm(delta) > .15 or abs(delta[2]) > .030
                    or abs(box.size[2] - old.observation.box.size[2]) > .045
                    or max(box.size) > .35 or view.surface.measured_count < 20
                    or _person_overlap(view, frame) or view.feature is None or old.feature is None
                    or view.feature.shape != old.feature.shape or old.feature @ view.feature < .86
                    or _different_surface_color(old.surface, view.surface)
                    or _mutual_overlap(old.surface, view.surface, .050, delta, measured=True) < .80):
                continue
            if np.linalg.norm(delta) > .065:
                if not _shared_offset(old, delta, matches, views, stamp):
                    continue
            elif (np.linalg.norm(old.observation.box.center - track.box.center) <= .095
                  or min(old.surface.measured_count, view.surface.measured_count) < 30):
                continue
            choices.append((row, track))
    return [(i, t) for i, t in choices if sum(j == i or other is t for j, other in choices) == 1]
