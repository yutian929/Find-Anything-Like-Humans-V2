"""Reversible publication check for a weak, cleared sliver of a larger solid."""

from typing import NamedTuple

import numpy as np

from .shape import axes


STRIP_REASON = "cleared_strip"


def _stationary(track):
    # Narrow planes can have a provisional hinge even when no motion was seen.
    hinge = track.articulation
    return (track.state not in ("absent", "moving") and track.last_motion_ns is None
            and track.motion_step is None and track.pending_move is None
            and track.replacement is None and not track.settling_geometry
            and (hinge is None or not (hinge.verified or hinge.side or hinge.angle
                                       or (hinge.pending is not None and hinge.pending.side))))


def _duplicate_edge(strip, solid):
    """Require a shared, measured section of the same face, not just proximity."""
    body = solid.box
    if (solid is strip or solid.global_id is None or solid.box_review_reason is not None
            or solid.hits < max(10, 3 * strip.hits) or body.partial or min(body.size[:2]) < .32
            or max(strip.box.size[:2]) > .80 * max(body.size[:2]) or not _stationary(solid)
            or solid.surface.measured_count < 2 * strip.surface.measured_count
            or solid.surface.measured_fraction < .70):
        return False
    delta = strip.box.center - body.center
    if abs(delta[2]) + .5 * abs(strip.box.size[2] - body.size[2]) > .09:
        return False
    a, b = strip.semantic_feature, solid.semantic_feature
    if a is None or b is None or a.shape != b.shape or not (a @ b >= .90):
        return False
    basis = axes(body.yaw)
    along = axes(strip.box.yaw)[:, np.argmax(strip.box.size[:2])]
    alignment = np.abs(along @ basis[:, :2])
    tangent = int(alignment.argmax())
    normal = 1 - tangent
    if (alignment[tangent] < .95 or
            abs(abs(delta @ basis[:, normal]) - .5 * body.size[normal]) > .085):
        return False
    surface = strip.surface.measured_xyz
    distance = solid.surface.measured_tree.query(surface, distance_upper_bound=.055)[0]
    shared = np.isfinite(distance)
    seam = surface[shared]
    if len(seam) < max(18, .10 * len(surface)) or np.ptp(seam[:, 2]) < .30 * body.size[2]:
        return False
    # Adjacent, flush panels can touch along a line. The agreement must
    # extend into the body, not just run along the shared edge.
    position = np.abs((seam - body.center) @ basis[:, tangent])
    return np.mean(position < .5 * body.size[tangent] - .02) >= .25


def _depth_vote(track):
    # The tracker already projected and z-buffered the measured surface.
    # Its valid count excludes missing depths, repairs and person pixels.
    evidence = track.presence
    if evidence.get("evidence") not in ("partial_clearance", "insufficient_depth",
                                       "visible_behind", "surface_depth_agrees"):
        return None
    projected, valid = evidence.get("projected", 0), evidence.get("valid", 0)
    if (valid < max(64, .60 * track.surface.measured_count, .80 * projected)
            or evidence.get("nearer", 0) > .08 * valid):
        return None
    if evidence.get("same", 0) >= .70 * valid:
        return False
    if evidence.get("farther", 0) >= .65 * valid and evidence.get("same", 0) <= .25 * valid:
        return True
    return None


class _Vote(NamedTuple):
    stamp: int
    revision: int
    seen: int
    peer: int
    evidence: dict


class ClearedStripReview:
    """Keep only pending votes. The published reason already survives checkpoints."""

    def __init__(self):
        self._pending = {}

    def review(self, tracks, frame):
        tracks = tuple(tracks)
        withheld, pending = {}, {}
        stamp = frame.stamp_ns
        for track in tracks:
            key = track.global_id
            hidden = track.box_review_reason == STRIP_REASON
            if (key is None or (not hidden and (track.hits > 6 or track.box_review_reason))
                    or not _stationary(track)):
                continue
            thickness, width = sorted(track.box.size[:2])
            if (track.box.size[2] < .80 or width > .50 or thickness > min(.15, .45 * width)
                    or track.surface.measured_fraction < .70 or track.surface.measured_count < 80):
                continue
            # A new observation can be a tiny sticker on the face. Only
            # reinstate the entire strip when the actual surface is seen.
            if track.last_seen_ns == stamp and track.last_view.surface.measured_count >= max(
                    32, .15 * track.surface.measured_count):
                continue
            vote = _depth_vote(track)
            if hidden:
                if vote is not False:
                    withheld[key] = STRIP_REASON
                continue
            if track.last_seen_ns >= stamp or vote is False:
                continue
            old = self._pending.get(key)
            if old and (old.revision != track.geometry_revision or old.seen != track.last_seen_ns
                        or not 0 <= stamp - old.stamp <= 3_000_000_000):
                old = None
            if vote is None or (old and (stamp - old.stamp < 180_000_000 or old.evidence is track.presence)):
                if old:
                    pending[key] = old
                continue
            peer = next((t for t in tracks if _duplicate_edge(track, t)), None)
            if peer is not None:
                if old and old.peer == peer.global_id:
                    withheld[key] = STRIP_REASON
                else:
                    pending[key] = _Vote(stamp, track.geometry_revision, track.last_seen_ns,
                                         peer.global_id, track.presence)
        self._pending = pending
        return withheld
