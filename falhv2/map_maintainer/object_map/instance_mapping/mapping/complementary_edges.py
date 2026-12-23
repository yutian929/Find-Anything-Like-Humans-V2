"""Join a clipped horizontal body and its side through a measured shared corner."""

from dataclasses import replace

import numpy as np

from .observed_geometry import _fit_box
from .shape import axes
from .surface_fusion import _merge_surface


def _fixed(track, allow_plane=False):
    hinge = track.articulation
    return (track.global_id is not None and track.semantic_feature is not None
            and not track.box_review_reason and not track.negative_hits
            and track.last_motion_ns is None and track.motion_step is None
            and track.pending_move is None and track.replacement is None
            and not track.settling_geometry and track.combined_span is None
            and track.surface.measured_count >= 200 and track.surface.measured_fraction >= .75
            and track.last_view.observer is not None
            and (hinge is None or (
                (not hinge.verified or (allow_plane and getattr(hinge, "whole", False)
                                        and hinge.moving_points is None and hinge.point_surface is None
                                        and hinge.interior is None))
                and not hinge.side and not hinge.angle
                and (hinge.pending is None or not getattr(hinge.pending, "side", 1)))))


def _shared_corner(source, target, local, other, half, single_view):
    """Require the same top interior AND side below it, over a length of the edge."""
    a, b = source.surface, target.surface
    distance, rows = b.measured_tree.query(a.measured_xyz, distance_upper_bound=.055)
    shared = np.isfinite(distance)
    if shared.sum() < max(60, .10 * len(distance)) or (distance < .032).mean() < .04:
        return False
    along, across, z = local[shared].T
    top = (z > .4 * half[2]) & (across < half[1] - .070)
    side = (z < .2 * half[2]) & (np.abs(across - half[1]) < .08)
    if (top.sum() < 6 or side.sum() < 12
            or np.median(across[side]) - np.median(across[top]) < .045):
        return False
    # An end-to-end contact or a single vertical seam is insufficient.
    low, high = np.quantile(along[top], [.05, .95])
    start, stop = np.quantile(along[side], [.05, .95])
    if min(high, stop) - max(low, start) < .10:
        return False
    if single_view and (min(top.sum(), side.sum()) < 24 or shared.mean() < .15
                        or min(high, stop) - max(low, start) < .16):
        return False
    if top.sum() < 12:
        # A clipped view can straddle the top's interior cut. Corroborate
        # borderline samples with distinct upper-face points on the other
        # view. The pair midpoint must clear the original inset. Only direct
        # samples establish the span and separation above.
        border = (~top & (z > .65 * half[2]) & (across < half[1] - .055)
                  & (distance[shared] < .032))
        if top.sum() + border.sum() < 12:
            return False
        d, idx = b.measured_tree.query(a.measured_xyz[shared][border], k=8)
        patch = other[idx]
        inside = ((d < .032) & (patch[:, :, 2] > .65 * half[2])
                  & (.5 * (patch[:, :, 1] + across[border, None]) < half[1] - .070)
                  & ~np.isin(idx, rows[shared][top]))
        ok = inside.any(axis=1)
        votes = np.unique(idx[ok, inside[ok].argmax(axis=1)])
        if top.sum() + len(votes) < 12:
            return False
    # Different exposure on opposite views can change brightness substantially.
    first = a.colors[a.measured][shared].astype(float)
    second = b.colors[b.measured][rows[shared]].astype(float)
    first /= np.maximum(60., first.sum(1, keepdims=True))
    second /= np.maximum(60., second.sum(1, keepdims=True))
    return np.median(np.max(np.abs(first - second), axis=1)) <= .05


def _label_heads(track):
    # Compare repeated noun heads of detector labels, not shared adjectives.
    return {label.lower().split()[-1] for label, count in track.labels.most_common(3)
            if count >= 2 and label.strip() and label.lower() != "unknown"}


def _supported_view(body, edge):
    """Recover a measured corner after a stationary planar fit kept only its wall."""
    view = edge.last_view
    patch = getattr(view, "surface", None)
    if (min(edge.box.size[:2]) > .10 or edge.motion_origin is not None
            or patch is None or patch is edge.surface or patch.measured_count < 200
            or patch.measured_fraction < .90 or not (_label_heads(body) & _label_heads(edge))
            or view.feature is None or view.feature.shape != body.semantic_feature.shape
            or not (body.semantic_feature @ view.feature >= .73)):
        return False
    low, high = np.quantile(patch.measured_xyz[:, 2], [.05, .95])
    bottom, top = body.box.center[2] + np.array([-.5, .5]) * body.box.size[2]
    if max(abs(low - bottom), abs(high - top)) > .055:
        return False
    # The fitted thin plane and the original frame must describe the same
    # extent, even when their depth estimates differ by a few centimetres.
    d, _ = patch.measured_tree.query(edge.surface.measured_xyz, distance_upper_bound=.085)
    return np.isfinite(d).mean() >= .90 and (d < .065).mean() >= .55


def _continues(body, edge, separate, use_view=False):
    primary, part = body.box, edge.box
    delta = part.center - primary.center
    if (body.first_seen_ns >= edge.first_seen_ns
            or abs(delta[2]) + .5 * abs(primary.size[2] - part.size[2]) > .07
            or np.linalg.norm(delta[:2]) > .5 * (primary.diagonal + part.diagonal)
            or body.semantic_feature.shape != edge.semantic_feature.shape
            or not (body.semantic_feature @ edge.semantic_feature >= (.73 if use_view else .76))
            or separate(body, edge)):
        return False
    # Align to the broad body's axes. Positive along points into the extension,
    # positive across points towards the shared side of the object.
    basis = axes(primary.yaw)
    direction = axes(part.yaw)[:, np.argmax(part.size[:2])]
    alignment = np.abs(direction @ basis[:, :2])
    tangent = int(alignment.argmax())
    if alignment[tangent] < .985:
        return False
    order = [tangent, 1 - tangent, 2]
    basis, half = basis[:, order], primary.size[order] / 2
    basis[:, :2] *= np.where(delta @ basis[:, :2] < 0., -1., 1.)
    if ((body.last_view.observer - primary.center) @ basis[:, 0] > -half[0]
            or (edge.last_view.observer - primary.center) @ basis[:, 0] < half[0]):
        return False

    if use_view:
        if not _supported_view(body, edge):
            return False
        edge = replace(edge, surface=edge.last_view.surface)
    end = (body.surface.measured_xyz - primary.center) @ basis
    side = (edge.surface.measured_xyz - primary.center) @ basis
    # Check an actual perpendicular end and a continuing face. A third
    # object behind a gap must not extend the envelope.
    front = (end[:, 2] < .2 * half[2]) & (np.abs(end[:, 0] + half[0]) < .10)
    wall = (side[:, 2] < .2 * half[2]) & (np.abs(side[:, 1] - half[1]) < .085)
    if front.sum() < .07 * len(end) or wall.sum() < .15 * len(side):
        return False
    if np.ptp(end[front, 1]) < 1.2 * half[1]:
        return False
    continuation = np.sort(side[wall, 0])
    if (np.quantile(continuation, .90) < half[0] + .18
            or np.max(np.diff(continuation)) > .12
            or np.quantile(side[:, 1], .98) > half[1] + .10):
        return False
    return (_shared_corner(body, edge, end, side, half, use_view)
            and _shared_corner(edge, body, side, end, half, use_view))


def _confirmed_corner(body, edge, separate):
    """A verified resting plane is not evidence of a pivot.

    When a planar reference exists, require both the fused surface and
    the source observation to continue the same two faces. A single
    abutting face cannot establish common ownership.
    """
    if not _continues(body, edge, separate):
        return False
    if edge.articulation is None or not edge.articulation.verified:
        return True
    view = edge.last_view
    patch = getattr(view, "surface", None)
    if (edge.motion_origin is not None or patch is None or patch is edge.surface
            or patch.measured_count < 200 or patch.measured_fraction < .90
            or view.feature is None or view.feature.shape != body.semantic_feature.shape
            or not (body.semantic_feature @ view.feature >= .76)):
        return False
    for source, target in ((edge.surface, patch), (patch, edge.surface)):
        distances = target.measured_tree.query(source.measured_xyz, distance_upper_bound=.055)[0]
        if np.isfinite(distances).mean() < .75:
            return False
    return _continues(body, replace(edge, surface=patch), separate)


def complementary_edges(tracks, stamp, separate, config):
    """Offer unique matches when a well-observed clipped end comes back into view."""
    tracks = tuple(tracks)
    bodies = [t for t in tracks if t.state == "present" and t.last_seen_ns == stamp
              and t.hits >= 8 and t.box.partial and min(t.box.size[:2]) >= .30
              and .14 <= t.box.size[2] <= .65 * max(t.box.size[:2]) and _fixed(t)]
    if not bodies:
        return
    edges = [t for t in tracks if t.state in ("occluded", "out_of_view", "unknown")
             and stamp - t.last_seen_ns >= 2_000_000_000 and t.hits >= 4
             and max(t.box.size[:2]) >= .55 and min(t.box.size[:2]) <= .50 * max(t.box.size[:2])
             and _fixed(t, allow_plane=True)]
    matches = []
    for a in bodies:
        for b in edges:
            if _confirmed_corner(a, b, separate):
                matches.append((a, b, b.surface))
            elif min(b.box.size[:2]) <= .10 and _continues(a, b, separate, use_view=True):
                matches.append((a, b, b.last_view.surface))
    for body, edge, surface in matches:
        if sum(a is body or b is edge for a, b, _ in matches) != 1:
            continue
        # Preserve the original frame, remaining partial status and measured
        # samples. No translation or filling of the unseen corner.
        combined = _merge_surface(body.surface, surface, surface.measured, config)
        if combined is body.surface:
            continue
        box = _fit_box(combined, body.box.yaw, True)
        span = max(body.box.diagonal, edge.box.diagonal)
        if box.diagonal <= 1.45 * span + .05:
            yield body, edge, (combined, box, span)
