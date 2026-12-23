"""Separate a background patch accidentally fused into a compact foreground object."""

from dataclasses import replace

import numpy as np

from .observed_geometry import _clear_view, _mutual_overlap, _subset, _views
from .shape import axes
from .view_consistency import _person_overlap


def _separate_masks(first, second):
    x0, y0, x1, y1 = first.mask_bbox
    a0, b0, a1, b1 = second.mask_bbox
    overlap = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    return overlap < .20 * min((x1 - x0) * (y1 - y0), (a1 - a0) * (b1 - b0))


def trim_background_layer(track, view, frame, config):
    """Return a smaller surface only when two measured masks explain both ends.

    A current foreground depth alone says nothing about an occluded back face.
    Require the old surface to have a sparse waist along the viewing direction
    and an independently observed object matching the smaller, farther cluster.
    """
    box, base, obs = track.box, track.surface, view.observation
    motion = track.articulation
    if (track.global_id is None or track.hits < 5 or box.partial or track.support is not None
            or (motion is not None and (motion.verified or motion.side or motion.angle))
            or track.settling_geometry or track.pending_move is not None
            or len(base.xyz) < 40 or len(frame.observations) < 2):
        return None
    length, width = max(box.size[:2]), min(box.size[:2])
    if (not .20 <= length <= .50 or length < max(1.8 * width, 1.2 * box.size[2])
            or width > .20 or not .08 <= box.size[2] <= .35
            or not _clear_view(view) or view.surface.measured_count < 16
            or view.surface.measured_fraction < .75 or max(obs.box.size[:2]) > .55 * length
            or obs.box.size[2] < .65 * box.size[2] or _person_overlap(view, frame)):
        return None

    ray = box.center[:2] - view.observer[:2]
    ray = ray / max(1e-6, np.linalg.norm(ray))
    axis = axes(box.yaw)[:2, np.argmax(box.size[:2])]
    if abs(ray @ axis) < .93 or (box.center[:2] - obs.box.center[:2]) @ ray < .22 * length:
        return None
    depth = (base.xyz[:, :2] - obs.box.center[:2]) @ ray
    for other in frame.observations:
        if (other.local_id == obs.local_id or other.box is None or other.box.partial
                or max(other.box.size) > .30 or not _separate_masks(obs, other)):
            continue
        offset = other.box.center - obs.box.center
        gap = offset[:2] @ ray
        if (not max(.12, .45 * length) <= gap <= 1.2 * length
                or np.linalg.norm(offset[:2] - gap * ray) > .11 or abs(offset[2]) > box.size[2]):
            continue
        keep = depth <= .5 * gap
        if (not .54 <= np.mean(keep) <= .86 or np.mean(np.abs(depth - .5 * gap) < .13 * gap) > .09
                or np.count_nonzero(base.measured & keep) < 16 or np.count_nonzero(base.measured & ~keep) < 10):
            continue

        # Reuse the front end's raw-depth, frame-boundary and voxel checks
        # only for a spatially plausible neighbour, not for every association.
        neighbours = _views(replace(frame, observations=[other]), config)
        if (not neighbours or not _clear_view(neighbours[0]) or _person_overlap(neighbours[0], frame)
                or neighbours[0].surface.measured_count < 10):
            continue
        front = _subset(base, keep)
        rear = _subset(base, ~keep)
        if (_mutual_overlap(front, view.surface, .07, measured=True) >= .65
                and _mutual_overlap(rear, neighbours[0].surface, .065, measured=True) >= .45):
            return front, rear.xyz
    return None
