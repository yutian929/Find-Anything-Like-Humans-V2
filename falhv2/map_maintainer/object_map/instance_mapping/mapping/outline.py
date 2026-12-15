"""Estimate only a box edge when a planar mask runs into a depth blind region."""

from dataclasses import replace

import numpy as np

from ..frontend.rgbd import camera_rays
from .shape import axes


def outline_height(obs, frame):
    box = obs.box
    if (box.partial or obs.mask_cells is None or len(obs.pixels) < 160
            or min(box.size[:2]) > .115 or max(box.size[:2]) < .45 or box.size[2] < .30):
        return None
    h, w = frame.raw_depth.shape
    left, top, right, bottom = obs.mask_bbox
    if min(left, top, w - right, h - bottom) < 3 or min(right - left, bottom - top) < 32:
        return None
    row = int(obs.pixels.min()) // w
    gap = row - top
    if not 8 <= gap <= .45 * (bottom - top):
        return None
    # Never extend over a visible second surface or a person. Test the full
    # missing band rather than only the measured pixels of the detection.
    region = np.s_[top:row, left:right]
    raw = frame.raw_depth[region]
    if (np.mean(np.isfinite(raw) & (raw > .1)) > .10
            or (frame.person_mask is not None and frame.person_mask[region].any())):
        return None
    columns = (w + 7) // 8
    if obs.mask_cells.size != columns * ((h + 7) // 8):
        return None
    grid = obs.mask_cells.reshape(-1, columns)[top//8:(row+7)//8, left//8:(right+7)//8]
    if np.min(grid.mean(axis=1)) < .60:
        return None
    pose = frame.T_map_camera
    origin = pose[:3, 3]
    normal = axes(box.yaw)[:, int(np.argmin(box.size[:2]))]
    distance = (box.center - origin) @ normal
    if abs(distance) < 2.:
        return None
    # Only estimate the height of the outline. Never insert a point into
    # the map or use an extrapolated depth as evidence of presence.
    u = np.linspace(.2, .8, 5) * (right - left) + left
    rays = camera_rays(u, np.full_like(u, top), frame.K) @ pose[:3, :3].T
    divisor = rays @ normal
    if np.any(np.sign(distance) * divisor < .60):
        return None
    z = origin[2] + distance * rays[:, 2] / divisor
    upper = float(np.median(z))
    increase = upper - box.center[2] - .5 * box.size[2]
    if np.ptp(z) > .12 or not .035 < increase <= min(.45, .85 * box.size[2]):
        return None
    return upper


def extend_outline(box, previous, current):
    """Require agreement over two views and leave the lower edge unchanged."""
    if previous is None or current is None or abs(previous - current) > .05 or box.partial:
        return box
    delta = min(previous, current) - box.center[2] - .5 * box.size[2]
    if not .035 < delta <= min(.45, .95 * box.size[2]):
        return box
    extension = np.array([0., 0., delta])
    return replace(box, center=box.center + .5 * extension, size=box.size + extension)
