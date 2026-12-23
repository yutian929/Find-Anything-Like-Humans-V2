"""Detect depth stretched along a grazing line of sight."""

import numpy as np

from .shape import axes


def hollow_grazing_panel(obs, frame):
    """A thin panel seen almost edge-on needs support across its interior.

    An occluding edge and distant returns can lie on the same vertical plane.
    Sampling their bounding rectangle or just the 1D depth histogram misses
    a blind strip bridged by a handful of points near the top and bottom.
    """
    box = obs.box
    major = int(box.size[1] > box.size[0])
    length, thickness = box.size[major], box.size[1 - major]
    if (length < 1.15 or thickness > min(.26, .18 * length)
            or box.size[2] < .85 or len(obs.xyz) < 80):
        return False

    tangent = axes(box.yaw)[:2, major]
    pose = frame.T_map_camera
    ray = box.center[:2] - pose[:2, 3]
    distance = np.linalg.norm(ray)
    if distance < 2.5 or abs(ray @ tangent) < .955 * distance:
        return False

    local = obs.xyz - box.center
    u = local[:, :2] @ tangent / length + .5
    v = local[:, 2] / box.size[2] + .5
    valid = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    cols = np.minimum((u[valid] * 8).astype(int), 7)
    rows = np.minimum((v[valid] * 6).astype(int), 5)
    counts = np.bincount(8 * rows + cols, minlength=48).reshape(6, 8)
    # A broad unsupported interior is unsafe to interpolate, even when
    # the ranges on either edge agree perfectly with the depth sensor.
    supported = counts >= max(1, len(u) // 200)
    interior = supported[1:-1, 2:-2]
    # A stereo depth ramp across a dark surface can look planar in 3D.
    # Cross-check only very oblique, unevenly populated panels. Remove the
    # per-mask range offset so a uniform completion bias is harmless.
    if (supported.sum() <= 37 and abs(ray @ tangent) >= .97 * distance
            and getattr(frame, "depth_hint", None) is not None):
        raw = frame.raw_depth.ravel()[obs.pixels]
        guide = frame.depth_hint.ravel()[obs.pixels]
        paired = (raw > .1) & np.isfinite(raw) & (guide > .1) & np.isfinite(guide)
        if frame.person_mask is not None:
            paired &= ~frame.person_mask.ravel()[obs.pixels].astype(bool)
        if paired.sum() >= .65 * len(u):
            residual = raw[paired] - guide[paired]
            residual -= np.median(residual)
            if np.mean(np.abs(residual) > .15) >= .36:
                return True
    if supported.sum() > 34 or interior.sum() > 9:
        return False

    # Check the missing cells from the actual camera. A closer foreground
    # (including a person) explains a hole without invalidating the panel.
    row, col = np.nonzero(~interior)
    samples = np.tile(box.center.astype(float), (len(row), 1))
    samples[:, :2] += (((col + 2.5) / 8 - .5) * length)[:, None] * tangent
    samples[:, 2] += ((row + 1.5) / 6 - .5) * box.size[2]
    optical = (samples - pose[:3, 3]) @ pose[:3, :3]
    z = optical[:, 2]
    x, y = np.rint((optical @ frame.K[:2].T) / z.clip(.1)[:, None]).astype(int).T
    h, w = frame.raw_depth.shape
    visible = (z > .1) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    if visible.sum() < .65 * len(row):
        return False
    x, y, z = x[visible], y[visible], z[visible]
    depth = frame.raw_depth[y, x]
    unsupported = ~np.isfinite(depth) | (depth <= .1) | (depth - z > .10 + .02 * z)
    if frame.person_mask is not None:
        unsupported &= ~frame.person_mask[y, x].astype(bool)
    return unsupported.mean() >= .60
