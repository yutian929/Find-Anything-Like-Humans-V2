"""Constrain relative depth from completion to a locally measured surface."""
from dataclasses import replace
import numpy as np

from .rgbd import camera_rays


def _plane_extension(obs, normal, anchor, offset, raw, guide, mask, people, K, pose, limits):
    """Only fill a blind strip inside a well observed upright mask."""
    left, top, right, bottom = obs.mask_bbox
    h, w = raw.shape
    end = int(obs.pixels.min()) // w
    if (obs.box.partial or min(left, top, w-right, h-bottom) < 3
            or not 6 <= end-top <= .45*(bottom-top) or min(right-left, bottom-top)<30):
        return None
    band = np.s_[top:end, left:right]
    z = raw[band]
    valid = np.isfinite(z) & (z > .10)
    selected = mask[band]
    # A slanted upper contour may occupy only a few pixels of the first row.
    # Require broad support in the band, not a rectangular mask.
    coverage = np.mean(selected, axis=1)
    if (np.mean(valid) > .08 or coverage.mean() < .65 or (coverage >= .5).mean() < .75
            or (people is not None and people[band].any())):
        return None
    y, x = np.nonzero(selected & ~valid & (coverage[:, None] >= .25))
    u, v = x+left, y+top
    depth = guide[v, u] + offset
    rays = camera_rays(u, v, K) @ pose[:3, :3].T
    dot = rays @ normal
    good = np.isfinite(depth) & (depth>limits[0]) & (depth<limits[1]) & (dot*np.sign(anchor)>.55)
    error = depth*dot - anchor
    good &= np.abs(error) <= .070
    if good.sum() < 64 or good.mean() < .70:
        return None
    indices = np.flatnonzero(good)
    count = min(len(indices), len(obs.xyz)//2, int(len(obs.xyz)*len(y)/(max(1,bottom-end)*(right-left))))
    if count < 12:
        return None
    indices = indices[np.linspace(0, len(indices)-1, count, dtype=int)]
    # Both the actual silhouette and repaired range must support the extrapolation.
    sample = depth[indices] - .55*error[indices]/dot[indices]
    points = pose[:3, 3] + rays[indices]*sample[:, None]
    z_top = np.quantile(points[:, 2], .98)
    gain = z_top - obs.box.center[2] - .5*obs.box.size[2]
    if not .035 < gain <= min(.45, .85*obs.box.size[2]):
        return None
    return points.astype(obs.xyz.dtype), (v[indices]*w+u[indices]).astype(obs.pixels.dtype), gain


def _compact_orientation(obs, raw, guide, people, origin):
    """Regularize poorly resolved headings without changing any 3D return."""
    x, y, u, v = obs.mask_bbox
    short, long = sorted((u-x, v-y))
    if len(obs.xyz) < 18 or short < 8 or long > 2*short:
        return obs
    if people is not None and people.ravel()[obs.pixels].any():
        return obs
    depth = raw.ravel()[obs.pixels]
    corrected = guide.ravel()[obs.pixels]
    consistent = np.abs(corrected-depth) < .055+.012*depth
    if consistent.sum() < max(16, .55*len(depth)):
        return obs
    ray = obs.box.center[:2]-origin[:2]
    if np.linalg.norm(ray) < .60:
        return obs
    yaw = (np.arctan2(ray[1], ray[0]) % np.pi) - np.pi/2
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    local = obs.xyz @ rotation
    low, high = local.min(axis=0), local.max(axis=0)
    center = ((low+high)*.5) @ rotation.T
    box = replace(obs.box, center=center.astype('f'), size=np.maximum(high-low, .01).astype('f'), yaw=yaw)
    return replace(obs, box=box)


def fuse_observation(obs, raw, guide, mask, people, rgb, K, pose, limits):
    """Use a local offset, never a camera-wide calibration from a single mask."""
    size = obs.box.size
    if guide is None or obs.box.partial:
        return obs
    if max(size) <= .25:
        return _compact_orientation(obs, raw, guide, people, pose[:3, 3])
    if (len(obs.xyz) < 150 or max(size[:2]) < .45
            or size[2] < .30 or min(size[:2]) > .115):
        return obs
    origin = pose[:3, 3]
    yaw = obs.box.yaw
    normal = (np.array([-np.sin(yaw), np.cos(yaw), 0.]) if size[0] > size[1]
              else np.array([np.cos(yaw), np.sin(yaw), 0.]))
    anchor = (obs.box.center-origin) @ normal
    if abs(anchor) < 2.60:
        return obs
    z = raw.ravel()[obs.pixels]
    inferred = guide.ravel()[obs.pixels]
    valid = (np.isfinite(inferred) & (inferred > limits[0]) & (inferred < limits[1])
             & np.isfinite(z) & (z>limits[0]) & (z<limits[1]))
    if people is not None:
        valid &= ~people.ravel()[obs.pixels].astype(bool)
    if valid.sum() < .75*len(z):
        return obs
    offset = np.median(z[valid]-inferred[valid])
    if abs(offset) > min(.18, .025+.025*np.median(z[valid])):
        return obs
    delta = inferred+offset-z
    aligned = valid & (np.abs(delta)<.080)
    if aligned.sum() < .80*len(z):
        return obs
    xyz = obs.xyz.copy()
    rays = (xyz[aligned] - origin)/z[aligned, None]
    # Adjust only where agreement improves the local plane. Limit the displacement.
    shift = np.clip(.62*delta[aligned], -.032, .032)
    adjusted = xyz[aligned]+rays*shift[:, None]
    improve = np.abs((adjusted-origin) @ normal-anchor) < np.abs((xyz[aligned]-origin) @ normal-anchor)
    xyz[np.flatnonzero(aligned)[improve]] = adjusted[improve]
    out = replace(obs, xyz=xyz)
    extra = _plane_extension(obs, normal, anchor, offset, raw, guide, mask, people, K, pose, limits)
    if extra is None:
        return out
    points, pixels, gain = extra
    add = np.array([0., 0., gain], dtype=obs.box.size.dtype)
    box = replace(obs.box, center=obs.box.center+.5*add, size=obs.box.size+add)
    return replace(out, xyz=np.concatenate([xyz,points]), pixels=np.r_[obs.pixels,pixels],
                   colors=np.concatenate([obs.colors,rgb.reshape(-1,3)[pixels]]), box=box)
