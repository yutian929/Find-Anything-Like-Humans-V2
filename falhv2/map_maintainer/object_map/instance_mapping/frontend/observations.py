"""Adapt ZMQ front-end observations for instance tracking."""

from dataclasses import replace

import cv2
import numpy as np

from ..models import Box, Observation


def trim_range_tail(obs, origin, raw, guide):
    """Trim long, poorly supported depth tails without substituting predicted points."""
    box = obs.box
    if guide is None or len(obs.xyz) < 24 or box.partial or max(box.size[:2]) < .32:
        return obs
    ray = box.center - origin
    distance = np.linalg.norm(ray)
    if distance < 3.:
        return obs
    ray = ray / distance
    side = np.array([-ray[1], ray[0], 0.])
    side /= max(np.linalg.norm(side), 1e-6)
    basis = np.stack([side, np.cross(ray, side), ray], axis=1)
    local = (obs.xyz - origin) @ basis
    width, height, length = np.ptp(local, axis=0)
    extent = max(width, height)
    if length < max(.40, 1.35 * extent):
        return obs
    # A slanted surface has real depth variation across its silhouette.
    centered = local - local.mean(axis=0)
    z = centered[:, 2]
    slope = np.linalg.lstsq(centered[:, :2], z, rcond=None)[0]
    residual = np.std(z - centered[:, :2] @ slope)
    if residual < min(.52 * np.std(z), .02 + .002 * distance**2):
        return obs
    predicted = guide.ravel()[obs.pixels]
    valid = np.isfinite(predicted) & (predicted > 0)
    if valid.sum() < .8 * len(predicted):
        return obs
    lo, hi = np.quantile(predicted[valid], [.1, .9])
    if hi - lo > .65 * length:
        return obs
    # Keep only measured returns near a populated range mode. Require most
    # of the silhouette to survive, including both transverse dimensions.
    depth = local[:, 2]
    radius = min(.32, max(.09, .52 * extent))
    ordered = np.sort(depth)
    counts = np.searchsorted(ordered, ordered + 2 * radius, 'right') - np.arange(len(depth))
    start = int(counts.argmax())
    end = start + int(counts[start])
    keep = (depth >= ordered[start]) & (depth <= ordered[end-1])
    if keep.mean() < .50 or keep.all() or np.any(np.ptp(local[keep, :2], axis=0) < .72 * np.array([width, height])):
        return obs
    sensor = raw.ravel()[obs.pixels]
    consistent = valid & (np.abs(predicted - sensor) < .06 + .04 * sensor)
    if consistent[keep].mean() < .6 or consistent[keep].mean() < consistent[~keep].mean():
        return obs
    return refit_subset(obs, keep)


def refit_subset(obs, keep):
    """Update measured extents at the original heading, retaining the RGB mask."""
    box = obs.box
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    points = obs.xyz[keep]
    coords = points @ rotation
    low, high = coords.min(axis=0), coords.max(axis=0)
    fitted = replace(box, center=(((low + high) / 2) @ rotation.T).astype('f'),
                     size=np.maximum(high - low, .01).astype('f'))
    return replace(obs, xyz=points, colors=obs.colors[keep], pixels=obs.pixels[keep], box=fitted)


def select_measured_plane(obs, camera_origin):
    """Reject scattered returns on a distant upright plane. Never move or synthesize a point."""
    box = obs.box
    if (len(obs.xyz) < 180 or max(box.size[:2]) < .45 or box.size[2] < .30
            or min(box.size[:2]) > .90 * max(box.size[:2])):
        return obs
    distance = np.linalg.norm(box.center - camera_origin)
    if distance < 2.6:
        return obs
    xy = obs.xyz[:, :2].astype(np.float64)
    centered = xy - xy.mean(axis=0)
    # Stereo range uncertainty grows approximately quadratically. Fit orientation twice,
    # excluding distant outliers on the second pass, then select actual sensor samples.
    broad = min(.13, .025 + .0035 * distance**2)
    for ratio in (.20, .10):
        values, vectors = np.linalg.eigh(centered.T @ centered)
        if values[0] > ratio * values[1]:
            return obs
        normal = vectors[:, 0]
        offsets = xy @ normal
        error = np.abs(offsets - np.median(offsets))
        core = xy[error <= broad]
        if len(core) < .78 * len(xy):
            return obs
        centered = core - core.mean(axis=0)
    keep = error <= min(.050, .022 + .00085 * distance**2)
    if keep.all() or keep.sum() < max(110, .36 * len(xy)):
        return obs
    tangent = np.array([normal[1], -normal[0]])
    coords = np.column_stack((xy @ tangent, offsets, obs.xyz[:, 2]))
    low, high = np.min(coords[keep], axis=0), np.max(coords[keep], axis=0)
    span = high - low
    # Preserve the observed footprint and require support throughout the surface, not
    # just a narrow cross-section through a non-planar object.
    if (span[0] < .85 * max(box.size[:2]) or span[2] < .85 * box.size[2]
            or min(span[0], span[2]) < 3 * span[1]):
        return obs
    grid = np.clip(((coords[keep] - low)[:, [0, 2]] * (4 / span[[0, 2]])).astype(int), 0, 3)
    if np.count_nonzero(np.bincount(grid[:, 0] + 4 * grid[:, 1]) >= 3) < 12:
        return obs
    center = (low + high) / 2
    center[:2] = center[0] * tangent + center[1] * normal
    yaw = (np.arctan2(tangent[1], tangent[0]) + np.pi/2) % np.pi - np.pi/2
    fitted = Box(center.astype(np.float32), np.maximum(span, .01).astype(np.float32), float(yaw), box.partial)
    return replace(obs, box=fitted, xyz=obs.xyz[keep], colors=obs.colors[keep], pixels=obs.pixels[keep])


def _voxel_representatives(xyz):
    cells = np.floor(xyz / 0.018).astype(np.int64)
    if len(cells) < 2:
        return np.arange(len(cells))
    # Mixed radix keys preserve lexicographic order. A stable sort retains
    # the first source point even when several pixels fall into one voxel.
    cells -= cells.min(axis=0)
    sx, sy, sz = map(int, cells.max(axis=0) + 1)
    if sx * sy * sz > np.iinfo(np.int64).max:
        return np.unique(cells, axis=0, return_index=True)[1]
    x, y, z = cells.T
    keys = (x * sy + y) * sz + z
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    return order[np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]]


def collect_observations(capture, result):
    height, width = result.ids.shape
    camera = capture.camera
    rotation = camera.target_from_camera[:3, :3]
    origin = camera.target_from_camera[:3, 3]
    row_masks = []
    observations = []
    for item in result.cleaned:
        box = item.box
        if box is None or len(item.xyz) == 0:
            continue
        center = np.asarray(box.center_xyz_m, dtype=np.float32)
        size = np.asarray(box.size_xyz_m, dtype=np.float32)
        if not (np.isfinite(center).all() and np.isfinite(size).all() and np.isfinite(box.yaw_rad)):
            continue
        # CleanInstance retains XYZ but drops the original pixel indices. Recover
        # the exact RGB pixel by inverting the same calibrated depth projection.
        xyz = item.xyz
        keep = _voxel_representatives(xyz)
        if len(keep) > 1050:
            keep = keep[np.linspace(0, len(keep) - 1, 1050, dtype=np.int32)]
        xyz = xyz[keep]
        optical = (xyz - origin) @ rotation
        projected = optical @ camera.K.T
        xy = np.rint(projected[:, :2] / projected[:, 2, None]).astype(np.int32)
        x, y = xy.T
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        xyz, x, y = xyz[valid], x[valid], y[valid]
        if len(xyz) < 4:
            continue
        row = result.detections[item.instance_id - 1]
        mask = result.masks[item.instance_id - 1]
        bounds = cv2.boundingRect(mask.view(np.uint8) if mask.dtype == np.bool_ else mask.astype(np.uint8, copy=False))
        left, top, w, h = bounds
        observations.append(Observation(
            item.instance_id, row['label'], float(row['score']),
            Box(center, np.maximum(size, 0.01), float(box.yaw_rad), bool(item.truncated_image_edges)),
            xyz, result.rgb[y, x], y * width + x, (left, top, left + w, top + h),
        ))
        row_masks.append(np.packbits(mask, axis=None))
    return observations, np.asarray(row_masks, dtype=np.uint8)


def mask_cells(packed, shape):
    height, width = shape
    grid_h, grid_w = (height + 7) // 8, (width + 7) // 8
    if not len(packed):
        return np.empty((0, grid_h * grid_w), dtype=bool)
    if width % 8 == 0:
        # One byte already covers the eight horizontal pixels of a cell.
        rows = packed.reshape(-1, height, grid_w)
        if height % 8:
            rows = np.pad(rows, ((0, 0), (0, grid_h * 8 - height), (0, 0)))
        return rows.reshape(-1, grid_h, 8, grid_w).any(axis=2).reshape(-1, grid_h * grid_w)
    masks = np.unpackbits(packed, axis=1, count=height * width).reshape(-1, height, width)
    padded = np.pad(masks, ((0, 0), (0, grid_h * 8 - height), (0, grid_w * 8 - width)))
    return padded.reshape(-1, grid_h, 8, grid_w, 8).any(axis=(2, 4)).reshape(-1, grid_h * grid_w)
