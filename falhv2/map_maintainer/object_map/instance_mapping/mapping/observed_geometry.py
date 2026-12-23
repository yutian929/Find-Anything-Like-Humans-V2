"""Build measured observation surfaces and project occlusion-aware evidence into a camera."""

from dataclasses import replace

import numpy as np

from ..models import Box
from .outline import outline_height
from .reference_features import _normalized
from .shape import axes, connected_horizontal_extent, split_depth_layers
from .track_state import _Projected, _Surface, _View


def matches_measured_patch(parent, child, *, radius, min_overlap):
    """Require spatial and colour agreement with a single measured surface."""
    if child.measured_count < 20 or child.measured_fraction < .65:
        return False
    rows = np.flatnonzero(child.measured)[::max(1, (child.measured_count + 191) // 192)]
    points = child.xyz[rows]
    distances, indices = parent.measured_tree.query(points, distance_upper_bound=radius)
    supported = np.isfinite(distances)
    if supported.mean() < min_overlap:
        return False
    nearest = indices[supported]
    # Reject adjacent panels even when they have identical color and label.
    offsets = parent.measured_xyz[nearest] - points[supported]
    if np.linalg.norm(np.median(offsets, axis=0)) > .018:
        return False
    colors = parent.colors[parent.measured][nearest].astype(np.int16)
    return np.median(np.max(np.abs(colors - child.colors[rows[supported]]), axis=1)) <= 32


def _voxel_rows(xyz, measured, voxel_m):
    keys = np.floor(xyz / voxel_m).astype(np.int32)
    if len(keys) <= 1:
        return np.arange(len(keys))
    # Pack the three signed voxel coordinates and the measurement priority
    # into one stable sort. Equal voxels retain the first measured point.
    bias = 1 << 19
    if keys.min() < -bias or keys.max() >= bias:
        x, y, z = keys.T
        order = np.lexsort((~measured, z, y, x))
        ordered = keys[order]
        first = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    else:
        x, y, z = keys.T.astype(np.int64)
        cells = (x << 40) | ((y + bias) << 20) | (z + bias)
        order = np.argsort((cells << 1) | ~measured, kind="stable")
        ordered = cells[order]
        first = np.r_[True, ordered[1:] != ordered[:-1]]
    return order[first]


def _voxel_indices(xyz, measured, voxel_m, limit):
    rows = _voxel_rows(xyz, measured, voxel_m)
    if len(rows) > limit:
        rows = rows[(np.arange(limit) * len(rows)) // limit]
    return rows


def _cells(pixels, width):
    y, x = np.divmod(pixels, width)
    return y // 8 * ((width + 7) // 8) + x // 8


def _depth_layer(z, measured, observation, intrinsics):
    """Return all points, a supported layer's indices, or no usable layer."""
    x0, y0, x1, y1 = observation.mask_bbox
    angular_span = max((x1 - x0) / intrinsics[0, 0], (y1 - y0) / intrinsics[1, 1])
    if np.ptp(z) <= max(0.24, 1.4 * angular_span * np.mean(z)):
        return slice(None)

    order = np.argsort(z)
    depth = z[order]
    median = depth[len(depth) // 2]
    core = max(1, len(depth) // 30)
    span = depth[-core - 1] - depth[core]
    if span <= max(0.24, 1.4 * angular_span * median):
        return slice(None)
    gaps = np.diff(depth)
    cut = int(np.argmax(gaps)) + 1
    if gaps[cut - 1] < max(0.08, 0.045 + 0.023 * median, 0.14 * span):
        return slice(None)

    near, far = order[:cut], order[cut:]
    near_measured, far_measured = measured[near].sum(), measured[far].sum()
    near_agreement, far_agreement = near_measured / len(near), far_measured / len(far)
    # Well measured surfaces on both sides can be real geometry seen through
    # an occlusion. A depth hole alone is insufficient to remove either side.
    if min(near_agreement, far_agreement) >= 0.55:
        return slice(None)
    if near_measured >= 6 and near_agreement >= 0.60 and far_agreement <= 0.48:
        return near
    if far_measured >= 6 and far_agreement >= 0.60 and near_agreement <= 0.48:
        return far
    return None


def _views(frame, config):
    height, width = frame.raw_depth.shape
    cell_count = ((height + 7) // 8) * ((width + 7) // 8)
    camera = frame.T_map_camera
    result = []
    for observation in frame.observations:
        box = observation.box
        if (box is None or not np.isfinite(box.center).all() or not np.isfinite(box.size).all()
                or not np.isfinite(box.yaw) or np.any(np.asarray(box.size) < 0)):
            continue
        x0, y0, x1, y1 = observation.mask_bbox
        if not box.partial and min(x0, y0, width - x1, height - y1) < 3:
            box = replace(box, partial=True)
            observation = replace(observation, box=box)
        valid = (np.isfinite(observation.xyz).all(axis=1) & (observation.pixels >= 0)
                 & (observation.pixels < height * width))
        if valid.all():
            xyz, pixels, colors = observation.xyz, observation.pixels, observation.colors
        else:
            xyz, pixels, colors = observation.xyz[valid], observation.pixels[valid], observation.colors[valid]
        if len(xyz) < 4:
            continue
        z = (xyz - camera[:3, 3]) @ camera[:3, 2]
        depth = frame.raw_depth.ravel()[pixels]
        measured = (np.isfinite(depth) & (depth > 0.10) & (np.abs(depth - z) <= 0.05 + 0.018 * z))
        layer = _depth_layer(z, measured, observation, frame.K)
        if layer is None:
            continue
        trimmed = isinstance(layer, np.ndarray)
        if trimmed:
            xyz, colors = xyz[layer], colors[layer]
            pixels, measured = pixels[layer], measured[layer]
        connected = connected_horizontal_extent(xyz, measured, box)
        if connected is None:
            continue
        trimmed_extent = isinstance(connected, np.ndarray)
        if trimmed_extent:
            xyz, colors = xyz[connected], colors[connected]
            pixels, measured = pixels[connected], measured[connected]
        selected = _voxel_indices(xyz, measured, config.voxel_m, config.observation_points)
        # A few measured voxels at one tip of a rejected mask cannot
        # represent that observation or keep a neighboring track present.
        if trimmed and len(selected) < 12:
            y, x = np.divmod(pixels, width)
            if max(np.ptp(x), np.ptp(y)) < 0.22 * max(x1 - x0, y1 - y0):
                continue
        surface = _Surface(xyz[selected], colors[selected], measured[selected])
        if max(box.size) >= .80 and split_depth_layers(surface, camera[:3, 3]):
            continue
        if trimmed or trimmed_extent:
            box = _fit_box(surface, box.yaw, box.partial)
            observation = replace(observation, box=box, xyz=xyz, colors=colors, pixels=pixels)
        cell_support = np.zeros(cell_count, dtype=bool)
        cell_support[_cells(pixels, width)] = True
        if trimmed_extent:
            y, x = np.divmod(pixels, width)
            bounds = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
            observation = replace(observation, mask_bbox=bounds, mask_cells=cell_support)
        outline = outline_height(observation, frame) if config.silhouette_bounds else None
        result.append(_View(observation, surface, cell_support, _normalized(observation.feature),
                            camera[:3, 3], camera[:3, 2].copy(), outline))
    return result


def _order_depth_pixels(pixels, depth):
    """Stable ascending (pixel, optical range) order for positive finite depths."""
    # Positive IEEE floats sort in the same order as their unsigned bit
    # patterns. Sorting one 64-bit key allows a radix sort on integer arrays.
    # Resolve sub-float32 differences using the original range precision.
    keys = (pixels.astype(np.int64) << 32) | depth.astype(np.float32).view(np.uint32)
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    ties = np.flatnonzero(ordered[1:] == ordered[:-1])
    if len(ties) and np.any(depth[order[ties]] > depth[order[ties + 1]]):
        return np.lexsort((depth, pixels))
    return order


def _project(surface, frame):
    camera = frame.T_map_camera
    xyz = (surface.xyz - camera[:3, 3]) @ camera[:3, :3]
    z = xyz[:, 2]
    # Avoid gathering a copy of all points when the entire surface is in front.
    front = None if z.min() > .08 else np.flatnonzero(z > .08)
    visible_xyz = xyz if front is None else xyz[front]
    xy = visible_xyz @ frame.K[:2].T / visible_xyz[:, 2:3]
    height, width = frame.raw_depth.shape
    inside = ((xy[:, 0] >= 0.0) & (xy[:, 0] < width - 0.5)
              & (xy[:, 1] >= 0.0) & (xy[:, 1] < height - 0.5))
    if inside.all():
        u, v = np.rint(xy).astype(np.intp).T
        rows = front
    else:
        u, v = np.rint(xy[inside]).astype(np.intp).T
        rows = np.flatnonzero(inside) if front is None else front[inside]
    px = v * width + u
    if not len(px):
        return _EMPTY_PROJECTION
    order = _order_depth_pixels(px, z if rows is None else z[rows])
    sorted_pixels = px[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_pixels[1:] != sorted_pixels[:-1]
    rows = order[first] if rows is None else rows[order[first]]
    px = sorted_pixels[first]
    return _Projected(px, _cells(px, width), z[rows], surface.measured[rows], rows)


_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T.astype(bool)


_EMPTY_PROJECTION = _Projected(np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp),
                               np.empty(0), np.empty(0, dtype=bool), np.empty(0, dtype=np.intp))


def _projections(tracks, frame):
    if not tracks:
        return {}
    lower = np.stack([track.surface.lower for track in tracks])
    upper = np.stack([track.surface.upper for track in tracks])
    bounds = np.where(_CORNERS, upper[:, None], lower[:, None])
    camera = frame.T_map_camera
    points = (bounds - camera[:3, 3]) @ camera[:3, :3]
    depth = points[..., 2]
    horizontal, vertical = np.moveaxis(points @ frame.K[:2].T, -1, 0)
    height, width = frame.raw_depth.shape
    # Each pinhole frustum plane is linear in camera coordinates. Only reject
    # when every corner of the surface envelope lies outside the same plane.
    visible = ((depth > 0.08).any(axis=1) & (horizontal >= 0).any(axis=1) &
               (vertical >= 0).any(axis=1) & (horizontal < (width - 0.5) * depth).any(axis=1) &
               (vertical < (height - 0.5) * depth).any(axis=1))
    return {track.local_track_id: _project(track.surface, frame) if inside else _EMPTY_PROJECTION
            for track, inside in zip(tracks, visible)}


def _fit_box(surface, yaw, partial, *, upright=False):
    rotation = axes(yaw)
    local = surface.xyz @ rotation
    if upright:
        # Keep the same measured footprint during both heading review and
        # subsequent fusion. Completed samples can still support the top.
        lower, upper = np.empty((2, 3))
        lower[:2], upper[:2] = np.quantile(local[surface.measured, :2], (.015, .985), axis=0)
        lower[2], upper[2] = np.quantile(local[:, 2], (.01, .99))
    elif len(local) >= 100:
        lower, upper = np.quantile(local, [0.01, 0.99], axis=0)
    else:
        lower, upper = local.min(axis=0), local.max(axis=0)
    center = ((lower + upper) * 0.5) @ rotation.T
    return Box(center, np.maximum(upper - lower, 0.01), yaw, partial)


def _box_support(xyz, box, padding):
    return (np.abs((xyz - box.center) @ axes(box.yaw)) <= box.size * 0.5 + padding).all(axis=1)


def _subset(surface, keep):
    return _Surface(surface.xyz[keep], surface.colors[keep], surface.measured[keep])


def _translated(surface, offset):
    return _Surface(surface.xyz + offset, surface.colors, surface.measured)


def _different_surface_color(first, second):
    a, b = first.color_chroma, second.color_chroma
    if a is None or b is None:
        return False
    red_a, red_b = a[0] - a[1], b[0] - b[1]
    return max(np.abs(a - b)) > 0.075 or (abs(red_a - red_b) > 0.075 and max(red_a, red_b) > 0.135)


def _mutual_overlap(reference, current, radius, offset=None, *, measured=False):
    """Fraction of the less well explained surface under a translation."""
    if measured:
        a, b = reference.measured_xyz, current.measured_xyz
        atree, btree = reference.measured_tree, current.measured_tree
    else:
        a, b = reference.xyz, current.xyz
        atree, btree = reference.tree, current.tree
    if not len(a) or not len(b):
        return 0.0
    if offset is not None:
        a, b = a + offset, b - offset
    forward = atree.query(b, distance_upper_bound=radius)[0]
    reverse = btree.query(a, distance_upper_bound=radius)[0]
    return min(np.isfinite(forward).mean(), np.isfinite(reverse).mean())


def _free_space(surface, observation, frame, *, measured_only=True):
    """Return older points contradicted by currently visible sensor rays."""
    pose = frame.T_map_camera
    points = (surface.xyz - pose[:3, 3]) @ pose[:3, :3]
    depth = points[:, 2]
    if not measured_only and depth.min() > .08:
        rows = None
        visible = points
    else:
        rows = np.flatnonzero((depth > .08) & (surface.measured | (not measured_only)))
        visible = points[rows]
    xy = np.rint((visible @ frame.K[:2].T) / visible[:, 2:3]).astype(np.intp)
    height, width = frame.raw_depth.shape
    x, y = xy.T
    inside = (x > 0) & (y > 0) & (x + 1 < width) & (y + 1 < height)
    rows = np.flatnonzero(inside) if rows is None else rows[inside]
    x, y = x[inside], y[inside]
    # The centre is part of the minimum. Skip the eight other reads for
    # locations where this one sample already rules out free space.
    threshold = depth[rows] + 0.055 + 0.020 * depth[rows]
    candidate = frame.raw_depth[y, x] > threshold
    if frame.person_mask is not None:
        candidate &= ~frame.person_mask[y, x]
    if not candidate.any():
        return rows[:0]
    rows, x, y = rows[candidate], x[candidate], y[candidate]
    # A whole pixel neighborhood needs to see behind the model. Depth holes
    # and nearer surfaces at silhouettes then supply no negative evidence.
    background = np.minimum.reduce([frame.raw_depth[y + dy, x + dx]
                                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    free = np.isfinite(background) & (background > threshold[candidate])
    rows = rows[free]
    if not len(rows):
        return rows
    supported = observation.tree.query(surface.xyz[rows], distance_upper_bound=0.046)[0]
    return rows[~np.isfinite(supported)]


def _clear_view(view):
    return (not view.observation.box.partial and view.surface.measured_count >= 8
            and view.surface.measured_fraction >= 0.55)


def _visible_outside_mask(surface, view, frame):
    """Find prior points visibly beyond the current silhouette, excluding occluders."""
    p = _project(surface, frame)
    if len(p.rows) < 0.72 * len(surface.xyz):
        return np.empty(0, dtype=np.intp)
    height, width = frame.raw_depth.shape
    y, x = np.divmod(p.pixels, width)
    inside = (x > 0) & (x + 1 < width) & (y > 0) & (y + 1 < height)
    rows, x, y = p.rows[inside], x[inside], y[inside]
    depth = p.depth[inside]
    saved = frame.raw_depth[y, x]
    tolerance = 0.027 + 0.013 * depth
    valid = np.isfinite(saved) & (saved > 0.10)
    occluded = valid & (saved < depth - tolerance)
    if frame.person_mask is not None:
        occluded |= frame.person_mask[y, x]
    if np.mean(valid) < 0.72 or np.mean(occluded) > 0.23:
        return np.empty(0, dtype=np.intp)
    x0, y0, x1, y1 = view.observation.mask_bbox
    outside_box = (x < x0 - 3) | (x >= x1 + 3) | (y < y0 - 3) | (y >= y1 + 3)
    outside_mask = ~view.observation.mask_cells[p.cells[inside]]
    return rows[valid & ~occluded & outside_box & outside_mask]
