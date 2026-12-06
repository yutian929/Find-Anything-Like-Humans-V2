"""Depth-supported 2D prompts; historical instance geometry stays unchanged."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch


def shrink_reference_box(obb, points_world, *, min_points=20, padding=.02, min_extent=.01):
    """Move each face inward using reference bounds, without modifying the stored OBB.

    Outside points protect only the corresponding face. Padding is applied only
    to inward-moving faces and is clamped at their original positions.
    """
    points = np.asarray(points_world)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < min_points:
        return obb
    local = (points - obb.center) @ obb.axes.T
    lower, upper = local.min(axis=0), local.max(axis=0)
    original_low, original_high = -obb.extent * .5, obb.extent * .5
    low = np.where(lower > original_low,
                   np.maximum(original_low, lower - padding), original_low)
    high = np.where(upper < original_high,
                    np.minimum(original_high, upper + padding), original_high)
    # A flat or undersupported dimension must not collapse the prompt volume.
    thin = high - low < min_extent
    low = np.where(thin, original_low, low)
    high = np.where(thin, original_high, high)
    if np.array_equal(low, original_low) and np.array_equal(high, original_high):
        return obb
    return replace(obb, center=obb.center + ((low + high) * .5) @ obb.axes,
                   axes=obb.axes.copy(), extent=high - low)


@torch.inference_mode()
def tighten_global_boxes(points_world, boxes, obbs, *, min_points=20,
                         padding=2., min_side=6.):
    """Scan each projected ROI and read all GPU bounds/counts back together.

    points_world is the existing organized world XYZ tensor (or CPU array).
    No point compaction/nonzero, 3D fitting, or per-instance GPU synchronization.
    """
    result = np.asarray(boxes, np.float32).copy()
    if not len(result):
        return result
    points = torch.as_tensor(points_world)
    height, width = points.shape[:2]
    packed = np.asarray([[obb.center, *obb.axes, obb.extent * .5]
                         for obb in obbs], dtype=np.float32)
    geometry = torch.as_tensor(packed, device=points.device)
    rows = []
    use_matmul = not points.is_cuda or not torch.backends.cuda.matmul.allow_tf32
    with torch.autocast(device_type=points.device.type, enabled=False):
        for index, box in enumerate(result):
            left, top = np.clip(np.floor(box[:2]).astype(int), [0, 0], [width, height])
            right, bottom = np.clip(np.floor(box[2:]).astype(int) + 1,
                                    [0, 0], [width, height])
            if right <= left or bottom <= top:
                rows.append(torch.zeros(5, device=points.device))
                continue
            delta = points[top:bottom, left:right] - geometry[index, 0]
            axes = geometry[index, 1:4]
            if use_matmul:
                local = delta @ axes.T
            else:
                # Preserve float32 OBB boundaries when the model enables TF32.
                local = torch.stack([
                    delta[..., 0] * axes[k, 0] + delta[..., 1] * axes[k, 1]
                    + delta[..., 2] * axes[k, 2] for k in range(3)], dim=-1)
            inside = (local.abs() <= geometry[index, 4] + 1e-6).all(dim=-1)
            columns, lines = inside.any(dim=0), inside.any(dim=1)
            xs = torch.arange(left, right, device=points.device)
            ys = torch.arange(top, bottom, device=points.device)
            rows.append(torch.stack((
                torch.where(columns, xs, width).amin(),
                torch.where(lines, ys, height).amin(),
                torch.where(columns, xs, -1).amax(),
                torch.where(lines, ys, -1).amax(),
                inside.sum(),
            )))
    bounds = torch.stack(rows).cpu().numpy()
    low = np.maximum(bounds[:, :2] - padding, result[:, :2])
    high = np.minimum(bounds[:, 2:4] + padding, result[:, 2:4])
    usable = (bounds[:, 4] >= min_points) & ((high - low) >= min_side).all(axis=1)
    result[usable] = np.concatenate((low, high), axis=1)[usable]
    return result
