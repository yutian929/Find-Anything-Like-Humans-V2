"""Fixed-direction Cubify box tightening for SAM2, using reusable frame XYZ."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from falhv2.map_maintainer.object_map.runtime_support.frame_geometry import FrameGeometry


UNIT_CORNERS = np.asarray([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.float32)


@dataclass(frozen=True)
class Sam2BoxPromptResult:
    boxes: np.ndarray
    corners_camera: np.ndarray
    tightened: np.ndarray
    inside_points: np.ndarray
    fallback_reasons: list[str]
    projected_boxes: np.ndarray | None = None


class Sam2BoxPrompter:
    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", True))
        device = str(cfg.get("device", "auto"))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.minimum = float(cfg.get("min_depth_m", 0.1))
        self.maximum = float(cfg.get("max_depth_m", 7.0))
        self.min_points = int(cfg.get("min_points", 20))
        self.min_extent = float(cfg.get("min_extent_m", 0.01))
        self.padding = float(cfg.get("padding_px", 2.0))
        self.quantile_low = float(cfg.get("quantile_low", .05))
        self.quantile_high = float(cfg.get("quantile_high", .95))
        self.quantile_padding = float(cfg.get("quantile_padding_m", .005))
        if (not np.isfinite([self.quantile_low, self.quantile_high, self.quantile_padding]).all()
                or not 0 <= self.quantile_low < self.quantile_high <= 1
                or self.quantile_padding < 0):
            raise ValueError("sam2.box_prompt requires 0 <= quantile_low < quantile_high <= 1 and nonnegative quantile_padding_m")
        if (not np.isfinite([self.minimum, self.maximum, self.min_extent, self.padding]).all()
                or self.minimum < 0 or self.maximum <= self.minimum
                or self.min_points < 1 or self.min_extent < 0 or self.padding < 0):
            raise ValueError("sam2.box_prompt has invalid depth, point-count, extent or padding settings")

    @torch.inference_mode()
    def prepare(self, geometry: FrameGeometry):
        """Upload one organized world point map before Cubify; no RGB packing."""
        if not self.enabled:
            return None
        points = geometry.world
        valid = geometry.valid_depth(minimum=self.minimum, maximum=self.maximum)
        if np.any(geometry.valid & ~valid):
            points = points.copy()
            points[~valid] = np.nan
        return torch.from_numpy(points).to(self.device)

    @torch.inference_mode()
    def build(self, points: torch.Tensor | None, corners_camera: np.ndarray,
              cubify_boxes: np.ndarray, K: np.ndarray, T_map_camera: np.ndarray,
              image_hw: tuple[int, int]) -> Sam2BoxPromptResult:
        count = len(cubify_boxes)
        result = Sam2BoxPromptResult(
            np.asarray(cubify_boxes, np.float32).copy(),
            np.asarray(corners_camera, np.float32).copy(),
            np.zeros(count, bool), np.zeros(count, np.int32),
            ["disabled" if not self.enabled else "invalid_original_box"] * count,
            projected_boxes=np.asarray(cubify_boxes, np.float32).copy(),
        )
        if not self.enabled or not count:
            return result
        if points is None:
            raise ValueError("prepare shared geometry before building SAM2 box prompts")
        height, width = image_hw
        corners_world = np.ascontiguousarray(
            np.asarray(corners_camera, np.float32) @ T_map_camera[:3, :3].T + T_map_camera[:3, 3],
            dtype=np.float32,
        )
        edges = np.stack((corners_world[:, 1] - corners_world[:, 0],
                          corners_world[:, 3] - corners_world[:, 0],
                          corners_world[:, 4] - corners_world[:, 0]), axis=1)
        lengths = np.linalg.norm(edges, axis=2)
        valid_boxes = np.isfinite(corners_world).all(axis=(1, 2)) & (lengths > 1e-5).all(axis=1)
        normalized = np.divide(edges, lengths[..., None], out=np.zeros_like(edges), where=lengths[..., None] > 1e-5)
        valid_boxes &= np.abs(np.linalg.det(normalized)) > 1e-4
        indices = np.flatnonzero(valid_boxes)
        if not len(indices):
            return result
        inverse = np.ascontiguousarray(np.linalg.inv(edges[indices]))
        origins_gpu = torch.from_numpy(np.ascontiguousarray(corners_world[indices, 0])).to(points.device)
        inverse_gpu = torch.from_numpy(inverse).to(points.device)
        rows, counts = [], []
        quantiles = torch.tensor([self.quantile_low, self.quantile_high],
                                 dtype=points.dtype, device=points.device)
        # These tiny 3x3 products must remain float32 even when Cubify/SAM2
        # use AMP. If model matmuls use TF32, leave their setting alone and
        # compute these coordinate products elementwise instead.
        use_matmul = not points.is_cuda or not torch.backends.cuda.matmul.allow_tf32
        with torch.autocast(device_type=points.device.type, enabled=False):
            for row, index in enumerate(indices):
                original = np.asarray(corners_camera[index])
                if np.all(original[:, 2] > 1e-4):
                    uv = original @ K.T
                    uv = uv[:, :2] / uv[:, 2:3]
                    low = np.floor(uv.min(0)).astype(np.int64) - 2
                    high = np.ceil(uv.max(0)).astype(np.int64) + 3
                    left, top = np.clip(low, [0, 0], [width, height])
                    right, bottom = np.clip(high, [0, 0], [width, height])
                else:
                    # A box crossing the camera plane cannot safely provide a
                    # corner-based image ROI; inspect the full image instead.
                    left, top, right, bottom = 0, 0, width, height
                if right <= left or bottom <= top:
                    result.fallback_reasons[index] = "outside_image"
                    rows.append(torch.full((6,), float("nan"), device=points.device))
                    counts.append(torch.zeros((), dtype=torch.int64, device=points.device))
                    continue
                delta = points[top:bottom, left:right].reshape(-1, 3) - origins_gpu[row]
                inv = inverse_gpu[row]
                if use_matmul:
                    local = delta @ inv
                else:
                    local = torch.stack([
                        delta[:, 0] * inv[0, k] + delta[:, 1] * inv[1, k] + delta[:, 2] * inv[2, k]
                        for k in range(3)
                    ], dim=1)
                inside = ((local >= -1e-6) & (local <= 1.000001)).all(dim=1)
                if self.quantile_low == 0 and self.quantile_high == 1:
                    # Endpoint settings recover the original min/max reduction.
                    lower = local.masked_fill(~inside[:, None], float("inf")).amin(dim=0)
                    upper = local.masked_fill(~inside[:, None], -float("inf")).amax(dim=0)
                    bounds = torch.stack((lower, upper))
                else:
                    # NaNs exclude outside points without a per-box GPU count
                    # readback/boolean compaction. All three local axes use the
                    # same quantiles with linear interpolation.
                    bounds = torch.nanquantile(
                        local.masked_fill(~inside[:, None], float("nan")), quantiles, dim=0)
                rows.append(bounds.reshape(-1))
                counts.append(inside.sum())
        # One readback for this frame's box bounds/counts, rather than a sync per
        # object. Every output stays aligned to its original Cubify index.
        data = torch.cat((torch.stack(rows), torch.stack(counts)[:, None]), dim=1).cpu().numpy()
        for row, index in enumerate(indices):
            result.inside_points[index] = int(data[row, 6])
            if result.inside_points[index] < self.min_points:
                if result.fallback_reasons[index] != "outside_image":
                    result.fallback_reasons[index] = "insufficient_points"
                continue
            margin = self.quantile_padding / lengths[index]
            low = np.clip(data[row, :3] - margin, 0, 1)
            high = np.clip(data[row, 3:6] + margin, 0, 1)
            extent = np.minimum(1, np.maximum(high - low, self.min_extent / lengths[index]))
            low = np.clip((low + high - extent) * .5, 0, 1 - extent)
            high = low + extent
            shrunk_world = corners_world[index, 0] + (low + UNIT_CORNERS * (high - low)) @ edges[index]
            shrunk_camera = (shrunk_world - T_map_camera[:3, 3]) @ T_map_camera[:3, :3]
            if not np.isfinite(shrunk_camera).all() or np.any(shrunk_camera[:, 2] <= 1e-4):
                result.fallback_reasons[index] = "near_camera_plane"
                continue
            uv = shrunk_camera @ K.T
            uv = uv[:, :2] / uv[:, 2:3]
            box = np.r_[uv.min(0) - self.padding, uv.max(0) + self.padding]
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
            if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                result.fallback_reasons[index] = "invalid_projection"
                continue
            # Retain the projected candidate separately from the final SAM2
            # prompt. Until a valid projection exists, this field holds the
            # source fallback box, as identified by fallback_reasons.
            result.projected_boxes[index] = box
            source_box = np.asarray(cubify_boxes[index], dtype=np.float32)
            box[:2] = np.maximum(box[:2], source_box[:2])
            box[2:] = np.minimum(box[2:], source_box[2:])
            if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                result.fallback_reasons[index] = "empty_cubify_intersection"
                continue
            result.boxes[index] = box
            result.corners_camera[index] = shrunk_camera
            result.tightened[index] = True
            result.fallback_reasons[index] = ""
        return result
