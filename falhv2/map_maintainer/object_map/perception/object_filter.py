"""Parallel person, dynamic, floor, and empty-volume object filters."""
from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np

from .person_filter import PersonSurfaceFilter
from .map_region_filter import MapRegionFilter
from falhv2.map_maintainer.object_map.runtime_support.frame_geometry import FrameGeometry


@dataclass(frozen=True)
class ObjectFilterResult:
    keep: np.ndarray
    person: np.ndarray
    dynamic: np.ndarray
    floor: np.ndarray
    hollow: np.ndarray
    person_score: np.ndarray
    dynamic_score: np.ndarray
    floor_score: np.ndarray
    hollow_score: np.ndarray
    person_ms: float
    dynamic_ms: float
    floor_ms: float
    hollow_ms: float
    map_region: np.ndarray | None = None
    map_region_score: np.ndarray | None = None
    map_region_ms: float = 0.0
    floor_patch: np.ndarray | None = None

    def defer_floor_candidates(self, observations) -> None:
        """Retain ambiguous coplanar patches without treating them as confirmed objects.

        A merged region containing other object evidence can still qualify. A
        later observation with measurable height can qualify normally as well.
        """
        if self.floor_patch is None:
            return
        for observation in observations:
            sources = observation.source_indices
            if sources and all(self.floor_patch[index] for index in sources):
                observation.qualified = False
                observation.reference.qualified = False


def _odd_kernel(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1


def _erode(mask: np.ndarray, size: int) -> np.ndarray:
    size = _odd_kernel(size)
    if size <= 1:
        return mask.astype(bool, copy=False)
    return cv2.erode(
        mask.astype(np.uint8), np.ones((size, size), np.uint8)
    ).astype(bool)


def _dilate(mask: np.ndarray, size: int) -> np.ndarray:
    size = _odd_kernel(size)
    if size <= 1:
        return mask.astype(bool, copy=False)
    return cv2.dilate(
        mask.astype(np.uint8), np.ones((size, size), np.uint8)
    ).astype(bool)


class DynamicSurfaceFilter:
    """Match aligned nvblox and SAM2 masks on valid depth pixels."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def match(
        self, cubify_masks: np.ndarray, dynamic_mask: np.ndarray | None,
        person_masks: np.ndarray, depth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        count = len(cubify_masks)
        reject = np.zeros(count, dtype=bool)
        scores = np.zeros(count, dtype=np.float32)
        if dynamic_mask is None or dynamic_mask.shape != depth.shape or not count:
            return reject, scores

        mask_cfg = self.cfg.get("mask", {})
        match_cfg = self.cfg.get("matching", {})
        dynamic = dynamic_mask.astype(bool)
        dynamic = _dilate(dynamic, int(mask_cfg.get("dynamic_mask_dilation", 1)))
        if bool(mask_cfg.get("subtract_person_mask", True)) and len(person_masks):
            person_union = np.any(person_masks, axis=0)
            person_union = _dilate(
                person_union, int(mask_cfg.get("person_mask_dilation", 3))
            )
            dynamic &= ~person_union

        valid_depth = (
            np.isfinite(depth)
            & (depth >= float(match_cfg.get("min_depth_m", 0.1)))
            & (depth <= float(match_cfg.get("max_depth_m", 7.0)))
        )
        minimum_valid = int(match_cfg.get("min_valid_points", 40))
        minimum_matches = int(match_cfg.get("min_matching_points", 30))
        minimum_ratio = float(match_cfg.get("min_object_dynamic_ratio", 0.50))
        erosion = int(mask_cfg.get("object_mask_erosion", 1))
        for index, mask in enumerate(cubify_masks):
            object_valid = _erode(mask, erosion) & valid_depth
            valid_count = int(np.count_nonzero(object_valid))
            if valid_count < minimum_valid:
                continue
            matching_count = int(np.count_nonzero(object_valid & dynamic))
            ratio = matching_count / valid_count
            scores[index] = ratio
            reject[index] = (
                matching_count >= minimum_matches and ratio >= minimum_ratio
            )
        return reject, scores


class CalibratedFloorFilter:
    """Filter sufficiently large boxes whose surfaces match the world floor."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.min_bbox_xy_area = float(cfg.get("min_bbox_xy_area_m2", 1.0))
        if not np.isfinite(self.min_bbox_xy_area) or self.min_bbox_xy_area < 0:
            raise ValueError("floor.min_bbox_xy_area_m2 must be finite and >= 0")
        self.small = dict(enabled=False, action="candidate", max_mask_area_ratio=.001,
                          max_box_height_m=.03, surface_distance_m=.01,
                          max_height_span_m=.005, min_floor_ratio=.95,
                          min_points=20)
        self.small.update(cfg.get("small_planar_patch", {}))
        if self.small['action'] not in ('candidate', 'exclude'):
            raise ValueError("floor.small_planar_patch.action must be candidate or exclude")
        for name in ("max_mask_area_ratio", "max_box_height_m", "surface_distance_m",
                     "max_height_span_m", "min_floor_ratio"):
            value = self.small[name]
            if not np.isfinite(value) or value <= 0 or (name.endswith("ratio") and value > 1):
                raise ValueError(f"floor.small_planar_patch.{name} must be positive and finite")
        if not isinstance(self.small['min_points'], int) or self.small['min_points'] < 1:
            raise ValueError("floor.small_planar_patch.min_points must be a positive integer")

    def _small_floor_patch(self, mask, depth, K, pose, box, floor_z, geometry):
        """Identify tiny surfaces indistinguishable from the calibrated floor.

        The normal area threshold still protects small real objects. This
        exception requires both a thin predicted volume and a measured surface
        indistinguishable from the calibrated floor; size alone is insufficient.
        Full-resolution depth is cheap here because only a tiny mask qualifies.
        """
        settings = self.small
        if (not settings['enabled'] or not np.isfinite(box).all()
                or np.ptp(box[:, 2]) > settings['max_box_height_m']
                or abs(box[:, 2].mean()-floor_z) > settings['max_box_height_m']):
            return False, 0.
        area = int(np.count_nonzero(mask))
        if not settings['min_points'] <= area <= mask.size * settings['max_mask_area_ratio']:
            return False, 0.
        x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
        py, px = np.nonzero(mask[y:y+h, x:x+w]); py += y; px += x
        d = depth[py, px]
        sampling = self.cfg.get('sampling', {})
        valid = (np.isfinite(d) & (d >= sampling.get('min_depth_m', .1))
                 & (d <= sampling.get('max_depth_m', 7.)) & (d > 0))
        if np.count_nonzero(valid) < max(settings['min_points'], settings['min_floor_ratio'] * area):
            return False, 0.
        py, px, d = py[valid], px[valid], d[valid]
        if geometry is not None:
            z = geometry.world[py, px, 2]
        else:
            z = d * (pose[2, 0]*(px-K[0, 2])/K[0, 0]
                     + pose[2, 1]*(py-K[1, 2])/K[1, 1] + pose[2, 2]) + pose[2, 3]
        if not np.isfinite(z).all():
            return False, 0.
        ratio = float(np.mean(np.abs(z-floor_z) <= settings['surface_distance_m']))
        low, high = np.quantile(z, [.1, .9])
        return bool(ratio >= settings['min_floor_ratio']
                    and high-low <= settings['max_height_span_m']), ratio

    def match(
        self, cubify_masks: np.ndarray, depth: np.ndarray, K: np.ndarray,
        T_map_camera: np.ndarray, corners: np.ndarray,
        *, frame_geometry: FrameGeometry | None = None,
        candidate_patches: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        count = len(cubify_masks)
        if candidate_patches is not None:
            if candidate_patches.shape != (count,) or candidate_patches.dtype != np.bool_:
                raise ValueError("candidate_patches must be a boolean array with one entry per mask")
            candidate_patches[:] = False
        reject = np.zeros(count, dtype=bool)
        scores = np.zeros(count, dtype=np.float32)
        if not count:
            return reject, scores

        world_corners = None
        if self.min_bbox_xy_area > 0 or self.small['enabled']:
            if corners.shape != (count, 8, 3):
                return reject, scores
            world_corners = corners @ T_map_camera[:3, :3].T + T_map_camera[:3, 3]

        sample_cfg = self.cfg.get("sampling", {})
        match_cfg = self.cfg.get("matching", {})
        stride = max(1, int(sample_cfg.get("point_stride", 4)))
        floor_z = float(self.cfg.get("floor_z_m", 0.0))
        z = depth[::stride, ::stride]
        if frame_geometry is not None:
            world_z = frame_geometry.world[::stride, ::stride, 2]
        else:
            ys, xs = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
            ray_world_z = (
                T_map_camera[2, 0] * ((xs - K[0, 2]) / K[0, 0])
                + T_map_camera[2, 1] * ((ys - K[1, 2]) / K[1, 1])
                + T_map_camera[2, 2]
            )
            world_z = z * ray_world_z + T_map_camera[2, 3]
        valid_depth = (
            np.isfinite(z)
            & (z > 0)
            & (z >= float(sample_cfg.get("min_depth_m", 0.1)))
            & (z <= float(sample_cfg.get("max_depth_m", 7.0)))
        )
        floor_distance = np.abs(world_z - floor_z)

        minimum_area_ratio = float(sample_cfg.get("min_mask_area_ratio", 0.003))
        minimum_sampled = int(sample_cfg.get("min_sampled_mask_points", 50))
        erosion = int(sample_cfg.get("object_mask_erosion", 1))
        strict_distance = float(
            match_cfg.get("strict_floor_distance_m", 0.04)
        )
        relaxed_distance = float(
            match_cfg.get("relaxed_floor_distance_m", 0.08)
        )
        minimum_strict_ratio = float(
            match_cfg.get("min_strict_floor_ratio", 0.55)
        )
        minimum_relaxed_ratio = float(
            match_cfg.get("min_relaxed_floor_ratio", 0.75)
        )
        if strict_distance > relaxed_distance:
            raise ValueError(
                "floor strict_floor_distance_m must be <= "
                "relaxed_floor_distance_m"
            )

        for index, mask in enumerate(cubify_masks):
            if mask.shape != depth.shape:
                continue
            if world_corners is not None:
                box = world_corners[index]
                if not np.isfinite(box).all():
                    continue
                small_floor, small_score = self._small_floor_patch(
                    mask, depth, K, T_map_camera, box, floor_z, frame_geometry)
                if small_floor:
                    scores[index] = small_score
                    reject[index] = self.small['action'] == 'exclude'
                    if candidate_patches is not None and not reject[index]:
                        candidate_patches[index] = True
                    continue
                # Use the actual XY footprint, independent of yaw; an
                # axis-aligned enclosing rectangle can overestimate its area.
                footprint = cv2.convexHull(np.ascontiguousarray(box[:, :2], dtype=np.float32))
                if cv2.contourArea(footprint) < self.min_bbox_xy_area:
                    continue
            if np.count_nonzero(mask) / mask.size < minimum_area_ratio:
                continue
            sampled_mask = _erode(mask, erosion)[::stride, ::stride]
            valid = sampled_mask & valid_depth
            valid_count = int(np.count_nonzero(valid))
            if valid_count < minimum_sampled:
                continue
            distances = floor_distance[valid]
            strict_ratio = float(
                np.count_nonzero(distances <= strict_distance)
            ) / valid_count
            relaxed_ratio = float(
                np.count_nonzero(distances <= relaxed_distance)
            ) / valid_count
            # Keep the public floor score as the broader surface-support ratio.
            scores[index] = relaxed_ratio
            reject[index] = (
                strict_ratio >= minimum_strict_ratio
                and relaxed_ratio >= minimum_relaxed_ratio
            )
        return reject, scores


class HollowBoxFilter:
    """Reject boxes whose SAM2 surface has little geometric support in the OBB.

    Count points exceeding the OBB margin by a minimum distance. Requiring a
    sufficient fraction of these points detects background through an empty
    box. Strong foreground or volumetric support can disprove that inference.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

    @staticmethod
    def _outside_distance(
        points: np.ndarray, corners: np.ndarray, margin: float,
    ) -> np.ndarray | None:
        edges = np.stack((
            corners[1] - corners[0],
            corners[3] - corners[0],
            corners[4] - corners[0],
        ))
        lengths = np.linalg.norm(edges, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths < 1e-5):
            return None
        axes = edges / lengths[:, None]
        local = (points - corners.mean(axis=0)) @ axes.T
        excess = np.abs(local) - (lengths * 0.5 + margin)
        return np.maximum(np.max(excess, axis=1), 0.0)

    @staticmethod
    def _supported_surface(points, corners, margin, outside, outside_distance,
                           sampled_mask, valid, *, foreground_error=.10,
                           solid_std=.03):
        """Counterevidence to a hollow box, evaluated only for rejected boxes.

        A thin, slightly displaced OBB can put its real surface in front of
        the entire box. Conversely, a chair can have background through its
        legs while retaining a broad, nonplanar solid seat/back surface.
        Neither case follows from the outside-point ratio alone.
        """
        if len(points) < 30:
            return False
        edges = corners[[1, 3, 4]] - corners[0]
        lengths = np.linalg.norm(edges, axis=1)
        axes = edges / lengths[:, None]
        half = lengths * .5 + margin
        origin = -corners.mean(axis=0) @ axes.T
        directions = points[outside] @ axes.T
        # Slab intersections parameterize each ray as t * measured_point.
        # Its measured surface is in front of the box only when entry t > 1.
        parallel = np.abs(directions) < 1e-9
        safe_directions = np.where(parallel, 1., directions)
        a = (-half - origin) / safe_directions
        b = (half - origin) / safe_directions
        near = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1)
        far = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
        missed = np.any(parallel & (np.abs(origin) > half), axis=1)
        foreground = (~missed & (far >= near) & (near > 1.)
                      & (outside_distance[outside] <= foreground_error))
        if foreground.size and float(foreground.mean()) >= .95:
            return True

        inside = ~outside
        if float(inside.mean()) < .5:
            return False
        # A narrow frame or planar sheet cannot supply this volumetric proof.
        supported = points[inside]
        centered = supported - supported.mean(axis=0)
        eigenvalues = np.linalg.eigvalsh(centered.T @ centered / len(centered))
        if float(eigenvalues[0]) < solid_std ** 2:
            return False
        x, y, width, height = cv2.boundingRect(sampled_mask.astype(np.uint8))
        core = np.zeros((height, width), np.uint8)
        support_mask = np.zeros_like(sampled_mask, dtype=bool)
        support_mask[valid] = inside
        core[:] = support_mask[y:y + height, x:x + width]
        radius = cv2.distanceTransform(np.pad(core, 1), cv2.DIST_C, 3).max()
        return float(radius) >= max(3., .1 * min(width, height))

    def match(
        self, cubify_masks: np.ndarray, depth: np.ndarray, K: np.ndarray,
        corners: np.ndarray,
        *, frame_geometry: FrameGeometry | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        count = len(corners)
        reject = np.zeros(count, dtype=bool)
        scores = np.zeros(count, dtype=np.float32)
        if not count or len(cubify_masks) != count:
            return reject, scores

        sampling = self.cfg.get("sampling", {})
        matching = self.cfg.get("matching", {})
        stride = max(1, int(sampling.get("point_stride", 4)))
        z = depth[::stride, ::stride]
        if frame_geometry is None:
            ys, xs = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
        valid_depth = (
            np.isfinite(z)
            & (z > 0)
            & (z >= float(sampling.get("min_depth_m", 0.1)))
            & (z <= float(sampling.get("max_depth_m", 7.0)))
        )
        minimum_area_ratio = float(sampling.get("min_mask_area_ratio", 0.001))
        minimum_points = int(sampling.get("min_sampled_mask_points", 30))
        erosion = int(sampling.get("object_mask_erosion", 1))
        margin = float(matching.get("bbox_margin_m", 0.08))
        minimum_outside_ratio = float(matching.get("min_outside_ratio", 0.85))
        minimum_outside_distance = float(
            matching.get("min_outside_distance_m", 0.02)
        )
        if not np.isfinite(minimum_outside_distance) or minimum_outside_distance <= 0:
            raise ValueError("hollow.min_outside_distance_m must be finite and > 0")

        for index, (mask, box_corners) in enumerate(zip(cubify_masks, corners)):
            if mask.shape != depth.shape:
                continue
            if np.count_nonzero(mask) / mask.size < minimum_area_ratio:
                continue
            sampled_mask = _erode(mask, erosion)[::stride, ::stride]
            valid = sampled_mask & valid_depth
            valid_count = int(np.count_nonzero(valid))
            if valid_count < minimum_points:
                continue
            if frame_geometry is not None:
                points = frame_geometry.camera[::stride, ::stride][valid]
            else:
                values = z[valid].astype(np.float32)
                valid_x = xs[valid].astype(np.float32)
                valid_y = ys[valid].astype(np.float32)
                points = np.column_stack((
                    (valid_x - K[0, 2]) * values / K[0, 0],
                    (valid_y - K[1, 2]) * values / K[1, 1],
                    values,
                ))
            outside_distance = self._outside_distance(
                points, box_corners, margin
            )
            if outside_distance is None:
                continue
            # The denominator includes all valid mask points; only points
            # sufficiently beyond the expanded bbox count against it.
            outside = outside_distance >= minimum_outside_distance
            outside_ratio = float(np.count_nonzero(outside)) / valid_count
            scores[index] = outside_ratio
            reject[index] = outside_ratio >= minimum_outside_ratio
            if reject[index] and self._supported_surface(
                points, box_corners, margin, outside, outside_distance,
                sampled_mask, valid,
                foreground_error=float(matching.get("max_foreground_fit_error_m", .10)),
                solid_std=float(matching.get("min_solid_std_m", .03)),
            ):
                reject[index] = False
        return reject, scores


class ObjectFilterCoordinator:
    """Evaluate peer filters on the same original Cubify proposals."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        shared = cfg.get("shared", {})
        person_cfg = cfg.get("person", {})
        person_matching = dict(shared)
        person_matching.update(person_cfg.get("matching", {}))
        self.person_filter = PersonSurfaceFilter(person_matching)
        self.dynamic_filter = DynamicSurfaceFilter(cfg.get("dynamic", {}))
        self.floor_filter = CalibratedFloorFilter(cfg.get("floor", {}))
        self.hollow_filter = HollowBoxFilter(cfg.get("hollow", {}))
        self.map_region_filter = MapRegionFilter(cfg.get("map_regions", {}))

    def evaluate(
        self, person_boxes: np.ndarray, person_masks: np.ndarray,
        cubify_boxes: np.ndarray, cubify_masks: np.ndarray,
        dynamic_mask: np.ndarray | None, filtered_depth: np.ndarray,
        K: np.ndarray, T_map_camera: np.ndarray,
        corners: np.ndarray,
        *, frame_geometry: FrameGeometry | None = None,
    ) -> ObjectFilterResult:
        count = len(corners)
        disabled = np.zeros(count, dtype=bool)
        zero_score = np.zeros(count, dtype=np.float32)
        if not bool(self.cfg.get("enabled", False)):
            return ObjectFilterResult(
                ~disabled, disabled, disabled.copy(), disabled.copy(),
                disabled.copy(), zero_score, zero_score.copy(), zero_score.copy(),
                zero_score.copy(), 0.0, 0.0, 0.0, 0.0,
            )

        person_cfg = self.cfg.get("person", {})
        t = time.perf_counter()
        if bool(person_cfg.get("enabled", False)):
            result = self.person_filter.match(
                person_boxes, person_masks, cubify_boxes, cubify_masks
            )
            person = ~result.keep
            person_score = result.object_person_ratio
        else:
            person, person_score = disabled, zero_score
        person_ms = (time.perf_counter() - t) * 1000.0

        dynamic_cfg = self.cfg.get("dynamic", {})
        t = time.perf_counter()
        if bool(dynamic_cfg.get("enabled", False)):
            dynamic, dynamic_score = self.dynamic_filter.match(
                cubify_masks, dynamic_mask, person_masks, filtered_depth
            )
        else:
            dynamic, dynamic_score = disabled.copy(), zero_score.copy()
        dynamic_ms = (time.perf_counter() - t) * 1000.0

        floor_cfg = self.cfg.get("floor", {})
        floor_patch = disabled.copy()
        t = time.perf_counter()
        if bool(floor_cfg.get("enabled", False)):
            floor, floor_score = self.floor_filter.match(
                cubify_masks, filtered_depth, K, T_map_camera, corners,
                frame_geometry=frame_geometry,
                candidate_patches=floor_patch,
            )
        else:
            floor, floor_score = disabled.copy(), zero_score.copy()
        floor_ms = (time.perf_counter() - t) * 1000.0

        hollow_cfg = self.cfg.get("hollow", {})
        t = time.perf_counter()
        if bool(hollow_cfg.get("enabled", False)):
            hollow, hollow_score = self.hollow_filter.match(
                cubify_masks, filtered_depth, K, corners,
                frame_geometry=frame_geometry,
            )
        else:
            hollow, hollow_score = disabled.copy(), zero_score.copy()
        hollow_ms = (time.perf_counter() - t) * 1000.0

        t = time.perf_counter()
        map_region, map_region_score = self.map_region_filter.match(
            cubify_masks, corners, filtered_depth, K, T_map_camera,
            frame_geometry=frame_geometry,
        )
        map_region_ms = (time.perf_counter() - t) * 1000.0
        reject = person | dynamic | floor | hollow | map_region
        return ObjectFilterResult(
            ~reject, person, dynamic, floor, hollow,
            person_score, dynamic_score, floor_score, hollow_score,
            person_ms, dynamic_ms, floor_ms, hollow_ms,
            map_region, map_region_score, map_region_ms,
            floor_patch,
        )
