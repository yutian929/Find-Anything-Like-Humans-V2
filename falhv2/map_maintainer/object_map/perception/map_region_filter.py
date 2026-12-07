"""Exclude configured convex XY areas in map coordinates (metres, any height)."""
from __future__ import annotations

import cv2
import numpy as np

from falhv2.map_maintainer.object_map.runtime_support.frame_geometry import FrameGeometry


class MapRegionFilter:
    def __init__(self, cfg):
        self.enabled = bool(cfg.get('enabled', False))
        self.stride = int(cfg.get('point_stride', 4))
        self.min_points = int(cfg.get('min_points', 20))
        self.min_ratio = float(cfg.get('min_point_ratio', .5))
        self.use_center = bool(cfg.get('use_bbox_center', True))
        if self.stride < 1 or self.min_points < 1 or not 0 < self.min_ratio <= 1:
            raise ValueError('map_regions needs positive stride/point count and min_point_ratio in (0,1]')
        self.polygons = []
        for points in cfg.get('polygons', []):
            points = np.asarray(points, np.float32)
            if points.shape != (4, 2) or not np.isfinite(points).all():
                raise ValueError('Each map_regions polygon must contain four finite XY points')
            # The user may list the corners in row order, which would otherwise
            # form a bow tie. Require four convex corners; never enlarge silently.
            hull = cv2.convexHull(points, clockwise=False).reshape(-1, 2)
            if len(hull) != 4 or cv2.contourArea(hull) < 1e-6:
                raise ValueError('map_regions requires four distinct convex quadrilateral corners')
            self.polygons.append(hull)

    def contains(self, xy):
        """Union of all polygons, including edges; vectorized over point rows."""
        xy = np.asarray(xy)
        result = np.zeros(xy.shape[:-1], bool)
        if not self.enabled:
            return result
        for polygon in self.polygons:
            inside = np.isfinite(xy).all(axis=-1)
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                edge = b - a
                inside &= edge[0]*(xy[..., 1]-a[1])-edge[1]*(xy[..., 0]-a[0]) >= -1e-6
            result |= inside
        return result

    def match(self, masks, corners, depth, K, T_map_camera, *, frame_geometry=None):
        count = len(masks)
        reject, scores = np.zeros(count, bool), np.zeros(count, np.float32)
        if not self.enabled or not self.polygons or not count:
            return reject, scores
        if self.use_center:
            centers = np.asarray(corners).mean(axis=1) @ T_map_camera[:3, :3].T + T_map_camera[:3, 3]
            reject |= self.contains(centers[:, :2])
        geometry = frame_geometry or FrameGeometry.from_depth(depth, K, T_map_camera)
        valid = geometry.valid_depth(self.stride, .1, 7.)
        inside = self.contains(geometry.world[::self.stride, ::self.stride, :2]) & valid
        for i, mask in enumerate(masks):
            support = np.asarray(mask)[::self.stride, ::self.stride] & valid
            n = int(np.count_nonzero(support))
            if n:
                scores[i] = np.count_nonzero(support & inside) / n
                reject[i] |= n >= self.min_points and scores[i] >= self.min_ratio
        return reject, scores
