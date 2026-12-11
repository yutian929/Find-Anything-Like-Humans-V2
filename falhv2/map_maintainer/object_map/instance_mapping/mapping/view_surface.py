"""A fixed-reference surface layer for watching changes from an overlapping view."""

import numpy as np

from .surface_updates import MeasuredCloud, MeasuredSurfaceMap, PoseConsistency, SurfaceDelta, measured_depth


class ViewSurfaceMap:
    """Refresh each visible surface with two corresponding depth measurements.

    Keep previous geometry through depth holes and keep one hidden surface
    behind a new foreground surface. Old points are declared cleared only
    when repeated valid depth is farther away. Rays are registered through
    the supplied camera pose and all returned points use map coordinates.
    """

    def __init__(self, *, stride=3, confirm_views=2, evidence_gap_s=1.8, depth_limit_m=5.5):
        if stride < 1 or confirm_views < 2 or evidence_gap_s <= 0:
            raise ValueError("Use positive sampling and at least two confirming views")
        self.stride = stride
        self.confirm_views = confirm_views
        self.evidence_gap_ns = int(evidence_gap_s * 1e9)
        self.depth_limit_m = depth_limit_m
        self.xyz = np.empty((0, 3), dtype=np.float32)
        self.rgb = np.empty((0, 3), dtype=np.uint8)
        self._stamp = self._base = None
        self._pose_guard = PoseConsistency()
        self._depth_history = []

    def _start(self, depth, K, pose):
        self._base = pose.copy()
        self._intrinsics = K.copy()
        rows, cols = np.indices(depth[::self.stride, ::self.stride].shape, dtype=np.float32)
        self._pixels = np.column_stack((cols.ravel() * self.stride, rows.ravel() * self.stride))
        ones = np.ones(len(self._pixels), dtype=np.float32)
        rays = np.column_stack((self._pixels, ones)) @ np.linalg.inv(K).T
        self._shape = depth.shape
        self._camera_rays = rays
        self._ray_extent = float(np.max(np.abs(rays[:, :2])))
        self._map_rays = rays @ pose[:, :3].T
        self._projection = pose[:, :3] @ K[:2].T
        self._front = np.zeros(len(rays), dtype=np.float32)
        self._points = np.zeros_like(rays)
        self._colors = np.zeros((len(rays), 3), dtype=np.uint8)
        self._hidden = np.zeros_like(rays)
        self._hidden_rgb = np.zeros_like(self._colors)
        self._hidden_z = np.zeros_like(self._front)

    def _same_pixels(self, depth, K, pose):
        if depth.shape != self._shape or not np.array_equal(K, self._intrinsics):
            return False
        # Bound the displacement of every normalized camera ray in *both*
        # projections. Below half a pixel, nearest-pixel sampling is identical
        # to the general reprojection, including rays with no previous depth.
        rotation = np.abs(pose[:, :3].T @ self._base[:, :3] - np.eye(3))
        extent = self._ray_extent
        rotation_error = np.max(np.maximum(rotation, rotation.T) @ [extent, extent, 1.])
        translation_error = np.linalg.norm(pose[:, 3] - self._base[:, 3]) / .12
        error = rotation_error + translation_error
        focal = np.max(np.sum(np.abs(K[:2, :2]), axis=1))
        return error < 1 and focal * (1 + extent) * error / (1 - error) < .49

    def _observe(self, frame, pose, K, depth):
        if self._same_pixels(depth, K, pose) and not np.any((depth > 0) & (depth <= .121)):
            measured_z = depth[::self.stride, ::self.stride].ravel()
            xyz = (self._camera_rays * measured_z[:, None]) @ pose[:, :3].T + pose[:, 3]
            base_z = (xyz - self._base[:, 3]) @ self._base[:, 2]
            valid = (measured_z > .12) & (base_z > .12)
            colors = (frame.rgb[::self.stride, ::self.stride].reshape(-1, 3)
                      if frame.rgb is not None else np.full_like(self._colors, 160))
            return np.where(valid, base_z, np.float32(0)), xyz, colors
        guess = self._front.copy()
        if self._depth_history:
            guess = np.where(guess > 0, guess, self._depth_history[-1][1])
        guess = np.where(guess > 0, guess, np.float32(2.7))
        relative_rotation = pose[:, :3]
        camera_origin = pose[:, 3]
        base_origin = self._base[:, 3]
        projection = relative_rotation @ K[:2].T
        inv_intrinsics = np.linalg.inv(K).T
        rows = np.arange(len(self._front))
        z = np.zeros_like(self._front)
        measured = np.zeros_like(self._points)
        colors = np.zeros_like(self._colors)
        for attempt in range(2):
            estimated = base_origin + guess[rows, None] * self._map_rays[rows] - camera_origin
            cam_z = estimated @ relative_rotation[:, 2]
            visible = cam_z > 0.12
            rows, estimated, cam_z = rows[visible], estimated[visible], cam_z[visible]
            uv = np.rint(estimated @ projection / cam_z[:, None]).astype(np.intp)
            x, y = uv.T
            h, w = depth.shape
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            rows, x, y = rows[inside], x[inside], y[inside]
            seen = depth[y, x]
            known = seen > 0
            rows, x, y, seen = rows[known], x[known], y[known], seen[known]
            pix = np.column_stack((x, y, np.ones(len(x), dtype=np.intp))).astype(np.float32)
            points = ((pix @ inv_intrinsics) * seen[:, None]) @ relative_rotation.T + camera_origin
            relative = points - base_origin
            base_z = relative @ self._base[:, 2]
            source = relative @ self._projection / np.maximum(base_z[:, None], 0.12)
            error = np.abs(source - self._pixels[rows]).max(axis=1)
            good = (base_z > 0.12) & (error <= max(0.80, 0.53 * self.stride))
            placed = rows[good]
            z[placed], measured[placed] = base_z[good], points[good]
            if frame.rgb is not None:
                colors[placed] = frame.rgb[y[good], x[good]]
            else:
                colors[placed] = 160
            if attempt == 0:
                rows = rows[~good]
                guess[rows] = base_z[~good]
                if not len(rows):
                    break
        return z, measured, colors

    @property
    def occluded_xyz(self):
        return self._hidden[self._hidden_z > 0]

    def update(self, frame):
        stamp = frame.stamp_ns
        if self._stamp is not None and stamp <= self._stamp:
            raise ValueError("Surface mapping requires strictly increasing capture timestamps")
        self._stamp = stamp
        depth = measured_depth(frame, self.depth_limit_m)
        K = frame.K.astype(np.float32)
        pose = frame.T_map_camera[:3].astype(np.float32)
        if not self._pose_guard.accept(depth, K, pose):
            empty = MeasuredCloud(self.xyz[:0], self.rgb[:0])
            return SurfaceDelta(empty, empty, 0, pose_rejected=True)
        if self._base is None:
            self._start(depth, K, pose)
        self._depth_history = [item for item in self._depth_history if stamp - item[0] <= self.evidence_gap_ns]
        z, xyz, rgb = self._observe(frame, pose, K, depth)
        valid = z > 0
        tolerance = 0.017 + 0.009 * z
        confirmations = valid.astype(np.int16)
        clearance_m = 0.050 + 0.012 * self._front
        free_depth = self._front + clearance_m
        free = z > free_depth
        free_votes = free.astype(np.int16)
        for _, previous in self._depth_history:
            confirmations += valid & (previous > 0) & (abs(previous - z) <= tolerance)
            free_votes += previous > free_depth
        consistent = confirmations >= self.confirm_views
        active = self._front > 0
        # Seeing through the old surface does not require both background
        # measurements to hit the same point farther down the ray.
        cleared = active & free & (free_votes >= self.confirm_views)
        moved = abs(z - self._front) > 0.025 + 0.008 * z
        changed = consistent & (moved | ~active)
        clears_front = cleared | (changed & active & (z > self._front))
        hides_front = changed & active & (z < self._front)
        clears_hidden = consistent & (self._hidden_z > 0) & (z > self._hidden_z + tolerance)
        revealed = consistent & clears_front & (abs(z - self._hidden_z) <= tolerance)
        removed = MeasuredCloud(self._points[clears_front], self._colors[clears_front])
        self._hidden_z[clears_hidden | revealed] = 0
        self._hidden_rgb[hides_front] = self._colors[hides_front]
        self._hidden_z[hides_front], self._hidden[hides_front] = self._front[hides_front], self._points[hides_front]
        self._front[clears_front] = 0
        self._front[changed], self._points[changed], self._colors[changed] = z[changed], xyz[changed], rgb[changed]
        front = self._front > 0
        self.xyz, self.rgb = self._points[front], self._colors[front]
        self._depth_history.append((stamp, z))
        self._depth_history = self._depth_history[-(self.confirm_views - 1):]
        return SurfaceDelta(removed, MeasuredCloud(xyz[changed], rgb[changed]), int(valid.sum()))

class AdaptiveSurfaceMap:
    """Use image-grid storage while the reference view covers the current view.

    Switch once to bounded world voxels when the camera sees new territory.
    Both visible and hidden confirmed surfaces survive the change of storage.
    """
    def __init__(self):
        self.layer = ViewSurfaceMap()

    @property
    def xyz(self):
        return self.layer.xyz

    @property
    def rgb(self):
        return self.layer.rgb

    def update(self, frame):
        view = self.layer
        if isinstance(view, ViewSurfaceMap) and view._base is not None:
            if self._needs_world(view, frame):
                # Keep the previous pose guard in the new representation.
                # A rejected pose cannot trigger a change of coordinate frame.
                depth = measured_depth(frame, view.depth_limit_m)
                pose = frame.T_map_camera[:3].astype(np.float32)
                if view._pose_guard.agrees(depth, frame.K.astype(np.float32), pose):
                    world = MeasuredSurfaceMap()
                    hidden = view._hidden_z > 0
                    world.seed(np.concatenate((view.xyz, view._hidden[hidden])),
                               np.concatenate((view.rgb, view._hidden_rgb[hidden])), view._stamp)
                    world._pose_guard = view._pose_guard
                    self.layer = world
        return self.layer.update(frame)

    @staticmethod
    def _needs_world(view, frame):
        if frame.raw_depth.shape != view._shape or not np.array_equal(frame.K.astype(np.float32), view._intrinsics):
            return True
        pose = frame.T_map_camera[:3]
        # A shift of a tenth of the field of view at the reference depth
        # already exposes a substantial strip outside the reference rays.
        displacement = np.linalg.norm(pose[:, 3] - view._base[:, 3])
        rotation = np.trace(pose[:, :3].T @ view._base[:, :3])
        if displacement < .025 and rotation > 2.999:
            return False
        known = view._front[::32]
        known = known[known > 0]
        distance = np.median(known) if len(known) else 1.
        fov = min(view._shape[1] / frame.K[0, 0], view._shape[0] / frame.K[1, 1])
        angle = np.arccos(np.clip((rotation - 1) / 2, -1., 1.))
        return angle + displacement / max(distance, .12) > .10 * fov
