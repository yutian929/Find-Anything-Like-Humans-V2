"""Maintain measured surfaces using ray clearance and repeat observations."""

from dataclasses import dataclass

import cv2
import numpy as np


_CELL_BITS = 21
_CELL_SHIFT = 1 << (_CELL_BITS - 1)
_NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def voxel_keys(points, size):
    cells = np.floor(points / size).astype(np.int64) + _CELL_SHIFT
    x, y, z = cells.T
    return (x << (2 * _CELL_BITS)) | (y << _CELL_BITS) | z


def match_keys(known, query):
    """Index into a sorted key array, returning -1 for missing voxels."""
    if not len(known):
        return np.full(len(query), -1, dtype=np.intp)
    index = np.minimum(np.searchsorted(known, query), len(known) - 1)
    return np.where(known[index] == query, index, -1)


@dataclass(frozen=True)
class MeasuredCloud:
    xyz: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class SurfaceDelta:
    removed: MeasuredCloud
    added: MeasuredCloud
    visible_count: int
    pose_rejected: bool = False


def measured_depth(frame, depth_limit_m=5.5):
    observed = np.asarray(frame.raw_depth, dtype=np.float32)
    valid = cv2.inRange(observed, 0.12, float(depth_limit_m))
    if frame.person_mask is not None:
        valid[np.asarray(frame.person_mask) != 0] = 0
    return cv2.copyTo(observed, valid)


class PoseConsistency:
    def __init__(self):
        self._last_view = None

    @staticmethod
    def _previous_support(points, depth, K, pose):
        camera = (points - pose[:, 3]) @ pose[:, :3]
        z = camera[:, 2]
        rows = np.flatnonzero(z > 0.12)
        projected = camera[rows] @ K[:2].T / z[rows, None]
        x, y = np.floor(projected).astype(np.intp).T
        h, w = depth.shape
        inside = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        rows, x, y = rows[inside], x[inside], y[inside]
        tolerance = 0.015 + 0.008 * z[rows]
        match = np.zeros(len(rows), dtype=bool)
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            measured = depth[y + dy, x + dx]
            match |= (measured > 0) & (abs(measured - z[rows]) <= tolerance)
        return rows[match]

    def agrees(self, depth, K, pose):
        if self._last_view is None:
            return True
        previous_depth, previous_K, previous_pose = self._last_view
        if depth.shape != previous_depth.shape or not np.array_equal(previous_K, K):
            return True
        displacement = np.linalg.norm(pose[:, 3] - previous_pose[:, 3])
        rotation = np.trace(pose[:, :3] @ previous_pose[:, :3].T)
        if displacement < 0.025 and rotation > 1 + 2 * np.cos(np.deg2rad(1.25)):
            return True
        stride = 5
        old = previous_depth[::stride, ::stride]
        new = depth[::stride, ::stride]
        both = (old > 0) & (new > 0)
        if both.sum() < max(100, old.size * 0.35):
            return True
        # Compare around depth contours, where an actual change in camera
        # viewpoint moves the observed geometry. A flat wall is ambiguous.
        edges = np.zeros_like(both)
        horizontal = (abs(old[:, 1:] - old[:, :-1]) > 0.11) & (old[:, 1:] > 0) & (old[:, :-1] > 0)
        vertical = (abs(old[1:] - old[:-1]) > 0.11) & (old[1:] > 0) & (old[:-1] > 0)
        edges[:, 1:] |= horizontal
        edges[:, :-1] |= horizontal
        edges[1:] |= vertical
        edges[:-1] |= vertical
        sampled = edges & both
        if np.count_nonzero(sampled) < 45:
            return True
        same_pixel = float(np.mean(abs(old[sampled] - new[sampled]) < 0.014))
        if same_pixel < 0.84:
            return True
        y, x = np.nonzero(sampled)
        pixels = np.column_stack((x * stride, y * stride, np.ones(len(y)))).astype(np.float32)
        points = (pixels @ np.linalg.inv(K).T) * new[sampled, None]
        points = points @ pose[:, :3].T + pose[:, 3]
        warped = len(self._previous_support(points, previous_depth, previous_K, previous_pose)) / len(points)
        # A nearly unchanged image and much worse pose-warped depth are
        # evidence against the reported displacement, not against the map.
        return warped >= same_pixel - 0.14

    def accept(self, depth, K, pose):
        accepted = self.agrees(depth, K, pose)
        if accepted:
            self._last_view = depth, K, pose
        return accepted


class MeasuredSurfaceMap:
    """Keep world-space voxels until repeated rays actually see through them.

    Nearer measurements can add geometry without erasing the occluded
    surface. Depth holes and person-masked neighbors supply no evidence.
    No object labels, model confidences or instance IDs enter this map.
    """

    def __init__(self, *, voxel_m=0.025, stride=3, confirm_views=2,
                 evidence_gap_s=1.8, max_voxels=85_000, depth_limit_m=5.5, interlace=False):
        if voxel_m <= 0 or stride < 1 or confirm_views < 2:
            raise ValueError("Use positive spatial resolution and at least two confirming views")
        if evidence_gap_s <= 0 or max_voxels < 1 or depth_limit_m <= 0.12:
            raise ValueError("Evidence window, map capacity and depth range must be positive")
        self.voxel_m = voxel_m
        self.stride = stride
        self.confirm_views = confirm_views
        self.evidence_gap_ns = int(evidence_gap_s * 1e9)
        self.max_voxels = max_voxels
        self.depth_limit_m = depth_limit_m
        self.keys = np.empty(0, dtype=np.int64)
        self.xyz = np.empty((0, 3), dtype=np.float32)
        self.rgb = np.empty((0, 3), dtype=np.uint8)
        self._last_seen = np.empty(0, dtype=np.int64)
        self._clear_hits = np.empty(0, dtype=np.int16)
        self._last_clear = np.empty(0, dtype=np.int64)
        self._recent_depth = []
        self._stamp = None
        self._camera_key = None
        self._rays = None
        self._interlace = interlace
        self._phase = 0
        self._pose_guard = PoseConsistency()

    def seed(self, xyz, rgb, stamp):
        """Transfer already confirmed points when leaving the reference view."""
        keys, rows = np.unique(voxel_keys(xyz, self.voxel_m), return_index=True)
        if len(keys) > self.max_voxels:
            keep = np.linspace(0, len(keys)-1, self.max_voxels, dtype=np.intp)
            keys, rows = keys[keep], rows[keep]
        self.keys, self.xyz, self.rgb = keys, xyz[rows], rgb[rows]
        self._last_seen = np.full(len(rows), stamp, dtype=np.int64)
        self._last_clear = np.zeros(len(rows), dtype=np.int64)
        self._clear_hits = np.zeros(len(rows), dtype=np.int16)
        self._stamp = stamp

    def _sample(self, frame, depth):
        stride = self.stride
        key = depth.shape, tuple(frame.K.ravel())
        if key != self._camera_key:
            self._camera_key = key
            self._rays = {}
        y, x = (self._phase % stride, (self._phase // stride + self._phase) % stride) if self._interlace else (0, 0)
        self._phase += 1
        sample = depth[y::stride, x::stride]
        if (y, x) not in self._rays:
            rows, cols = np.indices(sample.shape, dtype=np.float32)
            pixels = np.stack((cols * stride + x, rows * stride + y, np.ones_like(rows)), axis=-1)
            rays = pixels @ np.linalg.inv(frame.K).astype(np.float32).T
            self._rays[y, x] = rays.reshape(-1, 3)
        z = sample.ravel()
        visible = np.flatnonzero(z > 0)
        camera_points = self._rays[y, x].take(visible, axis=0) * z[visible, None]
        xyz = camera_points @ frame.T_map_camera[:3, :3].astype(np.float32).T
        xyz += frame.T_map_camera[:3, 3].astype(np.float32)
        keys, rows = np.unique(voxel_keys(xyz, self.voxel_m), return_index=True)
        if frame.rgb is None:
            rgb = np.full((len(rows), 3), 160, dtype=np.uint8)
        else:
            v, u = np.divmod(visible[rows], sample.shape[1])
            rgb = frame.rgb[v * stride + y, u * stride + x]
        return keys, xyz.take(rows, axis=0), rgb

    def _clearance(self, frame, depth):
        pose = frame.T_map_camera[:3].astype(np.float32)
        xyz = (self.xyz - pose[:, 3]) @ pose[:, :3]
        z = xyz[:, 2]
        rows = np.flatnonzero((z >= 0.12) & (z <= self.depth_limit_m))
        image = xyz.take(rows, axis=0) @ frame.K[:2].astype(np.float32).T / z[rows, None]
        x, y = np.rint(image).astype(np.intp).T
        h, w = depth.shape
        inside = (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
        rows, x, y = rows[inside], x[inside], y[inside]
        pixels = y * w + x
        image_depth = depth.ravel()
        middle = image_depth[pixels]
        surface_z = z[rows]
        tolerance = 0.025 + 0.011 * surface_z
        depth_limit = surface_z + tolerance
        through = middle > depth_limit
        visible = int(np.count_nonzero(middle > 0))
        supported = rows[(middle > 0) & (abs(middle - surface_z) <= 0.72 * tolerance)]
        large_gap = middle[through] - surface_z[through] > 0.12
        rows, pixels, depth_limit = rows[through], pixels[through], depth_limit[through]
        behind = np.ones(len(rows), dtype=np.int8)
        in_front = np.zeros(len(rows), dtype=np.int8)
        for dy, dx in _NEIGHBORS:
            sample = image_depth[pixels + (dy * w + dx)]
            behind += sample > depth_limit
            in_front += (sample > 0) & (sample <= depth_limit)
        # Holes neither support nor contradict clearance. At a silhouette,
        # require a majority of distant rays and limited foreground support.
        reliable = ((behind >= 5) & (in_front <= 2)) | (large_gap & (behind >= 3) & (in_front == 0))
        return rows[reliable], supported, visible

    def update(self, frame):
        if self._stamp is not None and frame.stamp_ns <= self._stamp:
            raise ValueError("Surface mapping requires strictly increasing capture timestamps")
        self._stamp = stamp = frame.stamp_ns
        depth = measured_depth(frame, self.depth_limit_m)
        K = frame.K.astype(np.float32)
        pose = frame.T_map_camera[:3].astype(np.float32)
        if not self._pose_guard.accept(depth, K, pose):
            empty = MeasuredCloud(self.xyz[:0], self.rgb[:0])
            return SurfaceDelta(empty, empty, 0, pose_rejected=True)
        sample_keys, xyz, rgb = self._sample(frame, depth)
        free, supported, visible = self._clearance(frame, depth)

        hits = self._clear_hits
        hits[stamp - self._last_clear > self.evidence_gap_ns] = 0
        hits[supported] = 0
        hits[free] += 1
        self._last_clear[free] = stamp
        existing = match_keys(self.keys, sample_keys)
        present = existing >= 0
        self._last_seen[existing[present]] = stamp
        self._last_seen[supported] = stamp
        hits[existing[present]] = 0
        cleared = hits >= self.confirm_views
        removed = MeasuredCloud(self.xyz[cleared], self.rgb[cleared])

        pending = np.flatnonzero(~present)
        proposed_keys = sample_keys[pending]
        proposed_xyz, proposed_rgb = xyz.take(pending, axis=0), rgb.take(pending, axis=0)
        confirmations = np.ones(len(proposed_keys), dtype=np.int16)
        self._recent_depth = [item for item in self._recent_depth if stamp - item[0] <= self.evidence_gap_ns]
        for _, past_depth, past_K, past_pose in self._recent_depth:
            confirmations[self._pose_guard._previous_support(proposed_xyz, past_depth, past_K, past_pose)] += 1
        accepted = confirmations >= self.confirm_views
        new = MeasuredCloud(proposed_xyz[accepted], proposed_rgb[accepted])
        self._recent_depth.append((stamp, depth, K, pose))
        self._recent_depth = self._recent_depth[-(self.confirm_views - 1):]

        if cleared.any() or len(new.xyz):
            self._merge_voxels(cleared, proposed_keys[accepted], new, stamp)
        return SurfaceDelta(removed, new, visible)

    def _merge_voxels(self, cleared, new_keys, new, stamp):
        """Merge two disjoint sorted runs and gather each attribute only once."""
        old = np.flatnonzero(~cleared)
        fresh = np.arange(len(new_keys))
        total = len(old) + len(fresh)
        if total > self.max_voxels:
            # Preserve the previous age tie-break by partitioning in the same
            # order (surviving model points followed by new observations).
            ages = np.r_[self._last_seen[old], np.full(len(fresh), stamp, dtype=np.int64)]
            retained = np.zeros(total, dtype=bool)
            retained[np.argpartition(ages, total - self.max_voxels)[-self.max_voxels:]] = True
            fresh = fresh[retained[len(old):]]
            old = old[retained[:len(old)]]
        old_keys = self.keys[old]
        new_slots = np.searchsorted(old_keys, new_keys[fresh]) + np.arange(len(fresh))
        old_slots = np.ones(len(old) + len(fresh), dtype=bool)
        old_slots[new_slots] = False
        gather = np.empty(len(old_slots), dtype=np.intp)
        gather[old_slots] = old
        gather[new_slots] = len(self.keys) + fresh

        self.keys = np.concatenate((self.keys, new_keys)).take(gather)
        self.xyz = np.concatenate((self.xyz, new.xyz)).take(gather, axis=0)
        self.rgb = np.concatenate((self.rgb, new.rgb)).take(gather, axis=0)
        self._last_seen = np.r_[self._last_seen, np.full(len(new_keys), stamp, dtype=np.int64)].take(gather)
        self._last_clear = np.r_[self._last_clear, np.zeros(len(new_keys), dtype=np.int64)].take(gather)
        self._clear_hits = np.r_[self._clear_hits, np.zeros(len(new_keys), dtype=np.int16)].take(gather)


def view_depth(points, K, pose, shape, stride):
    """Render the frontmost measured world point in each output cell."""
    height, width = ((n + stride - 1) // stride for n in shape)
    camera_xyz = (points - pose[:3, 3].astype(np.float32)) @ pose[:3, :3].astype(np.float32)
    selected = camera_xyz[:, 2] > 0.08
    z = camera_xyz[selected, 2]
    u, v = np.floor(camera_xyz[selected] @ K[:2].astype(np.float32).T / (z[:, None] * stride) + 0.5).astype(np.intp).T
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    rendered = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(rendered, v[inside] * width + u[inside], z[inside])
    return rendered.reshape((height, width))
