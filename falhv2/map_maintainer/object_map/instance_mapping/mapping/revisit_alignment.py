"""Local alignment of revisited RGB-D views, independent of object labels."""
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from ..frontend.rgbd import camera_rays


@dataclass(frozen=True)
class _View:
    stamp: int
    origin: np.ndarray
    forward: np.ndarray
    xyz: np.ndarray
    descriptors: np.ndarray


def _estimate(source, target, origin):
    """Fit horizontal rigid motion only. Depth and height remain measured."""
    if len(source) < 14 or not np.isfinite(source).all() or not np.isfinite(target).all():
        return None
    x, y = source[:, :2].copy(), target[:, :2].copy()
    # Z and scale provide independent vetoes. RANSAC is only an inlier seed.
    fit, mask = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=.045, maxIters=128)
    if fit is None or not np.isfinite(fit).all() or abs(np.linalg.norm(fit[0, :2]) - 1.) > .04:
        return None
    heights = np.abs(source[:, 2] - target[:, 2]) < .045
    keep = (mask.ravel() != 0) & heights
    for _ in range(2):
        if keep.sum() < max(13, .55 * len(x)):
            return None
        a, b = x[keep], y[keep]
        c = a - a.mean(0)
        cov = c.T @ (b - b.mean(0))
        angle = np.arctan2(cov[0, 1]-cov[1, 0], np.trace(cov))
        if abs(angle) > .115:
            return None
        cs, sn = np.cos(angle), np.sin(angle)
        rotation = np.array([[cs, -sn], [sn, cs]])
        shift = np.median(b - a @ rotation.T, axis=0)
        error = np.linalg.norm(x @ rotation.T + shift - y, axis=1)
        keep = heights & (error < .045)
    if keep.sum() < max(13, .60 * len(x)):
        return None
    # An independently moving parcel must not drag the map. Require spatially
    # distributed evidence, including points away from the dominant cluster.
    a = source[keep]
    if (np.linalg.norm(np.ptp(a[:, :2], axis=0)) < 1.0
            or np.mean(np.linalg.norm(a - np.median(a, axis=0), axis=1) > .4) < .22
            or np.ptp(a[:, 2]) < .35):
        return None
    # A translated door or monitor can dominate the inliers. Require support
    # away from its vertical plane as well as along it.
    xy = a[:, :2] - np.median(a[:, :2], axis=0)
    normal = np.linalg.eigh(xy.T @ xy)[1][:, 0]
    if np.count_nonzero(np.abs(xy @ normal) > .07) < max(3, .12 * len(a)):
        return None
    before = np.median(np.linalg.norm(x[keep] - y[keep], axis=1))
    after = np.median(error[keep])
    displacement = origin[:2] @ rotation.T + shift - origin[:2]
    if (not .065 <= before <= .30 or after > min(.020, .17 * before)
            or np.linalg.norm(displacement) > .17):
        return None
    delta = np.eye(4)
    delta[:2, :2], delta[:2, 3] = rotation, shift
    return delta


def _match(current, reference):
    # One reference descriptor cannot vote for many similar corners.
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        current.descriptors, reference.descriptors, k=2)
    best = {}
    for a, b in matches:
        if a.distance <= 54 and a.distance < .76 * b.distance:
            if a.trainIdx not in best or a.distance < best[a.trainIdx].distance:
                best[a.trainIdx] = a
    if len(best) < 14:
        return None
    src = current.xyz[[m.queryIdx for m in best.values()]]
    dst = reference.xyz[list(best)]
    return _estimate(src, dst, current.origin)


class RevisitAlignment:
    """Keep raw anchors and a bounded second view of each overlap region."""
    def __init__(self):
        self.views = deque(maxlen=96)
        self.overlaps = deque(maxlen=48)
        self._departed = set()
        self._last_stamp = None
        self.detector = cv2.ORB_create(nfeatures=1100, nlevels=4, fastThreshold=12)

    def _describe(self, frame):
        depth = frame.raw_depth
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        points, descriptors = self.detector.detectAndCompute(gray, None)
        if len(points) < 14:
            return None
        uv = np.array([p.pt for p in points])
        u, v = np.rint(uv).astype(int).T
        z = depth[v, u]
        ok = np.isfinite(z) & (z > .3) & (z < 4.5)
        if frame.person_mask is not None:
            ok &= ~frame.person_mask[v, u].astype(bool)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ok &= np.abs(depth[v+dy, u+dx] - z) < .04 + .01*z
        rows = np.flatnonzero(ok)
        # Balance regions with different texture densities.
        cells = u[rows] // 10 + (v[rows] // 10) * ((gray.shape[1]+9)//10)
        rows = rows[np.unique(cells, return_index=True)[1]]
        if len(rows) < 14:
            return None
        pose = frame.T_map_camera
        camera = camera_rays(*uv[rows].T, frame.K) * z[rows, None]
        xyz = camera @ pose[:3, :3].T + pose[:3, 3]
        return _View(frame.stamp_ns, pose[:3, 3], pose[:3, 2], xyz, descriptors[rows])

    def correction(self, frame):
        if frame.rgb is None or frame.raw_depth is None or min(frame.raw_depth.shape) < 64:
            return None
        pose = frame.T_map_camera
        # An old frame from the same continuous sweep is not a revisit.
        # Switching between such anchors can give a static object apparent
        # motion. Require a departure from the matching neighbourhood, or
        # a break in observations long enough to start a separate visit.
        horizon = 8_000_000_000
        gap = self._last_stamp is not None and frame.stamp_ns - self._last_stamp >= horizon
        self._last_stamp = frame.stamp_ns
        self._departed.intersection_update(ref.stamp for ref in self.views)
        candidates = []
        new = True
        for ref in self.views:
            dot = pose[:3, 2] @ ref.forward
            dist = np.linalg.norm(pose[:3, 3] - ref.origin)
            if gap or dot < .62 or dist > .65:
                self._departed.add(ref.stamp)
            if dot < .62 or dist > .65:
                continue
            if dist < .23 and dot > .975:
                new = False
            if ref.stamp in self._departed and frame.stamp_ns - ref.stamp >= horizon:
                candidates.append((dist + 3 * (1-dot), ref))
        if not new and not candidates:
            return None
        current = self._describe(frame)
        if current is None:
            return None
        for _, ref in sorted(candidates, key=lambda pair: pair[0])[:3]:
            delta = _match(current, ref)
            if delta is not None:
                # A further turn may see only the far edge of this view.
                # Save directly anchored features only. Never re-anchor from
                # another overlap, which could accumulate drift indefinitely.
                R, t = delta[:3, :3], delta[:3, 3]
                if not any(current.forward @ v.forward > .991 and
                           np.linalg.norm(current.origin - v.origin) < .12 for v in self.overlaps):
                    self.overlaps.append(replace(current, xyz=current.xyz @ R.T + t))
                return delta
        alternatives = []
        for ref in self.overlaps:
            dot = current.forward @ ref.forward
            if dot > .82 and current.stamp - ref.stamp >= horizon:
                dist = np.linalg.norm(current.origin - ref.origin)
                if dist < .5:
                    alternatives.append((dist + 3 * (1-dot), ref))
        for _, ref in sorted(alternatives, key=lambda pair: pair[0])[:3]:
            delta = _match(current, ref)
            if delta is not None:
                return delta
        if new:
            self.views.append(current)
        return None

    def align(self, frame):
        delta = self.correction(frame)
        if delta is None:
            return frame
        rotation, shift = delta[:3, :3], delta[:3, 3]
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        observations = []
        for obs in frame.observations:
            box = obs.box
            if box is not None:
                box = replace(box, center=rotation @ box.center + shift, yaw=box.yaw + yaw)
            xyz = (obs.xyz @ rotation.T + shift).astype(obs.xyz.dtype)
            observations.append(replace(obs, box=box, xyz=xyz))
        return replace(frame, T_map_camera=delta @ frame.T_map_camera, observations=observations,
                       context_transform=delta)
