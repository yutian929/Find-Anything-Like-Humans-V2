"""Estimate coherent motion of a measured upright face or part of that face."""

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np

from ..models import Box
from ..frontend.rgbd import camera_rays
from .shape import axes


# The tracked boxes have one rotational degree of freedom (world yaw).
# Test rotations around either measured end of an upright face. A sample
# must agree with measured sensor depth at its proposed new location.
_ANGLES = np.deg2rad(np.arange(-124, 125, 4))
_ZERO = len(_ANGLES) // 2
_ROWS = 10
_COLS = 10


@dataclass
class PlanarFace:
    box: Box
    origin: np.ndarray
    tangent: np.ndarray
    width: float
    height: float

    @classmethod
    def from_track(cls, track, voxel):
        box = track.anchor
        if box is None or box.partial:
            return None
        major = int(np.argmax(box.size[:2]))
        width, thickness, height = box.size[[major, 1 - major, 2]]
        # The sensor must resolve both in-plane dimensions independently
        # from thickness. This is an observability condition for a plane.
        if min(width, height) < max(8 * voxel, 2.6 * thickness):
            return None
        tangent = axes(box.yaw)[:, major]
        normal = np.array([-tangent[1], tangent[0], 0.])
        xyz = track.surface.measured_xyz
        if len(xyz) < _ROWS * _COLS:
            return None
        coords = xyz - box.center
        offset = coords @ normal
        plane = np.median(offset)
        near = np.abs(offset - plane) < max(1.5 * voxel, .035)
        if near.mean() < .52:
            return None
        cells = (coords[near] @ tangent / width + .5) * 5
        rows = (coords[near, 2] / height + .5) * 5
        valid = (cells >= 0) & (cells < 5) & (rows >= 0) & (rows < 5)
        if len(np.unique(cells[valid].astype(int) + 5 * rows[valid].astype(int))) < 15:
            return None
        return cls(box, box.center + normal * plane, tangent, width, height)

    @cached_property
    def samples(self):
        offsets = np.linspace(-.39, .39, _COLS) * self.width
        heights = np.linspace(-.42, .42, _ROWS) * self.height
        points = np.tile(self.origin + offsets[:, None] * self.tangent, (_ROWS, 1, 1))
        points[:, :, 2] += heights[:, None]
        return points.astype(np.float32)


def depth_residual(points, frame):
    pts = points.reshape(-1, 3)
    pose = frame.T_map_camera
    cam = (pts - pose[:3, 3].astype('f')) @ pose[:3, :3].astype('f')
    z = cam[:, 2]
    proj = cam @ frame.K[:2].astype('f').T
    uv = np.rint(proj / np.maximum(z[:, None], .1)).astype(np.int32)
    x, y = uv.T
    h, w = frame.raw_depth.shape
    visible = (z > .15) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    flat = np.flatnonzero(visible)
    ix, iy = x[flat], y[flat]
    obs = frame.raw_depth[iy, ix]
    good = np.isfinite(obs) & (obs > .12)
    if frame.person_mask is not None:
        good &= ~frame.person_mask[iy, ix].astype(bool)
    diff = np.full(len(pts), np.nan, dtype=np.float32)
    diff[flat[good]] = obs[good] - z[flat[good]]
    return diff.reshape(points.shape[:-1])


_ROTATIONS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)
_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T.astype(bool)

def _pixel_bounds(frame, low, high):
    pose = frame.T_map_camera
    corners = (np.where(_CORNERS, high, low) - pose[:3, 3]) @ pose[:3, :3]
    rows, cols = frame.raw_depth.shape
    if np.all(corners[:, 2] <= .12):
        return None
    if np.any(corners[:, 2] <= .12):
        return 0, 0, cols, rows
    uv = (corners @ frame.K[:2].T) / corners[:, 2, None]
    left, top = np.maximum(np.floor(uv.min(axis=0)).astype(int), 0)
    right, bottom = np.minimum(np.ceil(uv.max(axis=0)).astype(int) + 1, (cols, rows))
    return (left, top, right, bottom) if right - left >= 4 and bottom - top >= 4 else None


def _sample(frame, anchor, hinges, width):
    """Back-project the visible swept volume and discard masked measurements."""
    center = anchor.center
    low = np.r_[np.min(hinges, axis=0) - width, center[2] - 0.46 * anchor.size[2]]
    high = np.r_[np.max(hinges, axis=0) + width, center[2] + 0.46 * anchor.size[2]]
    roi = _pixel_bounds(frame, low, high)
    if roi is None:
        return np.empty((0, 3))
    x0, y0, x1, y1 = roi
    pose = frame.T_map_camera
    depth = frame.raw_depth[y0:y1:2, x0:x1:2]
    valid = np.isfinite(depth) & (depth > 0.10) & (depth <= 7.0)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask[y0:y1:2, x0:x1:2]
    y, x = np.nonzero(valid)
    z = depth[y, x]
    rays = camera_rays(x0 + 2*x, y0 + 2*y, frame.K)
    points = (rays * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    return points[(points[:, 2] >= low[2]) & (points[:, 2] < high[2])]


def _score_hinge(points, hinge, closed_direction, width, anchor):
    xy = points[:, :2] - hinge
    radius2 = np.einsum("ij,ij->i", xy, xy)
    nearby = (radius2 >= (0.12 * width - 1e-10) ** 2) & (radius2 < (1.13 * width) ** 2)
    xy = xy[nearby]
    radius = np.sqrt(radius2[nearby])
    z = (points[nearby, 2] - anchor.center[2]) / anchor.size[2]
    vertical_bin = np.clip(np.floor((z + 0.46) * (6 / 0.92)).astype(int), 0, 5)
    u, v = closed_direction
    center_angle = np.arctan2(xy[:, 1] * u - xy[:, 0] * v, xy @ closed_direction)
    # A point falls within the plane corridor only in this angular interval.
    # The subsequent plane and radial tests retain the scoring boundaries.
    margin = np.arcsin(np.minimum(0.052 / radius, 1.)) + 1e-10
    step = _ANGLES[1] - _ANGLES[0]
    first = np.maximum(np.ceil((center_angle - margin - _ANGLES[0]) / step).astype(int), 0)
    stop = np.minimum(np.floor((center_angle + margin - _ANGLES[0]) / step).astype(int) + 1, len(_ANGLES))
    angle_count = np.maximum(stop - first, 0)
    offsets = np.cumsum(angle_count)
    total = int(offsets[-1]) if len(offsets) else 0
    sample = np.repeat(np.arange(len(xy)), angle_count)
    angle = np.repeat(first + angle_count - offsets, angle_count) + np.arange(total)

    directions = (_ROTATIONS @ np.array(((u, v), (-v, u))))[angle]
    xy = xy[sample]
    along = np.einsum("ij,ij->i", xy, directions) / width
    distance = np.abs(xy[:, 1] * directions[:, 0] - xy[:, 0] * directions[:, 1])
    valid = (along >= 0.12) & (along < 0.95) & (distance < 0.052)
    angle, along, distance = angle[valid], along[valid], distance[valid]
    horizontal_bin = ((along - 0.12) * (8 / 0.83)).astype(int)
    index = angle * 48 + horizontal_bin * 6 + vertical_bin[sample[valid]]
    histogram = np.bincount(index, minlength=len(_ANGLES) * 48).reshape(len(_ANGLES), 48)
    count = np.bincount(angle, minlength=len(_ANGLES))
    distance_sum = np.bincount(angle, weights=distance, minlength=len(_ANGLES))
    return (histogram >= 2).sum(axis=1) / 48 - (0.2 / 0.052) * distance_sum / np.maximum(count, 1)


class Reading(NamedTuple):
    side: int
    angle: float
    bands: tuple[int, int]
    score: float
    stable_remainder: bool = True


@dataclass
class DepthReference:
    raw_depth: np.ndarray
    K: np.ndarray
    T_map_camera: np.ndarray
    stamp_ns: int
    person_mask: np.ndarray | None = None

    @classmethod
    def capture(cls, frame, face):
        # Crop the angular sweep before retaining a reference. The calibrated
        # intrinsics below use pixel coordinates in this decimated crop.
        padding = np.array([1.5*face.width, 1.5*face.width, .55*face.height])
        low, high = face.origin - padding, face.origin + padding
        roi = _pixel_bounds(frame, low, high)
        if roi is None:
            return None
        x0, y0, x1, y1 = roi
        x0 -= x0 % 2
        y0 -= y0 % 2
        depth = frame.raw_depth[y0:y1:2, x0:x1:2].copy()
        if frame.person_mask is not None:
            depth[frame.person_mask[y0:y1:2, x0:x1:2].astype(bool)] = 0
        intrinsics = frame.K.copy()
        intrinsics[0, 2] -= x0
        intrinsics[1, 2] -= y0
        intrinsics[:2] *= .5
        return cls(depth, intrinsics, frame.T_map_camera.copy(), frame.stamp_ns)


def measure(face, frame, prior_side=0, prior_angle=0., reference=None):
    closed = depth_residual(face.samples, frame)
    known = np.isfinite(closed)
    distance = np.linalg.norm(face.origin - frame.T_map_camera[:3, 3])
    tolerance = .025 + .005 * distance**2
    same = known & (np.abs(closed) < tolerance)
    supported = known.sum(axis=1) >= _COLS * .4
    if supported.sum() < 3:
        return None
    displaced = supported & (same.sum(axis=1) < .5 * known.sum(axis=1))
    if displaced.sum() < 2:
        if same.sum() >= max(30, .70 * known.sum()):
            return Reading(0, 0., (0, _ROWS), 1.)
        return None
    # Separate still bands from a contiguous changed portion. Unknown bands
    # can bridge the range; they cannot themselves vote for a displacement.
    rows = np.flatnonzero(displaced)
    lo, hi = int(rows[0]), int(rows[-1]) + 1
    # A separate part needs measured stationary surface beyond its boundary.
    # A few noisy cells or a missing image border cannot establish a body.
    static = supported & ~displaced
    partial = max(static[:lo].sum(), static[hi:].sum()) >= 3
    # Keep the angle even when a partial turn is ambiguous. A later full-height
    # measurement may corroborate the angle without corroborating the split.
    stable = supported & (same.sum(axis=1) >= .70 * known.sum(axis=1))
    stable_remainder = not partial or max(stable[:lo].sum(), stable[hi:].sum()) >= 3
    lower, upper = (-.5, .5) if not partial else ((lo - .15) / _ROWS - .5, (hi + .15) / _ROWS - .5)
    center = face.origin.copy()
    center[2] += .5 * (lower + upper) * face.height
    box = Box(center, np.array([face.width, .01, (upper-lower)*face.height]), face.box.yaw)
    u = face.tangent[:2]
    hinges = np.stack((center[:2] - .5*face.width*u, center[:2] + .5*face.width*u))
    pts = _sample(frame, box, hinges, face.width)
    if reference is not None:
        # An unrelated wall can support a very convincing alternate plane.
        # A point that was already visible there before motion is static.
        difference = depth_residual(pts, reference)
        normal = np.array([-face.tangent[1], face.tangent[0], 0.])
        rest_face = np.abs((pts - face.origin) @ normal) <= tolerance + .10 * face.width
        pts = pts[rest_face | ~np.isfinite(difference) | (np.abs(difference) > tolerance)]
    if len(pts) < 30:
        return None
    options = []
    for side in ((prior_side,) if prior_side else (-1, 1)):
        score = _score_hinge(pts, hinges[int(side>0)], -side*u, face.width, box)
        # Within the spatial resolution of the fit, favor the continuous pose.
        ranked = score - .09 * np.minimum(1., np.abs(_ANGLES - prior_angle))
        idx = int(ranked.argmax())
        options.append((float(score[idx]), side, float(_ANGLES[idx]), float(score[_ZERO])))
    score, side, angle, ref = max(options)
    if score < .47 or score < ref + .08 or abs(angle) < np.deg2rad(8):
        return None
    return Reading(side, angle, (lo, hi) if partial else (0, _ROWS), score, stable_remainder)


def _rotate(points, pivot, angle):
    return (points - pivot) @ axes(angle).T + pivot


def published_cloud(track):
    motion = getattr(track, 'articulation', None)
    interior = getattr(motion, 'interior', None)
    if interior is None or not motion.angle:
        return track.xyz, track.colors
    return np.vstack((track.xyz, interior[0])), np.vstack((track.colors, interior[1]))


@dataclass
class FaceMotion:
    """Reference, last confirmed pivot and transient two-view verification."""
    face: PlanarFace
    side: int = 0
    angle: float = 0.
    bands: tuple = (0, _ROWS)
    verified: bool = False
    pending: Reading | None = field(default=None, repr=False)
    pending_ns: int = 0
    reference: DepthReference | None = field(default=None, repr=False)
    moving_points: np.ndarray | None = field(default=None, repr=False)
    point_surface: object = field(default=None, repr=False)
    interior: tuple | None = field(default=None, repr=False)
    interior_reference: tuple | None = field(default=None, repr=False)

    def returned_to_reference(self, frame):
        lower, upper = self.bands
        rest = self.face.samples[lower:upper]
        moved = _rotate(rest, self.pivot, self.angle)
        separated = np.linalg.norm(moved - rest, axis=2) > .14
        residual = depth_residual(rest, frame)
        old = depth_residual(moved, frame)
        distance = np.linalg.norm(self.face.origin - frame.T_map_camera[:3, 3])
        tolerance = .025 + .005 * distance**2
        known = separated & np.isfinite(residual)
        same = known & (np.abs(residual) < tolerance)
        through = separated & (old > tolerance + .04)
        return (same.sum() >= max(12, .70 * known.sum(), .35 * separated.sum())
                and through.sum() >= max(10, .40 * separated.sum())
                and (same.sum(axis=1) >= 2).sum() >= 3
                and (through.sum(axis=1) >= 2).sum() >= 3)

    def closing_pose(self, frame):
        """Resolve small angles at a known pivot, including short partial panels."""
        samples = self.face.samples[slice(*self.bands)]
        distance = np.linalg.norm(self.face.origin - frame.T_map_camera[:3, 3])
        tolerance = min(.085, .025 + .005 * distance**2)
        previous = _rotate(samples, self.pivot, self.angle)
        at_old = depth_residual(previous, frame)
        rest = depth_residual(samples, frame)
        same = np.abs(rest) < tolerance
        separated = np.linalg.norm(previous - samples, axis=2) > 1.6 * tolerance
        beyond = separated & (at_old > 1.4 * tolerance)
        if (same.mean() >= .85 and beyond.sum() >= max(8, .50 * separated.sum())
                and (beyond.sum(axis=1) >= 2).sum() >= 3):
            return Reading(0, 0., (0, _ROWS), 1.)
        if not self.whole or abs(self.angle) < np.deg2rad(12.):
            return None
        # Compare measured support across the entire face. Use one denominator
        # for all poses, so an edge-on or occluded pose gets no free votes.
        baseline = (np.abs(at_old) < tolerance).sum()
        if same.mean() >= .45 and same.sum() >= baseline + .18 * same.size and beyond.sum() >= 10:
            closed = Reading(0, 0., (0, _ROWS), 1.)
        else:
            closed = None
        if baseline > .48 * same.size:
            return None
        angles = np.sign(self.angle) * np.deg2rad(np.arange(12, 29, 4))
        poses = np.stack([_rotate(samples, self.pivot, angle) for angle in angles])
        depth = depth_residual(poses, frame)
        support = np.abs(depth) < tolerance
        counts = support.sum(axis=(1, 2))
        idx = counts.argmax()
        if (counts[idx] >= max(.28 * same.size, same.sum() + .15 * same.size, baseline + .15 * same.size)
                and (support[idx].sum(axis=1) >= 2).sum() >= 4
                and (support[idx].sum(axis=0) >= 2).sum() >= 5
                and (rest < -1.4 * tolerance).sum() >= .20 * same.size):
            return Reading(self.side, angles[idx], self.bands, counts[idx] / same.size)
        return closed

    def mixed_reference_view(self, view, frame):
        """Defer a deep, unresolved mask spanning a known panel and its background."""
        face = self.face
        box = view.observation.box
        if (min(box.size[:2]) < .35 * face.width or box.size[2] < .70 * face.height
                or box.size[2] > 1.30 * face.height):
            return False
        half = .5 * face.width * np.abs(face.tangent)
        half[2] = .5 * face.height
        bounds = _pixel_bounds(frame, face.origin-half, face.origin+half)
        if bounds is None:
            return False
        x0,y0,x1,y1 = bounds
        left,top,right,bottom = view.observation.mask_bbox
        overlap = max(0,min(x1,right)-max(x0,left)) * max(0,min(y1,bottom)-max(y0,top))
        if overlap < .65 * max((x1-x0)*(y1-y0), (right-left)*(bottom-top)):
            return False
        pts = view.surface.measured_xyz - face.origin
        normal = np.array([-face.tangent[1], face.tangent[0], 0.])
        depth = np.abs(pts @ normal)
        along = np.abs(pts @ face.tangent)
        edge = (depth < .18) & (along > .25 * face.width) & (along < .65 * face.width)
        return (edge.sum() >= 12 and np.ptp(pts[edge, 2]) > .45 * face.height
                and (depth > .24 * face.width).sum() > .12 * len(pts))

    def explains_panel(self, view):
        if not self.side or not self.verified:
            return False
        points = view.surface.measured_xyz
        face = self.face
        if not self.whole:
            return self._covers_opening_and_leaf(points, view.observation.box)
        if len(points) < 30 or view.observation.box.diagonal < .65 * face.box.diagonal:
            return False
        relative = points - face.origin
        normal = np.array([-face.tangent[1], face.tangent[0], 0.])
        along = relative @ face.tangent
        fits = ((np.abs(relative @ normal) < .095) & (np.abs(along) < .56 * face.width)
                & (np.abs(relative[:, 2]) < .55 * face.height))
        box = view.observation.box
        if (self.angle and np.linalg.norm(box.center - face.origin) < .24 * face.width
                and .85 < box.size[2] / face.height < 1.15
                and .80 < max(box.size[:2]) / face.width < 1.2
                and np.mean(np.abs(along) < .58 * face.width) > .8):
            return True
        return (fits.mean() > .55 and np.ptp(along[fits]) > .48 * face.width
                and np.ptp(relative[fits, 2]) > .48 * face.height)

    def _covers_opening_and_leaf(self, points, box):
        """A single mask spanning the moving panel and the exposed recess is a composite view."""
        if abs(self.angle) < np.deg2rad(25) or len(points) < 60:
            return False
        part = self.part_box()
        width, _, height = part.size
        if box.size[2] < .6 * height or max(box.size[:2]) < .75 * width:
            return False
        # Require separated, vertically distributed measurements on both sides of the
        # reference face. An object seen through the opening alone must stay independent.
        face = self.face
        normal = np.array([-face.tangent[1], face.tangent[0], 0.])
        if (part.center - face.origin) @ normal < 0:
            normal *= -1
        depth = (points - face.origin) @ normal
        along = (points - face.origin) @ face.tangent
        at_height = np.abs(points[:, 2] - part.center[2]) < .65 * height
        local = (points - part.center) @ axes(part.yaw)
        leaf = (at_height & (depth > .10) & (np.abs(local[:, 0]) < .65 * width)
                & (np.abs(local[:, 1]) < min(.15, .26 * width)))
        inside = (at_height & (depth < -.08) & (depth > -min(.9, 1.3 * width))
                  & (np.abs(along) < .62 * width))
        if leaf.sum() < .12 * len(points) or inside.sum() < .12 * len(points):
            return False
        return ((leaf | inside).mean() >= .58 and np.ptp(along[inside]) > .45 * width
                and np.ptp(points[inside, 2]) > .45 * height
                and np.ptp(points[leaf, 2]) > .45 * height)

    def update_interior(self, frame, voxel, max_gap_s):
        if self.whole or not self.angle:
            self.interior_reference = self.interior = None
            return False
        if frame.rgb is None or abs(self.angle) < np.deg2rad(25):
            return False
        face = self.face
        lower, upper = self.bands
        samples = face.samples[lower:upper]
        roi = _pixel_bounds(frame, samples.min(axis=(0, 1)), samples.max(axis=(0, 1)))
        if roi is None:
            return False
        left, top, right, bottom = roi
        depth = frame.raw_depth[top:bottom, left:right]
        valid = np.isfinite(depth) & (depth > .1)
        if frame.person_mask is not None:
            valid &= ~frame.person_mask[top:bottom, left:right].astype(bool)
        for observation in frame.observations:
            if observation.box is not None and observation.box.diagonal < .60 * face.box.diagonal:
                x0, y0, x1, y1 = observation.mask_bbox
                valid[max(0, y0-top):max(0, y1-top), max(0, x0-left):max(0, x1-left)] = False
        rows, cols = np.nonzero(valid)
        pose = frame.T_map_camera
        rays = camera_rays(cols + left, rows + top, frame.K) @ pose[:3, :3].T
        relative = pose[:3, 3] - face.origin
        normal = np.array([-face.tangent[1], face.tangent[0], 0.])
        if relative @ normal > 0:
            normal *= -1
        if relative @ normal >= -.15:
            return False
        crossing = relative - rays * ((relative @ normal) / np.maximum(rays @ normal, .001))[:, None]
        points = relative + rays * depth[rows, cols, None]
        behind = points @ normal
        inside = (behind > .09) & (behind < min(.85, 1.2 * face.width))
        for locations in (crossing, points):
            heights = locations[:, 2] / face.height + .5
            inside &= ((np.abs(locations @ face.tangent) < .47 * face.width)
                       & (heights > lower / _ROWS) & (heights < upper / _ROWS))
        xyz = (points[inside] + face.origin).astype(np.float32)
        colors = frame.rgb[rows[inside] + top, cols[inside] + left]
        cells, indices = np.unique(np.floor(xyz / voxel).astype(np.int32), axis=0, return_index=True)
        previous = self.interior_reference
        self.interior_reference = frame.stamp_ns, set(map(tuple, cells))
        if previous is None or frame.stamp_ns - previous[0] > max_gap_s * 1e9:
            # At low frame rates there may be a single unobstructed exposure.
            # Export only measured returns supported by a second range estimate.
            if getattr(frame, "depth_hint", None) is None or len(indices) < 80:
                return False
            yy, xx = rows[inside][indices], cols[inside][indices]
            estimate = frame.depth_hint[yy+top, xx+left]
            z = depth[yy, xx]
            good = np.isfinite(estimate) & (np.abs(z-estimate) < .022+.012*z)
            if good.sum() < max(60, .45*len(indices)):
                return False
            stable = indices[good]
        else:
            stable = indices[[tuple(cell) in previous[1] for cell in cells]]
        if len(stable) < 12:
            return False
        selected = stable[::max(1, int(np.ceil(len(stable) / 512)))]
        self.interior = xyz[selected], colors[selected]
        return True

    @property
    def whole(self):
        return self.bands == (0, _ROWS)

    @property
    def pivot(self):
        return self.face.origin + .5 * self.side * self.face.width * self.face.tangent

    def pivot_unresolved(self, frame):
        """Test clearance at the locus shared by every observed rotation."""
        if not self.side or not self.whole:
            return False
        offsets = np.linspace(-.40, .40, 12) * self.face.height
        points = np.tile(self.pivot, (len(offsets), 1))
        points[:, 2] += offsets
        residual = depth_residual(points, frame)
        known = np.isfinite(residual)
        distance = np.linalg.norm(self.pivot - frame.T_map_camera[:3, 3])
        clear = residual > .06 + .005 * distance**2
        return known.sum() < 6 or clear.sum() < .70 * known.sum()

    def as_dict(self):
        # Static planar geometry can agree with its reference before the
        # first angular motion. This does not establish a mechanical joint.
        state = "reference" if not self.side else ("closed" if self.angle == 0 else
                "ajar" if abs(self.angle) < np.pi/4 else "open")
        box = self.part_box()
        geometry = (dict(center_m=box.center.tolist(), size_m=box.size.tolist(), yaw_rad=box.yaw)
                    if box is not None else None)
        return dict(state=state if self.verified else "unknown", geometry=geometry,
                    angle_deg=float(np.rad2deg(self.angle)), moving_whole=self.whole)

    def part_box(self):
        if not self.side or not self.angle or self.whole:
            return None
        lo, hi = self.bands
        face = self.face
        center = _rotate(face.origin, self.pivot, self.angle)
        center[2] += ((lo + hi) / (2 * _ROWS) - .5) * face.height
        size = np.array([face.width, .045, (hi - lo) * face.height / _ROWS])
        yaw = np.arctan2(face.tangent[1], face.tangent[0]) + self.angle
        return Box(center, size, float(yaw))

    def checkpoint(self):
        box = self.face.box
        return dict(center=box.center.tolist(), size=box.size.tolist(), yaw=float(box.yaw),
                    origin=self.face.origin.tolist(), tangent=self.face.tangent.tolist(),
                    width=float(self.face.width), height=float(self.face.height),
                    side=int(self.side), angle=float(self.angle), bands=self.bands, verified=self.verified)

    @classmethod
    def restore(cls, record):
        box = Box(np.array(record["center"]), np.array(record["size"]), record["yaw"])
        face = PlanarFace(box, np.array(record["origin"]), np.array(record["tangent"]),
                          record["width"], record["height"])
        return cls(face, record["side"], record["angle"], tuple(record["bands"]), record["verified"])

    def changed_since_reference(self, frame, bands):
        ref = self.reference
        if ref is None or frame.stamp_ns - ref.stamp_ns > 6_000_000_000:
            return False
        lo, hi = bands
        samples = self.face.samples[lo:hi].reshape(-1, 3)
        rays = samples - ref.T_map_camera[:3, 3]
        axial_depth = rays @ ref.T_map_camera[:3, 2]
        old = depth_residual(samples, ref)
        distance = np.linalg.norm(self.face.origin - ref.T_map_camera[:3, 3])
        tolerance = .025 + .005 * distance**2
        backed = np.isfinite(old) & (np.abs(old) <= tolerance) & (axial_depth > .12)
        # Project actual previously observed points, including their relief,
        # rather than comparing two camera views to a perfect rectangle.
        points = samples[backed] + rays[backed] * (old[backed] / axial_depth[backed])[:, None]
        residual = depth_residual(points, frame)
        seen = np.isfinite(residual)
        if seen.sum() < max(12, .40 * len(samples)):
            return False
        current_range = np.linalg.norm(self.face.origin - frame.T_map_camera[:3, 3])
        error = .025 + .005 * max(distance, current_range)**2
        return np.count_nonzero(np.abs(residual[seen]) > error) >= .55 * seen.sum()

    def verified_swing(self, frame, reading):
        """Check both poses against both depth images before accepting a brief turn."""
        ref = self.reference
        if (not self.verified or self.angle or ref is None or not reading.side
                or reading.score < .72 or not 0 < frame.stamp_ns - ref.stamp_ns <= 8_500_000_000
                or (self.side and (not self.whole or reading.side != self.side))
                or (reading.bands != (0, _ROWS) and reading.stable_remainder)):
            return False
        face = self.face
        pivot = face.origin + .5 * reading.side * face.width * face.tangent
        rest = face.samples
        moved = _rotate(rest, pivot, reading.angle)
        distance = np.linalg.norm(face.origin - frame.T_map_camera[:3, 3])
        tolerance = min(.10, .025 + .005 * distance**2)
        # A newly visible plane must occupy previously empty space. Across
        # the old face, look for loss of the original surface as well.
        at_target = depth_residual(moved, frame)
        agrees = np.abs(at_target) < tolerance
        appeared = agrees & (depth_residual(moved, ref) > tolerance + .02)
        changed = ((np.abs(depth_residual(rest, ref)) < tolerance + .04)
                   & (depth_residual(rest, frame) < -tolerance - .02))
        return (agrees.sum() >= max(.58 * rest.shape[0] * rest.shape[1], .68 * np.isfinite(at_target).sum())
                and changed.sum() >= 30 and appeared.sum() >= 30
                and (appeared.sum(axis=1) >= 2).sum() >= 7
                and (appeared.sum(axis=0) >= 3).sum() >= 4)

    def observe(self, frame, track, result, *, max_gap_s=1.8, verify_pose_changes=False):
        reading = measure(self.face, frame, self.side, self.angle, self.reference)
        returned = self.angle != 0 and self.returned_to_reference(frame)
        corroborated = False
        if (verify_pose_changes and self.angle and (returned or reading is None or not reading.side or
                (abs(self.angle) > np.deg2rad(30) and abs(reading.angle) < np.deg2rad(26)))):
            pose = self.closing_pose(frame)
            if pose is not None:
                reading = pose
                returned = not pose.side
                corroborated = True
        if returned:
            reading = Reading(0, 0., (0, _ROWS), 1.)
        if reading is None:
            return False
        stamp = frame.stamp_ns
        previous, self.pending = self.pending, reading
        gap, self.pending_ns = stamp - self.pending_ns, stamp
        if not self.verified and reading.side:
            return False
        if verify_pose_changes and not self.side and reading.side and self.reference is not None:
            # Lateral depth registration bias near the image edge can look
            # like a rotating face after a camera turn. Wait for a comparable
            # reference before declaring an object's first mechanical pivot.
            prior, now = self.reference.T_map_camera, frame.T_map_camera
            if (prior[:3, 2] @ now[:3, 2] < .9994
                    or np.linalg.norm(prior[:3, 3] - now[:3, 3]) > .10):
                self.pending = None
                return False
        swing = verify_pose_changes and self.verified_swing(frame, reading)
        if swing:
            self.side = reading.side
            self.bands = (0, _ROWS)
        consistent = (previous is not None and gap <= max_gap_s * 1e9 and previous.side == reading.side
                      and abs(previous.angle - reading.angle) <= np.deg2rad(8.) + .8 * gap * 1e-9)
        if not (returned or swing or corroborated or consistent):
            return False
        if (reading.side == 0 and (self.reference is None or
                frame.stamp_ns - self.reference.stamp_ns > 1_000_000_000)):
            if (not verify_pose_changes or self.reference is None or self.side
                    or np.isfinite(depth_residual(self.face.samples, frame)).mean() >= .75):
                self.reference = DepthReference.capture(frame, self.face)
        if not self.verified:
            self.verified = True
            result.changed_tracks.add(track.local_track_id)
        if abs(reading.angle - self.angle) < np.deg2rad(6) and reading.angle != 0:
            return bool(self.side)
        if self.angle == reading.angle:
            return bool(self.side)
        if not self.side:
            if min(reading.score, previous.score) < .60 or not self.changed_since_reference(frame, reading.bands):
                return False
            # Both views must support the same stationary remainder. The
            # union keeps brief occlusion from shrinking the moving face.
            bands = min(previous.bands[0], reading.bands[0]), max(previous.bands[1], reading.bands[1])
            if bands != (0, _ROWS) and not reading.stable_remainder:
                return False
            self.side = reading.side
            self.bands = bands
        delta = reading.angle - self.angle
        self.angle = reading.angle
        old = track.surface
        xyz = old.xyz.copy()
        if self.whole:
            xyz = _rotate(xyz, self.pivot, delta).astype(old.xyz.dtype)
            track.box = replace(self.face.box, center=_rotate(self.face.box.center, self.pivot, self.angle),
                                yaw=self.face.box.yaw + self.angle)
        else:
            # Move only the measured slice of the front face. Side and back
            # surfaces at the same height stay with the fixed body.
            if self.moving_points is None or self.point_surface is not old:
                lo, hi = self.bands
                height = (xyz[:, 2] - self.face.origin[2]) / self.face.height + .5
                normal = np.array([-self.face.tangent[1], self.face.tangent[0], 0.])
                original = _rotate(xyz, self.pivot, -(self.angle - delta))
                self.moving_points = ((height >= lo / _ROWS) & (height <= hi / _ROWS)
                                      & (np.abs((original - self.face.origin) @ normal) < .075))
            selected = self.moving_points
            xyz[selected] = _rotate(xyz[selected], self.pivot, delta)
        track.surface = type(old)(xyz, old.colors, old.measured)
        self.point_surface = track.surface
        track.free_cells.clear()
        track.geometry_revision += 1
        track.box_fitted_revision = track.geometry_revision
        result.changed_tracks.add(track.local_track_id)
        result.events.append(dict(type="articulated", track=track.key, part="measured_face",
                                  angle_deg=round(float(np.rad2deg(self.angle)), 1)))
        return True


def update_faces(tracks, projections, frame, result, config, project, motion_gap_s):
    managed = set()
    for track in tracks:
        local_id = track.local_track_id
        if track.global_id is None or not len(projections[local_id].rows):
            continue
        motion = track.articulation
        if motion is None:
            if track.anchor is None or track.anchor is track.face_checked_anchor:
                continue
            track.face_checked_anchor = track.anchor
            face = PlanarFace.from_track(track, config.voxel_m)
            if face is None:
                continue
            motion = track.articulation = FaceMotion(face)
        revision = track.geometry_revision
        gap = max(config.absence_reset_s, motion_gap_s)
        if motion.observe(frame, track, result, max_gap_s=gap, verify_pose_changes=config.verify_pose_changes):
            managed.add(local_id)
        if motion.update_interior(frame, config.voxel_m, gap):
            track.geometry_revision += 1
            track.box_fitted_revision = track.geometry_revision
            result.changed_tracks.add(local_id)
            result.events.append(dict(type='interior_updated', track=track.key, points=len(motion.interior[0])))
        if track.geometry_revision != revision:
            projections[local_id] = project(track.surface, frame)
    return managed
