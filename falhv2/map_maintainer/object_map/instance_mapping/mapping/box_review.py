"""Bounded geometry checks for publishing unusually large object boxes."""

from dataclasses import replace

import numpy as np

from ..frontend.rgbd import camera_rays
from .observed_geometry import _fit_box
from .shape import axes, box_corners, footprint_yaw


def large_box(box):
    x, y, z = box.size
    return max(x, y, z) >= 1.50 and (int(x >= 0.80) + int(y >= 0.80) + int(z >= 0.80)) >= 2


def weak_box_support(box, xyz):
    """Find corner-supported boxes and envelopes around multiple vertical surfaces."""
    if len(xyz) < 12 or box.size.min() < 0.50:
        return None
    points = xyz[::max(1, (len(xyz) + 511) // 512)]
    local = (points - box.center) @ axes(box.yaw)
    half = box.size / 2
    if np.mean((np.abs(local) >= 0.70 * half).all(axis=1)) >= 0.55:
        return "corner_supported"
    # A wall and floor can bound an empty room corner despite excellent
    # coverage on both planes. Require face interiors (not just frame rails).
    if min(box.size[:2]) >= .85 and max(box.size[:2]) >= 1.4 and box.size[2] >= .9:
        scaled = np.abs(local) / half
        base = (local[:, 2] < -half[2] + .16) & (scaled[:, :2] < .8).all(axis=1)
        wall = ((scaled[:, :2].max(axis=1) > .78) & (scaled[:, :2].min(axis=1) < .75)
                & (scaled[:, 2] < .75))
        if base.mean() > .08 and wall.mean() > .15 and (scaled < .60).all(axis=1).mean() < .06:
            return "floor_and_wall"
    if min(box.size[:2]) < .90 or box.size[2] < 0.80:
        return None
    on_sides = np.zeros(len(points), dtype=bool)
    for axis in (0, 1):
        coordinate = local[:, axis]
        near_edge = np.abs(coordinate) >= half[axis] - min(0.24, 0.10 * box.size[axis])
        transverse = [1 - axis, 2]
        side = np.zeros(len(points), dtype=bool)
        for face in (near_edge & (coordinate < 0), near_edge & (coordinate >= 0)):
            if np.count_nonzero(face) < max(12, 0.12 * len(points)):
                continue
            patch = local[face][:, transverse]
            span = np.ptp(patch, axis=0)
            if np.any(span < (0.95, 0.70)):
                continue
            bins = np.minimum(((patch - patch.min(axis=0)) / span * 5).astype(int), 4)
            interior = ((bins > 0) & (bins < 4)).all(axis=1)
            if len(np.unique(bins[interior, 0] * 5 + bins[interior, 1])) >= 4:
                side |= face
        if not side.any():
            return None
        on_sides |= side
    return "multiple_vertical_surfaces" if np.mean(on_sides) >= 0.58 else None


def large_clear_volume(box, frame):
    """Test free space inside the OBB on at most 484 rays of original depth."""
    pose = frame.T_map_camera
    corners = (box_corners(box) - pose[:3, 3]) @ pose[:3, :3]
    if np.all(corners[:, 2] <= 0.08):
        return None
    height, width = frame.raw_depth.shape
    if np.any(corners[:, 2] <= .08):
        # A box crossing the camera plane cannot be bounded by projecting
        # its vertices. Sample the full image and let ray intersection clip it.
        low, high = np.array([0, 0]), np.array([width - 1, height - 1])
    else:
        pixels = corners @ frame.K[:2].T / corners[:, 2, None]
        low = np.maximum(np.floor(pixels.min(axis=0)), 0).astype(int)
        high = np.minimum(np.ceil(pixels.max(axis=0)), (width - 1, height - 1)).astype(int)
    if np.any(high - low < 10):
        return None
    x, y = (np.unique(np.rint(np.linspace(a, b, 22)).astype(int)) for a, b in zip(low, high))
    x, y = (values.ravel() for values in np.meshgrid(x, y))
    directions = camera_rays(x, y, frame.K)
    rotation = axes(box.yaw)
    rays = directions @ pose[:3, :3].T @ rotation
    rays = np.where(np.abs(rays) < 1e-10, 1e-10, rays)
    origin = (pose[:3, 3] - box.center) @ rotation
    half = box.size / 2
    a, b = (-half - origin) / rays, (half - origin) / rays
    enter = np.maximum(np.minimum(a, b).max(axis=1), 0)
    leave = np.maximum(a, b).min(axis=1)
    scale = np.linalg.norm(directions, axis=1)
    length = (leave - enter) * scale
    crosses = length >= 0.50
    depth = frame.raw_depth[y, x]
    valid = crosses & np.isfinite(depth) & (depth > 0.1) & ((depth - enter) * scale >= -0.06)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask[y, x]
    count = np.count_nonzero(valid)
    if count < max(36, 0.45 * np.count_nonzero(crosses)):
        return None
    free = (np.minimum(depth, leave) - enter) * scale
    clear = valid & (free >= np.maximum(0.50, 0.72 * length))
    if np.count_nonzero(clear) >= 0.86 * count and np.median(free[valid]) >= 0.75:
        return True
    return False if np.count_nonzero(clear) <= 0.40 * count else None


def support_fit(track, voxel_m=.025):
    """Correct a diagonal anchor only when a broad, measured top spans the object."""
    box, surface = track.box, track.surface
    x, y, z = box.size
    if (track.hits < 8 or track.anchor is None or max(x, y) < .55 or min(x, y) < .24
            or z >= max(x, y) or track.settling_geometry or track.pending_move is not None
            or track.motion_step is not None or track.replacement is not None
            or track.articulation is not None or surface.measured_count < 320
            or surface.measured_fraction < .70):
        return None
    points = surface.measured_xyz
    height = np.median(points[:, 2])
    top = points[np.abs(points[:, 2] - height) <= .04]
    if len(top) < .55 * len(points) or box.center[2] + .5 * z - height > .14:
        return None
    yaw = footprint_yaw(top, box, voxel_m)
    if yaw is None:
        return None
    # A small visible patch may be a rectangle too. Require both ends
    # of the old footprint, independently of sparse vertical support.
    xy = top[:, :2] - box.center[:2]
    near, far = np.quantile(xy @ axes(box.yaw)[:2, :2], (.02, .98), axis=0)
    if np.any(np.minimum(-near, far) < .38 * box.size[:2]):
        return None
    basis = axes(yaw)[:2, :2]
    local = (points[:, :2] - box.center[:2]) @ basis
    low, high = np.quantile(local, (.01, .99), axis=0)
    # Legs or feet may contribute less than one percent of a dense top.
    below = local[points[:, 2] < height - .08]
    if len(below) >= 8:
        feet = np.quantile(below, (.02, .98), axis=0)
        low, high = np.minimum(low, feet[0]), np.maximum(high, feet[1])
    size, offset = high - low, .5 * (high + low)
    if (min(size) < .20 or np.prod(size) > .80 * x * y
            or np.linalg.norm(offset) > .12 * max(x, y)):
        return None
    # Demand coverage of the interior and all corners. Two upright faces
    # or a clipped L-shaped shelf cannot establish a rectangular top.
    uv = xy @ basis
    cells = np.clip(((uv - low) / size * 4).astype(int), 0, 3)
    hits = np.bincount(cells[:, 0] * 4 + cells[:, 1], minlength=16)
    occupied = hits >= max(3, .008 * len(top))
    if occupied.sum() < 13 or not occupied[[0, 3, 12, 15]].all():
        return None
    return replace(box, yaw=yaw, center=box.center + np.r_[basis @ offset, 0.], size=np.r_[size, z])


def upright_candidate(track):
    """Only revisit complete, tall, stationary solids with extensive real depth."""
    x, y, z = track.box.size
    return (track.hits >= 10 and not track.box.partial and z >= 1. and z > max(x, y)
            and min(x, y) >= .35 and track.anchor is not None and not track.anchor.partial
            and track.support is None and not track.settling_geometry and track.pending_move is None
            and track.motion_step is None and track.replacement is None
            and track.articulation is None
            and track.surface.measured_count >= 512 and track.surface.measured_fraction >= .80)


def _face_scores(points, angles):
    """Score two perpendicular visible faces, not the area of their convex hull."""
    x, y = points[:, :2].T[..., None]
    c, s = np.cos(angles), np.sin(angles)

    def sides(values):
        # The outer quintiles lie inside the two faces of an L-shaped return.
        k = len(values) // 5
        edges = np.partition(values, (k, -k-1), axis=0)[[k, -k-1]]
        return np.abs(values - edges[:, None]) < .065

    along, across = sides(x*c+y*s), sides(y*c-x*s)
    best = np.zeros(len(angles))
    for a in along:
        for b in across:
            distinct = np.minimum((a & ~b).mean(0), (b & ~a).mean(0))
            best = np.maximum(best, np.where(distinct >= .16, (a | b).mean(0), 0.))
    return best


def _sample_faces(surface):
    xyz = surface.measured_xyz
    return xyz[np.arange(512) * len(xyz) // 512]


def _supported_corner(track, surface, yaw):
    """Check the winning heading in 3D before treating the two strips as faces."""
    local = (_sample_faces(surface) - track.box.center) @ axes(yaw)
    k = len(local) // 5
    bounds = np.partition(local[:, :2], (k, -k-1), axis=0)[[k, -k-1]]
    middle = np.abs(local[:, 2]) < .30 * track.box.size[2]
    for x in bounds[:, 0]:
        dx = local[:, 0] - x
        a = np.abs(dx) < .065
        for y in bounds[:, 1]:
            dy = local[:, 1] - y
            b = np.abs(dy) < .065
            # A cylinder can have two perpendicular tangents but has no
            # measured corner. Disconnected rails must not vote for faces.
            if np.mean(dx*dx + dy*dy < .06**2) < .025:
                continue
            first, second = a & ~b, b & ~a
            if (min(first.mean(), second.mean()) >= .16
                    and min((first & middle).mean(), (second & middle).mean()) >= .05):
                return True
    return False


def _surface_scores(surface, angles):
    return _face_scores(_sample_faces(surface), angles)


def supported_upright(track, surface, yaw):
    """Recheck the current fused points rather than persisting a fit flag."""
    return (upright_candidate(track) and surface.measured_count >= 512
            and surface.measured_fraction >= .80 and _surface_scores(surface, [yaw])[0] >= .58
            and _supported_corner(track, surface, yaw))


def loses_face_support(track, yaw):
    """A minimum-area diagonal can cut across both faces of a solid."""
    current, proposed = _surface_scores(track.surface, [track.box.yaw, yaw])
    return current >= .58 and proposed + .035 < current and _supported_corner(track, track.surface, track.box.yaw)


def _upright_fit(track, yaw):
    """Fit horizontal bounds only. Keep the established vertical limits."""
    box = track.box
    if not _supported_corner(track, track.surface, yaw):
        return None
    fitted = _fit_box(track.surface, yaw, False, upright=True)
    size = fitted.size[:2]
    if (min(size) < .35 or max(size) > 2.5 * min(size)
            or not .65 <= np.prod(size) / np.prod(box.size[:2]) <= 1.35):
        return None
    offset = fitted.center[:2] - box.center[:2]
    if np.linalg.norm(offset) > min(.22, .27 * max(box.size[:2])):
        return None
    return replace(box, center=box.center + np.r_[offset, 0.], size=np.r_[size, box.size[2]], yaw=yaw)


def _adjacent(old, proposed, peer):
    """A neighbor can disambiguate a noisy return only across a shared boundary."""
    if abs(proposed.center[2] - peer.center[2]) > .5 * max(proposed.size[2], peer.size[2]):
        return False
    rotation = axes(peer.yaw)[:2, :2]
    sep = np.abs((proposed.center[:2] - peer.center[:2]) @ rotation)
    gaps = sep - .5 * (proposed.size[:2] + peer.size[:2])
    axis = int(np.argmax(gaps))
    if not -.035 <= gaps[axis] <= .10 or gaps[1-axis] > -.23:
        return False
    direction = rotation[:, axis]
    radius = np.abs(direction @ axes(old.yaw)[:2, :2]) @ (.5 * old.size[:2])
    before = abs((old.center[:2] - peer.center[:2]) @ direction) - radius - peer.size[axis]/2
    return before < min(-.04, gaps[axis] - .035)


def upright_fits(tracks):
    """Use strong two-face evidence first. Never propagate a borrowed heading."""
    angles = np.deg2rad(np.arange(-45., 45., 3.))
    strong, weak = [], []
    for track in tracks:
        scores = _surface_scores(track.surface, np.r_[angles, track.box.yaw])
        index = int(scores[:-1].argmax())
        best = scores[index]
        if best >= .83:
            # Avoid rotating a stable box on the plateau of the same peak.
            near = scores[:-1] >= best - .012
            peak = np.exp(4j * angles[near]).mean()
            if abs(peak) < .85:
                continue
            yaw = float(np.angle(peak) * .25)
            fitted = _upright_fit(track, yaw)
            if fitted is not None:
                strong.append(fitted)
                if best > scores[-1] + .07:
                    yield track, fitted
        elif best >= .58:
            weak.append((track, scores))
    for track, scores in weak:
        for peer in strong:
            idx = int(np.argmin(np.abs(np.sin(2 * (angles - peer.yaw)))))
            # A noisy neighbor must already support this orientation.
            # Do not snap differently angled cabinets to the same heading.
            preferred = angles[scores[:-1].argmax()]
            if (abs(np.sin(2 * (preferred - peer.yaw))) > np.sin(np.deg2rad(16.))
                    or scores[idx] < max(.58, scores[-1] + .035, scores.max() - .05)):
                continue
            fitted = _upright_fit(track, peer.yaw)
            if fitted is not None and _adjacent(track.box, fitted, peer):
                yield track, fitted
                break
