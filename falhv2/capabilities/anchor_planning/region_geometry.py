"""Geometry shared by the offline region planner, audit and 3D inspector."""
from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .anchor_candidates import Station, object_disks, _coarse_and_groups
from .regions_extractor import GridMap, Robot, _disk_mask, safe_centers


def hull_mesh(points):
    """Keep actual 3D hull facets. Hide diagonals between coplanar triangles."""
    points = np.unique(np.asarray(points, dtype=float).reshape(-1, 3), axis=0)
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("Degenerate 3D box or region") from exc
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    reverse = (np.cross(b-a, c-a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    remap = np.full(len(points), -1, dtype=int)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces = remap[faces]
    edges = {}
    for tri, normal in zip(faces.tolist(), hull.equations[:, :3]):
        for p, q in zip(tri, tri[1:] + tri[:1]):
            key = tuple(sorted((p, q)))
            if key in edges and edges[key] @ normal > 1 - 1e-9:
                del edges[key]
            else:
                edges[key] = normal
    return dict(vertices=points[hull.vertices].tolist(), triangles=faces.tolist(),
                edges=[list(e) for e in sorted(edges)], volume_m3=float(hull.volume))


def station_pool(scene, robot_cfg, camera, pose, cfg):
    grid = GridMap.from_scene(scene)
    spec = Robot.from_config(robot_cfg)
    safe = safe_centers(grid, spec)
    _, labels = cv2.connectedComponents(safe.astype(np.uint8), connectivity=4)
    start = int(labels[grid.world_to_cell(pose["x"], pose["y"])])
    if cfg["start_component_only"]:
        if not start:
            raise ValueError("Archived pose is outside the safe grid. Check the map and robot footprint.")
        safe &= labels == start
    disks = [d for d in object_disks(scene["objects"], camera) if d[2] >= 0]
    rows, cols = np.nonzero(safe & _disk_mask(grid, disks))
    stations = []
    for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
        stations.append(Station(i, int(labels[r, c]), (r, c), grid.cell_to_world((r, c))))
    step = max(1, round(cfg["station_spacing_m"] / grid.resolution))
    if step > 1:
        stations = [stations[i] for i in _coarse_and_groups(stations, step)]
    return stations, safe, dict(clearance_m=spec.clearance_m, start_component=start,
                               safe_cells=int(safe.sum()), in_range_cells=len(rows),
                               station_count=len(stations), spacing_cells=step)


def frustum(camera, origin, rotation, distance, margin=0):
    """Camera basis is right, down, forward. Distance here is axial depth."""
    w, h = camera.width, camera.height
    corners = np.array([[margin, margin], [1-margin, margin], [1-margin, 1-margin], [margin, 1-margin]])
    xy = (corners * [w, h] - [camera.cx, camera.cy]) / [camera.fx, camera.fy]
    return (origin + distance * np.column_stack((xy, np.ones(4))) @ rotation.T).tolist()


def screen_boxes(camera, boxes, origins, rotations, cfg, *, diagnostics=None):
    """A convex hull lies in the shrunken frustum iff all source vertices lie in it.

    Return sparse action lists per object, with true region-independent pixel margins.
    Also return conservative bounding rectangles for all potential occluders.
    """
    margin = cfg["frame_margin"]
    max_z = min(camera.fx, camera.fy) * cfg["reference_size_m"] / cfg["min_reference_px"]
    supports, borders, rectangles = [], [], [[] for _ in origins]
    for i, corners in enumerate(boxes):
        delta = corners.mean(axis=0) - origins
        distances = np.linalg.norm(delta, axis=1)
        xyz = (corners - origins[:, None, :]) @ rotations
        z = xyz[:, :, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (xyz[:, :, 0] * camera.fx / z + camera.cx) / camera.width
            v = (xyz[:, :, 1] * camera.fy / z + camera.cy) / camera.height
        bounds = np.column_stack((u.min(1), v.min(1), u.max(1), v.max(1)))
        front = z.min(1) > 1e-7
        # Boxes crossing the focal plane still occlude; bound these by the entire image.
        bounds[~front] = [0., 0., 1., 1.]
        left, top, right, bottom = bounds.T
        border = np.minimum.reduce((left, top, 1-right, 1-bottom))
        in_range = (distances >= camera.min_distance) & (distances <= camera.max_distance)
        framed = in_range & front & (border >= margin)
        good = framed & (z.mean(1) <= max_z)
        if diagnostics is not None:
            diagnostics.append(dict(in_range=int(in_range.sum()), framed=int(framed.sum()),
                                    detailed=int(good.sum())))
        ok = np.flatnonzero(good)
        supports.append(set(ok.tolist()))
        borders.append(dict(zip(ok.tolist(), border[ok].tolist())))
        px = xyz[:, :, 0]*camera.fx + camera.cx*z
        py = xyz[:, :, 1]*camera.fy + camera.cy*z
        extent = ((z.max(1) > 0) & (px.max(1) > 0) & (py.max(1) > 0)
                  & ((px - camera.width*z).min(1) < 0)
                  & ((py - camera.height*z).min(1) < 0))
        clipped = np.clip(bounds, 0, 1)
        for j in np.flatnonzero(extent):
            rectangles[j].append((i, clipped[j]))
    return supports, borders, rectangles


@lru_cache(maxsize=8)
def _rays(width, height, fx, fy, cx, cy, cols):
    rows = max(1, round(cols * height / width))
    x = ((np.arange(cols)+.5)*width/cols - cx)/fx
    y = ((np.arange(rows)+.5)*height/rows - cy)/fy
    u, v = np.meshgrid(x, y)
    return np.stack((u, v, np.ones_like(u)), axis=-1)


def planes(corners):
    """Exact convex half-spaces per original oriented box, never a solid cluster."""
    p = ConvexHull(corners).equations
    return p[np.unique(np.round(p, 10), axis=0, return_index=True)[1]]


def entry_depth(ray, equation, origin):
    """Ray vs convex intersection in camera-depth units. +inf denotes a miss."""
    dirs = ray @ equation[:, :3].T
    offsets = -(equation[:, :3] @ origin + equation[:, 3])
    parallel = np.abs(dirs) < 1e-12
    t = offsets / np.where(parallel, 1., dirs)
    lo = np.maximum(np.max(np.where(dirs < -1e-12, t, -np.inf), axis=-1), 0.)
    hi = np.min(np.where(dirs > 1e-12, t, np.inf), axis=-1)
    return np.where((hi >= lo) & ~np.any(parallel & (offsets < 0), axis=-1), lo, np.inf)


@dataclass
class DepthImage:
    owner: np.ndarray
    silhouettes: dict
    counts: np.ndarray
    pixel_area: float

    def measure(self, members, cfg):
        if not members:
            raise ValueError("A region requires at least one object")
        # One bit per camera sample. The denominator is a union, not the area of the
        # convex envelope, and not a sum that double counts overlapping members.
        union = np.bitwise_or.reduce([self.silhouettes[i] for i in members])
        area = int(np.unpackbits(union).sum())
        hits = self.counts[list(members)]
        fraction = float(hits.sum()) / area if area else 0.
        pixels = float(hits.sum()) * self.pixel_area
        visible = int(np.count_nonzero(hits * self.pixel_area >= cfg["member_pixels"]))
        member_fraction = visible / len(members)
        return dict(visible_fraction=fraction, visible_pixels=pixels, visible_members=visible,
                    visible_member_fraction=member_fraction,
                    qualified=(fraction >= cfg["min_visible_fraction"] and pixels >= cfg["min_visible_pixels"]
                               and member_fraction >= cfg["min_visible_member_fraction"]))


def render_depth(camera, origin, rotation, equations, rectangles, width):
    rays = _rays(camera.width, camera.height, camera.fx, camera.fy, camera.cx, camera.cy, width)
    rows, cols = rays.shape[:2]
    depth = np.full((rows, cols), np.inf)
    owner = np.full((rows, cols), -1, dtype=np.int32)
    masks = {}
    temp = np.zeros_like(owner, dtype=np.uint8)
    world = rays @ rotation.T
    for i, (l, t, r, b) in rectangles:
        sl = np.s_[int(t*rows):math.ceil(b*rows), int(l*cols):math.ceil(r*cols)]
        z = entry_depth(world[sl], equations[i], origin)
        temp[sl] = np.isfinite(z)
        masks[i] = np.packbits(temp)
        temp[sl] = 0
        nearer = z < depth[sl]
        owner[sl][nearer] = i
        depth[sl][nearer] = z[nearer]
    counts = np.bincount(owner[owner >= 0], minlength=len(equations))
    return DepthImage(owner, masks, counts, camera.width*camera.height/(rows*cols))
