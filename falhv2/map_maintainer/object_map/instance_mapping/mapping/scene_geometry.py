"""Cross-check candidate geometry against floor calibration and map-edge occlusion."""

from dataclasses import replace

import numpy as np

from ..frontend.rgbd import camera_rays
from .observed_geometry import _Surface, _cells, _fit_box
from .panel_geometry import hollow_grazing_panel


def _blocked_edge(xy, origin, grid):
    """A map boundary alone isn't a wall. Require an intervening occupied band."""
    size = np.array([grid.width, grid.height])
    cell = (xy - grid.origin) / grid.resolution
    start = (origin - grid.origin) / grid.resolution
    if np.any(start < 0) or np.any(start >= size):
        return None
    outside = np.any((cell < 0) | (cell >= size), axis=1)
    if np.count_nonzero(outside) < max(4, .035 * len(cell)):
        return None
    # Use at most 32 bearings, with an endpoint margin for registration noise.
    end = cell[outside][::max(1, (int(outside.sum()) + 31) // 32)]
    delta = end - start
    distances = np.linalg.norm(delta, axis=1)
    steps = min(256, max(2, int(np.ceil(distances.max()))))
    ratio = np.arange(1, steps) / steps
    ij = np.floor(start + delta[:, None, :] * ratio[None, :, None]).astype(int)
    within = ((ij >= 0) & (ij < size)).all(axis=2)
    interior = within & (ratio * distances[:, None] * grid.resolution > .35)
    interior &= (1 - ratio) * distances[:, None] * grid.resolution > .40
    # A single occupied pixel can intercept every ray to a small object.
    # Check for a neighbouring occupied cell before accepting a hit.
    # Work on the sampled region plus a one-cell border. A full building
    # grid may be much larger than the depth camera's range.
    x, y = ij[interior].T
    if not len(x):
        return None
    x0, x1 = max(0, x.min() - 1), min(grid.width, x.max() + 2)
    y0, y1 = max(0, y.min() - 1), min(grid.height, y.max() + 2)
    rows = grid.rows[grid.height-y1:grid.height-y0]
    raster = np.frombuffer("".join(row[x0:x1] for row in rows).encode("ascii"), dtype=np.uint8)
    occupied = raster.reshape(y1-y0, x1-x0)[::-1] == ord("#")
    wall = np.zeros_like(occupied)
    vertical = occupied[1:] & occupied[:-1]
    horizontal = occupied[:, 1:] & occupied[:, :-1]
    wall[1:] |= vertical
    wall[:-1] |= vertical
    wall[:, 1:] |= horizontal
    wall[:, :-1] |= horizontal
    hits = np.zeros_like(interior)
    hits[interior] = wall[y - y0, x - x0]
    return outside if hits.any(axis=1).mean() >= .70 else None


def _visible_beyond_grid(obs, frame, grid, blocked):
    """A navigation obstacle need not occlude the camera at object height.

    Keep a measured patch only when separate rays outside its image bounds
    also see a substantial area past the same edge. Reflections confined
    to one mask and depth completion alone do not establish visibility.
    """
    pose, raw = frame.T_map_camera, frame.raw_depth
    points = obs.xyz[blocked]
    pixels = obs.pixels[blocked]
    depth = (points - pose[:3, 3]) @ pose[:3, 2]
    measured = (depth > .1) & (np.abs(raw.ravel()[pixels] - depth) <= .05 + .018 * depth)
    if frame.person_mask is not None:
        measured &= ~frame.person_mask.ravel()[pixels].astype(bool)
    if measured.sum() < max(12, .60 * len(points)):
        return False

    # Use the most frequently crossed edge, not the farthest outlier.
    low = np.asarray(grid.origin)
    high = low + grid.resolution * np.array([grid.width, grid.height])
    xy = points[measured, :2]
    axis_votes = np.vstack(((xy < low).sum(0), (xy >= high).sum(0)))
    side, axis = np.unravel_index(axis_votes.argmax(), axis_votes.shape)
    h, w = raw.shape
    step = max(1, min(h, w) // 40)
    v, u = np.mgrid[step//2:h:step, step//2:w:step]
    left, top, right, bottom = obs.mask_bbox
    valid = (u < left) | (u >= right) | (v < top) | (v >= bottom)
    z = raw[v, u]
    valid &= np.isfinite(z) & (z > .1)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask[v, u].astype(bool)
    rays = camera_rays(u[valid], v[valid], frame.K)
    coordinate = (rays @ pose[axis, :3]) * z[valid] + pose[axis, 3]
    beyond = coordinate - high[axis] if side else low[axis] - coordinate
    seen = beyond > 2 * grid.resolution
    if seen.sum() < max(12, .015 * z.size):
        return False
    return np.ptp(u[valid][seen]) >= .15 * w or np.ptp(v[valid][seen]) >= .15 * h


def _range_axes(xyz, origin):
    offset = xyz[:, :2] - origin[:2]
    center = offset.mean(axis=0)
    forward = center / max(1e-6, np.linalg.norm(center))
    return offset @ forward, offset @ np.array([-forward[1], forward[0]])


def _clipped_face(xyz, origin):
    """Recover a tall foreground panel from a narrow, edge-truncated mask."""
    along, across = _range_axes(xyz, origin)
    if np.ptp(along) < max(1., 2.5 * np.ptp(across)):
        return None
    # Find a sparse band behind the dominant foreground. Continuous walls
    # at a grazing angle must survive even if their depth span is large.
    ordered = np.sort(along)
    n = len(ordered)
    step = 1 + n // 100
    left, right = int(.45*n), int(.90*n)
    gaps = ordered[left+step:right+step] - ordered[left:right]
    cut = left + int(gaps.argmax())
    gap = ordered[cut+step] - ordered[cut]
    if gap < max(.11, .065 * ordered[cut]):
        return None
    near = along <= ordered[cut] + .35 * gap
    front = xyz[near]
    # A substantial near plane is required, not just a few occluding points.
    if np.ptp(front[:, 2]) < .65:
        return None
    xy = front[:, :2] - front[:, :2].mean(axis=0)
    if np.linalg.eigvalsh(xy.T @ xy)[0] > len(xy) * .045**2:
        return None
    depressed = np.median(xyz[~near, 2]) + .35 < np.median(front[:, 2])
    return near if depressed or gap > .24 else None


def _room_volume(xyz, origin, floor):
    """Look for a floor continuing into the distance through an opening."""
    along, across = _range_axes(xyz, origin)
    low = xyz[:, 2] < floor + .16
    if low.mean() < .10 or np.count_nonzero(low) < 12:
        return False
    depth, width = np.ptp(np.quantile(np.stack((along, across)), [.02, .98], axis=1), axis=0)
    if depth < max(1.35, 1.25 * width):
        return False
    # A long wall seen obliquely also has a long floor seam. Require a
    # two-dimensional patch of ground, well inside the mask's depth range.
    span = np.ptp(np.quantile(along[low], [.05, .95]))
    ground = xyz[low, :2]
    centered = ground - ground.mean(axis=0)
    return span > .90 and np.linalg.eigvalsh(centered.T @ centered)[0] > len(ground) * .09**2


def _inconsistent_layers(obs, frame):
    """Do not turn two incompatible ranges in a single mask into one solid.

    Distinct visible faces are legitimate. Require a large empty interval
    and independent evidence that the two layers cannot share this view.
    """
    pose = frame.T_map_camera
    guide = getattr(frame, "depth_hint", None)
    if guide is None and (obs.box.center - pose[:3, 3]) @ pose[:3, 2] > .5 * obs.box.diagonal:
        return False
    depth = (obs.xyz - pose[:3, 3]) @ pose[:3, 2]
    span = np.ptp(depth)
    if span < .6:
        return False
    ordered = np.sort(depth)
    gaps = np.diff(ordered)
    cut = int(gaps.argmax())
    if gaps[cut] < max(.45, .6 * span) or not .25 <= (cut + 1) / len(depth) <= .75:
        return False
    # A single RGB-D frame cannot observe a layer behind the camera.
    if ordered[cut] < 0 < ordered[cut + 1]:
        return True
    if guide is None:
        return False
    # A completion offset alone is harmless. Look for two ranges that
    # disagree with the local depth guide in opposite directions.
    reference = guide.ravel()[obs.pixels]
    valid = np.isfinite(reference) & (reference > .1)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask.ravel()[obs.pixels].astype(bool)
    near = depth <= ordered[cut]
    error = depth - reference
    return (np.mean(valid[near] & (error[near] < -.25 * gaps[cut])) >= .8
            and np.mean(valid[~near] & (error[~near] > .25 * gaps[cut])) >= .8)


def _guided_panel(obs, frame):
    """Keep folds on a vertical sheet, rejecting depth spread the guide disproves."""
    guide = getattr(frame, "depth_hint", None)
    if guide is None:
        return None
    xy = obs.xyz[:, :2]
    sample = xy[::max(1, len(xy)//256)]
    center = np.median(sample, axis=0)
    offset = sample - center
    normal = np.linalg.eigh(offset.T @ offset)[1][:, 0]
    residual = (xy - center) @ normal
    residual -= np.median(residual)
    keep = np.abs(residual) <= .18
    # A few disagreeing pixels do not justify replacing the original fit.
    if not .75 <= keep.mean() <= .95:
        return None
    pose = frame.T_map_camera
    rays = obs.xyz - pose[:3, 3]
    depth = rays @ pose[:3, 2]
    reference = guide.ravel()[obs.pixels]
    valid = (depth > .1) & (reference > .1) & np.isfinite(reference)
    if frame.person_mask is not None:
        valid &= ~frame.person_mask.ravel()[obs.pixels].astype(bool)
    if valid.mean() < .9 or valid[~keep].mean() < .9:
        return None
    # Check the same rays, allowing a common offset between depth sources.
    # Require a thinner plane globally and independent support on the tails.
    shift = (rays[valid, :2] @ normal) * (reference[valid] / depth[valid] - 1.)
    guided = residual[valid] + shift
    guided -= np.median(guided)
    if (guided.std() > .65 * residual[valid].std()
            or np.mean(np.abs(guided[~keep[valid]]) < .13) < .7):
        return None
    keep |= ~valid
    # Trimming depth spread can leave widely separated horizontal islands.
    # Do not promote a single enclosing box across an unobserved gap.
    face = xy[keep] - xy[keep].mean(axis=0)
    along = face @ np.linalg.eigh(face.T @ face)[1][:, 1]
    if np.diff(np.sort(along)).max() > max(.4, .2 * np.ptp(along)):
        return np.zeros_like(keep)
    return keep


def _detached_panel_returns(points, origin):
    """Trim sparse returns behind a broad upright surface with a clear gap."""
    xy = points[:, :2]
    center = xy.mean(axis=0)
    offset = xy - center
    normal = np.linalg.eigh(offset.T @ offset)[1][:, 0]
    if (origin[:2] - center) @ normal > 0:
        normal = -normal
    residual = offset @ normal
    ordered = np.sort(residual)
    gaps = np.diff(ordered)
    cut = int(gaps.argmax())
    if gaps[cut] < max(.18, .4 * np.ptp(ordered)) or cut + 1 < .8 * len(xy):
        return None
    keep = residual <= ordered[cut]
    # A connected side, a second broad face, or a protrusion past the
    # silhouette may belong to the same object. Preserve the whole mask.
    # Refit on the main face so the stray returns cannot rotate its outline.
    face = xy[keep] - xy[keep].mean(axis=0)
    normal, tangent = np.linalg.eigh(face.T @ face)[1].T
    along = offset @ tangent
    lo, hi = along[keep].min(), along[keep].max()
    if (hi - lo <= 3 * np.ptp(face @ normal) or np.ptp(points[keep, 2]) < .9 * np.ptp(points[:, 2])
            or along.min() < lo - .1 * (hi - lo) or along.max() > hi + .1 * (hi - lo)):
        return None
    cells = np.clip(((along - lo) * 8 / (hi - lo)).astype(int), 0, 7)
    return keep if len(np.unique(cells[keep])) >= 7 and len(np.unique(cells[~keep])) <= 3 else None


def _outside_samples(obs, frame):
    """Sample just outside a mask, ignoring people and holes."""
    h, w = frame.raw_depth.shape
    # At most 96 mask samples. Ignore duplicate pixels and person masks.
    y, x = np.divmod(obs.pixels[::(len(obs.xyz)+95)//96], w)
    u = (x[:, None] + np.array([16, -16, 0, 0, 32, -32, 0, 0])).ravel()
    v = (y[:, None] + np.array([0, 0, 16, -16, 0, 0, 32, -32])).ravel()
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    pixels = np.unique(v[inside]*w + u[inside])
    if obs.mask_cells is not None:
        pixels = pixels[~obs.mask_cells[_cells(pixels, w)]]
    else:
        left, top, right, bottom = obs.mask_bbox
        y, x = np.divmod(pixels, w)
        pixels = pixels[(x < left) | (x >= right) | (y < top) | (y >= bottom)]
    if frame.person_mask is not None:
        pixels = pixels[~frame.person_mask.ravel()[pixels].astype(bool)]
    d = frame.raw_depth.ravel()[pixels]
    valid = np.isfinite(d) & (d > .1)
    if np.count_nonzero(valid) < 24:
        return None
    return d[valid], pixels[valid]


def _through_opening(obs, frame):
    """Check whether a large volume is background behind a much nearer rim."""
    if min(obs.box.size) < 1. or obs.mask_cells is None or obs.box.partial:
        return False
    pose = frame.T_map_camera
    centered = obs.xyz - obs.xyz.mean(axis=0)
    # A sloping wall can span a room. It still forms a coherent surface.
    if np.linalg.eigvalsh(centered.T @ centered)[0] < len(centered) * .15**2:
        return False
    depth = (obs.xyz - pose[:3, 3]) @ pose[:3, 2]
    lo, hi = np.quantile(depth, [.05, .95])
    if hi - lo < 1.:
        return False
    samples = _outside_samples(obs, frame)
    if samples is None:
        return False
    ranges, pixels = samples
    near = ranges < lo - .5
    if near.mean() < .25:
        return False
    # A single occluding corner is insufficient. Check the vertical extent
    # of the near edge independently of the distant, non-planar mask.
    rows = pixels[near] // frame.raw_depth.shape[1]
    return np.ptp(np.quantile(rows, [.05, .95])) >= .5 * (obs.mask_bbox[3] - obs.mask_bbox[1])


def _floor_neighbours(obs, frame):
    """Return measured heights and pixel indices around the mask."""
    samples = _outside_samples(obs, frame)
    if samples is None:
        return None
    d, pixels = samples
    v, u = np.divmod(pixels, frame.raw_depth.shape[1])
    transform = frame.T_map_camera
    heights = d * (camera_rays(u, v, frame.K) @ transform[2, :3]) + transform[2, 3]
    return heights, pixels


def _floor_glare(obs, frame, floor):
    """Check a saturated patch against measured ground just outside its mask."""
    if (len(obs.xyz) < 48 or obs.mask_cells is None or max(obs.box.size[:2]) < .20
            or np.mean(np.min(obs.colors, axis=1) >= 248) < .60):
        return False
    z = obs.xyz[:, 2]
    height = np.median(z)
    if abs(height - floor) > .08 or np.mean(np.abs(z - height) < .09) < .85:
        return False
    surrounding = _floor_neighbours(obs, frame)
    if surrounding is None:
        return False
    return np.mean(np.abs(surrounding[0] - height) < .045) >= .50


def _guided_floor(obs, frame, outside, floor):
    """Check the candidate and surrounding ring independently in the depth guide."""
    guide = getattr(frame, "depth_hint", None)
    if guide is None:
        return False
    pose = frame.T_map_camera

    def heights(pixels):
        y, x = np.divmod(pixels[::(len(pixels)+127)//128], guide.shape[1])
        d = guide[y, x]
        valid = np.isfinite(d) & (d > .10)
        if valid.sum() < max(12, .75 * len(d)):
            return None
        rays = camera_rays(x[valid], y[valid], frame.K)
        return d[valid] * (rays @ pose[2, :3]) + pose[2, 3]

    reference, patch = heights(outside), heights(obs.pixels)
    if reference is None or patch is None:
        return False
    level = np.median(reference)
    return (abs(level - floor) < .18 and np.mean(np.abs(reference - level) < .04) >= .65
            and abs(np.median(patch) - level) < .020 and np.mean(np.abs(patch - level) < .04) >= .80)


def _distant_floor(obs, frame, outside, z, floor):
    """Resolve noisy long-range floor returns against the local depth guide."""
    guide = getattr(frame, "depth_hint", None)
    if guide is None or max(obs.box.size[:2]) < .20:
        return False
    distance = np.median(frame.raw_depth.ravel()[obs.pixels])
    # Stereo range uncertainty grows with squared distance. Still demand
    # tight local agreement of the depth guide and cap the allowance.
    tolerance = min(.13, .025 + .004 * distance**2)
    if (not np.isfinite(distance) or distance < 3. or abs(np.median(z)) > tolerance
            or np.mean(np.abs(z) < tolerance + .07) < .80):
        return False
    # A stable measured step wins over smoothed completion. For a noisy
    # patch require a lower tail at floor level and independent support
    # in a surrounding ring. Use relative height to cancel depth bias.
    low, high = np.quantile(z, [.10, .90])
    if low > .5 * tolerance or high - low < .055:
        return False
    return _guided_floor(obs, frame, outside, floor)


def _broad_floor(obs, frame, floor):
    """A floor filling the lower field of view may have no exposed rim."""
    guide = getattr(frame, "depth_hint", None)
    h, w = frame.raw_depth.shape
    short, long = sorted(obs.box.size[:2])
    if (guide is None or len(obs.pixels) < 200 or obs.mask_bbox[3] < h - 2
            or short < .7 or long < 1.3 or obs.box.size[2] > .16):
        return False
    # Require extensive measured ground in two dimensions, not a narrow
    # diagonal edge or the horizontal top of a raised support.
    rows = np.arange(192) * len(obs.pixels) // 192
    points = obs.xyz[rows, :2]
    centered = points - points.mean(axis=0)
    if np.linalg.eigvalsh(centered.T @ centered)[0] < len(rows) * .14**2:
        return False
    pixels = obs.pixels[rows]
    y, x = np.divmod(pixels, w)
    pose = frame.T_map_camera
    scale = camera_rays(x, y, frame.K) @ pose[2, :3]
    for depth in (frame.raw_depth, guide):
        z = depth[y, x] * scale + pose[2, 3] - floor
        valid = np.isfinite(z) & (depth[y, x] > .1)
        if (valid.mean() < .80 or np.mean(np.abs(z[valid]) < .10) < .90
                or abs(np.median(z[valid])) > .07):
            return False
    return True


def _floor_pattern(obs, frame, floor):
    """Require surface evidence as well as a low box."""
    if _broad_floor(obs, frame, floor):
        return True
    evidence = _floor_neighbours(obs, frame)
    if evidence is None:
        return False
    surrounding, pixels = evidence
    near = np.abs(surrounding - floor) < .12
    long = max(obs.box.size[:2])
    if np.count_nonzero(near) < 20:
        return False
    # Floor spanning the field of view may border mostly furniture. Require
    # corroboration if only a small part of the perimeter is visible.
    if near.mean() < .30 and not (long > .55 and near.mean() >= .15
                                 and _guided_floor(obs, frame, pixels[near], floor)):
        return False
    level = np.median(surrounding[near])
    # A threshold viewed at grazing incidence has a taller noise band than
    # a nearby sticker. Require most returns to remain inside that band.
    z = obs.xyz[:, 2] - level
    if _distant_floor(obs, frame, pixels[near], z, floor):
        return True
    if long > .55:
        return np.mean(np.abs(z) < .085) >= .72 and np.median(z) < .035
    if np.mean(np.abs(z) < .045) < .80 or np.median(z) >= .018:
        return False
    # Near the camera dark plastic and bundled wires may have almost no
    # reliable depth relief. Protect a compact, contrasting volume rather
    # than making assumptions about the detector's class vocabulary.
    if long >= .10 and obs.box.size[2] >= .015 and frame.rgb is not None:
        exterior = frame.rgb.reshape(-1, 3)[pixels[near]]
        # Floor between individual strands can dominate the median colour
        # of a cable bundle. Protect compact, high-contrast detail as well.
        contrast = np.median(obs.colors, axis=0) - np.median(exterior, axis=0)
        brightness = obs.colors.mean(axis=1)
        if np.max(np.abs(contrast)) >= 40 or brightness.std() >= 35:
            return False
    return True


def _refit(obs, keep, shape):
    if np.count_nonzero(keep) < max(12, .32 * len(keep)):
        return None
    points, colors, pixels = obs.xyz[keep], obs.colors[keep], obs.pixels[keep]
    height, width = shape
    y, x = np.divmod(pixels, width)
    cells = np.zeros(((height+7)//8) * ((width+7)//8), dtype=bool)
    cells[_cells(pixels, width)] = True
    surface = _Surface(points, colors, np.ones(len(points), dtype=bool))
    box = _fit_box(surface, obs.box.yaw, obs.box.partial or keep.mean() < .80)
    return replace(obs, xyz=points, colors=colors, pixels=pixels, box=box, mask_cells=cells,
                   mask_bbox=(int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1))


def check_scene(obs, frame, grid, floor, *, build_floor_patterns=True):
    """Reject physically inconsistent masks before they can grow a persistent track."""
    origin = frame.T_map_camera[:3, 3]
    box = obs.box
    if box is None or len(obs.xyz) < 4:
        return None
    if box.diagonal >= .6 and len(obs.xyz) >= 64 and _inconsistent_layers(obs, frame):
        return None
    keep = None
    if box.partial and max(box.size[:2]) >= 1. and box.size[2] >= .65 and len(obs.xyz) >= 64:
        keep = _clipped_face(obs.xyz, origin)
    if keep is None and hollow_grazing_panel(obs, frame):
        return None
    if keep is None and box.size[2] >= 1. and min(box.size[:2]) >= .4 and len(obs.xyz) >= 80:
        if _through_opening(obs, frame):
            return None
        keep = _guided_panel(obs, frame)
        if keep is None:
            keep = _detached_panel_returns(obs.xyz, origin)
    if origin[2] > floor + .45 and box.center[2] - .5*box.size[2] < floor + .12:
        if box.center[2] < floor + .2 and _floor_glare(obs, frame, floor):
            return None
        z = obs.xyz[:, 2] - floor
        below = z < -.10
        if (keep is None and box.size[2] >= 1.15 and max(box.size[:2]) >= 1.4
                and _room_volume(obs.xyz, origin, floor)):
            return None
        # A few bad depths under a mat do not invalidate its visible top.
        if below.mean() > .40 and np.mean(z < .14) > .80:
            return None
        if below.any():
            keep = ~below if keep is None else keep & ~below
    if grid is not None and grid.resolution > 0:
        # Cheap enclosing-sphere test avoids ray sampling away from the edge.
        x, y = box.center[:2] - grid.origin
        margin = min(x, y, grid.width*grid.resolution-x, grid.height*grid.resolution-y)
        if margin <= .5*box.diagonal + .10:
            blocked = _blocked_edge(obs.xyz[:, :2], origin[:2], grid)
            if blocked is not None and not _visible_beyond_grid(obs, frame, grid, blocked):
                keep = ~blocked if keep is None else keep & ~blocked
    # Re-evaluate the retained extent. A tail below the floor can make a
    # flat patch look tall enough to escape the level check before clipping.
    result = obs if keep is None else _refit(obs, keep, frame.raw_depth.shape)
    if (not build_floor_patterns and result is not None and origin[2] > floor + .45
            and abs(result.box.center[2] - floor) < .18 and result.box.size[2] <= .40
            and _floor_pattern(result, frame, floor)):
        return None
    return result
