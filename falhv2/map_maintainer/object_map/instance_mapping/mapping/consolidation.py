"""Consolidate persistent views of an instance using direct surface and image evidence."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .observed_geometry import matches_measured_patch
from .shape import panel_normal


@dataclass
class Consolidation:
    suppressed: set[int] = field(default_factory=set)
    merges: list[tuple] = field(default_factory=list)
    redirected: dict[int, object] = field(default_factory=dict)
    complementary: set[tuple[int, int]] = field(default_factory=set)
    identity_only: set[tuple[int, int]] = field(default_factory=set)
    hold_registration: set[int] = field(default_factory=set)
    stationary_reobservations: set[int] = field(default_factory=set)


@dataclass
class _Reference:
    surface: object
    box: object
    camera: np.ndarray
    pose: np.ndarray | None = None
    intrinsics: np.ndarray | None = None
    shape: tuple[int, int] | None = None
    mask: np.ndarray | None = None
    depth: np.ndarray | None = None
    motion_ns: int | None = None
    stamp_ns: int | None = None
    mask_bounds: tuple[int, int, int, int] | None = None


@dataclass
class _Vote:
    first: int
    last: int
    frames: int = 1
    kind: str = "surface"


@dataclass
class _IndependentViews:
    motion: tuple[int | None, int | None]
    last: int
    frames: int = 1


def _clip_gap(first, second):
    return np.maximum(first.lower - second.upper, second.lower - first.upper)


def _sample(xyz, limit=360):
    if len(xyz) <= limit:
        return xyz
    positions = np.arange(limit) * len(xyz) // limit
    return xyz[positions]


def _view_cells(view):
    mask = getattr(view.observation, "mask_cells", None)
    return view.cell_support if mask is None else mask


def _project_reference(surface, frame):
    """Project an immutable reference used to connect complementary views."""
    return _project_to_camera(_sample(surface.xyz), frame.T_map_camera, frame.K, frame.raw_depth.shape)


def _project_to_camera(points, pose, intrinsics, shape):
    xyz = (points - pose[:3, 3]) @ pose[:3, :3]
    z = xyz[:, 2]
    xyz = xyz[z > 0.08]
    z = xyz[:, 2]
    xy = np.rint(xyz @ intrinsics[:2].T / z[:, None]).astype(np.intp)
    h, w = shape
    u, v = xy.T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[inside], v[inside], z[inside]
    return v * w + u, v // 8 * ((w + 7) // 8) + u // 8, z


def _overlap(tree, xyz, radius):
    distance = tree.query(_sample(xyz), distance_upper_bound=radius)[0]
    return float(np.mean(np.isfinite(distance)))


def _mask_overlap(mask, cells):
    return float(np.mean(mask[cells])) if len(cells) else 0.0


def _contained_fraction(surface, child, margin):
    xyz = _sample(child.xyz)
    return float(np.mean(((xyz >= surface.lower - margin) & (xyz <= surface.upper + margin)).all(axis=1)))


def _mask_containment(parent_mask, child_mask):
    return np.count_nonzero(parent_mask & child_mask) / max(1, np.count_nonzero(child_mask))


def _same_pixel_footprint(reference, view, frame):
    if reference.mask_bounds is None:
        return False
    before = np.asarray(reference.mask_bounds).reshape(2, 2)
    after = np.asarray(view.observation.mask_bbox).reshape(2, 2)
    dims_a, dims_b = np.ptp(before, axis=0), np.ptp(after, axis=0)
    if max(dims_a.max(), dims_b.max()) > 48:
        return False
    pose_diff = frame.T_map_camera - reference.pose
    if np.linalg.norm(pose_diff[:3, 3]) > 0.018 or np.linalg.norm(pose_diff[:3, :3]) > 0.035:
        return False
    overlap = np.maximum(np.minimum(before[1], after[1]) - np.maximum(before[0], after[0]), 0).prod()
    return overlap >= 0.86 * (dims_a.prod() + dims_b.prod() - overlap)


def _surface_patch(parent, parent_box, child, child_box, mask_overlap):
    """A fragment must be both inside the silhouette and on the measured surface."""
    if (mask_overlap < 0.78 or child_box.diagonal > 0.42 * parent_box.diagonal
            or len(child.measured_xyz) < max(5, 0.5 * len(child.xyz)) or not len(parent.measured_xyz)):
        return False
    rows = _sample(np.flatnonzero(child.measured))
    points = child.xyz[rows]
    distances, neighbors = parent.measured_tree.query(points, distance_upper_bound=0.025)
    supported = np.isfinite(distances)
    if supported.mean() < 0.76:
        return False
    # The same physical patch has consistent range and local appearance.
    # A nearby object can lie parallel to a table, shelf, or wall.
    nearest = neighbors[supported]
    offsets = points[supported] - parent.measured_xyz[nearest]
    if np.linalg.norm(np.median(offsets, axis=0)) > 0.013:
        return False
    color = parent.colors[parent.measured][nearest].astype(np.int16)
    difference = np.max(np.abs(color - child.colors[rows[supported]]), axis=1)
    return np.median(difference) < 36


def _measured_strip(track, view, projected, frame):
    """A slit between occluders can expose a tall, thin slice of a known body.

    A long strip has a large diagonal despite covering very little area. Check
    it against the actual surface, not the enclosing box or label alone.
    """
    parent, child = track.surface, view.surface
    if (not track.labels.get(view.observation.label) or track.box.diagonal < 0.50
            or track.box.partial or track.box_review_reason or track.replacement is not None
            or child.measured_count < 20 or child.measured_fraction < 0.65
            or child.measured_count > 0.40 * parent.measured_count
            or view.observation.box.diagonal > track.box.diagonal
            or track.label != view.observation.label
            or _contained_fraction(parent, child, 0.045) < 0.90):
        return False
    if not matches_measured_patch(parent, child, radius=.045, min_overlap=.80):
        return False
    # Count distinct cells, not projected samples: the back and side of the
    # parent may project onto the same narrow strip behind the visible face.
    visible = projected.measured & view.cell_support[projected.cells]
    errors = frame.raw_depth.flat[projected.pixels[visible]] - projected.depth[visible]
    cells = projected.cells[visible][np.abs(errors) < 0.05]
    return len(np.unique(cells)) >= max(6, 0.40 * np.count_nonzero(view.cell_support))


def _plane_normal(box):
    return panel_normal(box, min_width=0.14, min_length=0.14,
                        max_thickness_fraction=0.45, max_thickness=0.125)


def _flat_duplicate(parent, parent_box, child, child_box, view, approximate):
    """Check coplanar overlap in the plane's own coordinates."""
    if approximate < 0.56:
        return False
    normal = _plane_normal(parent_box)
    if normal is None:
        return False
    for box in (child_box, view.observation.box):
        other = _plane_normal(box)
        if other is None or abs(normal @ other) < 0.96:
            return False
    # Surface point counts concentrate near the sensor. A smaller flat object
    # can explain many of its support's points while covering little of its area.
    area = np.prod(np.sort(parent_box.size)[1:])
    other_area = np.prod(np.sort(child_box.size)[1:])
    if min(area, other_area) < 0.50 * max(area, other_area):
        return False
    if abs(np.median(parent.xyz @ normal) - np.median(child.xyz @ normal)) > 0.024:
        return False
    if np.max(np.abs(parent.median_color - child.median_color)) > 32:
        return False
    tight = _overlap(parent.tree, child.xyz, 0.042)
    reciprocal = _overlap(child.tree, parent.xyz, 0.042)
    return min(tight, reciprocal) >= 0.46 and max(tight, reciprocal) >= 0.64


class Consolidator:
    """Find repeated whole-object evidence without blending old partial geometry."""

    def __init__(self, voxel_m=0.025, verify_patches=False):
        self.verify_patches = verify_patches
        self.voxel_m = voxel_m
        self._votes: dict[tuple[int, int], _Vote] = {}
        self._separate: dict[tuple[int, int], int] = {}
        self._independent: dict[tuple[int, int], _IndependentViews] = {}
        self._origins: dict[int, _Reference] = {}
        self._aliases: dict[int, list[_Reference]] = {}
        self._recent: dict[int, _Reference] = {}
        self._body_votes: dict[tuple[int, int], int] = {}

    @staticmethod
    def _pair_key(first, second):
        return tuple(sorted((first.local_track_id, second.local_track_id)))

    def _remember_origins(self, frame, tracks, views, track_rows):
        new = []
        for track in tracks:
            key = track.local_track_id
            reference = self._origins.get(key)
            if reference is not None and reference.motion_ns != track.last_motion_ns:
                self._aliases.pop(key, None)
                self._origins.pop(key)
                self._recent.pop(key, None)
                reference = None
            if reference is None and key in track_rows:
                new.append((track, views[track_rows[key]]))
        if not new:
            return
        # Instances first seen together have the same viewpoint and sensor
        # depth. Keep one independent snapshot of that frame for all of them.
        shape = frame.raw_depth.shape
        h, w = shape
        ys = np.minimum(np.arange((h + 7) // 8) * 8 + 4, h - 1)
        xs = np.minimum(np.arange((w + 7) // 8) * 8 + 4, w - 1)
        depth = frame.raw_depth[np.ix_(ys, xs)].ravel()
        pose, intrinsics = frame.T_map_camera.copy(), frame.K.copy()
        for track, view in new:
            self._origins[track.local_track_id] = _Reference(
                view.surface, view.observation.box, pose[:3, 3], pose, intrinsics,
                shape, _view_cells(view).copy(), depth, track.last_motion_ns,
            )

    @staticmethod
    def _recently_relocated(track, stamp):
        return track.last_motion_ns is not None and stamp - track.last_motion_ns < 1_200_000_000

    def _register_separate(self, key, stamp):
        self._separate[key] = stamp
        self._votes.pop(key, None)

    def _remember_independent_views(self, first, second, view, child, mask_overlap, stamp):
        if first.global_id is None or second.global_id is None or mask_overlap > 0.55:
            return
        a, b = view.surface, child.surface
        if min(len(a.measured_xyz), len(b.measured_xyz)) < 12 or min(a.measured_fraction, b.measured_fraction) < 0.55:
            return
        if max(_overlap(a.measured_tree, b.measured_xyz, 0.022),
               _overlap(b.measured_tree, a.measured_xyz, 0.022)) > 0.64:
            return

        ordered = sorted((first, second), key=lambda track: track.local_track_id)
        key = self._pair_key(first, second)
        motion = tuple(track.last_motion_ns for track in ordered)
        record = self._independent.get(key)
        if record is None or record.motion != motion or (record.frames < 3 and stamp - record.last > 4_000_000_000):
            self._independent[key] = _IndependentViews(motion, stamp)
        elif stamp - record.last >= 120_000_000:
            record.frames += 1
            record.last = stamp

    def _vote(self, first, second, kind, stamp):
        key = self._pair_key(first, second)
        if stamp - self._separate.get(key, -10**18) < 4_000_000_000:
            return False
        if kind in ("surface", "opposite", "measured_handoff") and (record := self._independent.get(key)) is not None:
            ordered = sorted((first, second), key=lambda track: track.local_track_id)
            if record.frames >= 3 and record.motion == tuple(track.last_motion_ns for track in ordered):
                return False
        vote = self._votes.get(key)
        gap = 5_000_000_000 if kind in ("reobservation", "measured_handoff") else 2_000_000_000
        if vote is None or vote.kind != kind or stamp - vote.last > gap:
            self._votes[key] = _Vote(stamp, stamp, kind=kind)
            return False
        if stamp - vote.last >= 100_000_000:
            vote.frames += 1
            vote.last = stamp
        return vote.frames >= 3 and stamp - vote.first >= 240_000_000

    def _retire(self, keeper, retired, camera, *, remember_faces=True):
        key, old = keeper.local_track_id, retired.local_track_id
        old_aliases = self._aliases.pop(old, [])
        if remember_faces:
            aliases = self._aliases.setdefault(key, [])
            # Keep the retired face as proof for a later opposite view. It is
            # association evidence only, never appended to the displayed cloud.
            new_evidence = [*old_aliases[-2:], _Reference(keeper.surface, keeper.box, camera.copy()),
                            _Reference(retired.surface, retired.box, camera.copy())]
            for reference in new_evidence:
                if len(reference.surface.xyz) >= 28 and all(
                    _overlap(reference.surface.tree, saved.surface.xyz, 0.041) < 0.78 for saved in aliases
                ):
                    aliases.append(reference)
            del aliases[:-4]
        self._votes.pop(self._pair_key(keeper, retired), None)
        self._origins.pop(old, None)
        self._recent.pop(old, None)
        self._independent = {pair: evidence for pair, evidence in self._independent.items() if old not in pair}

    @staticmethod
    def _stationary_body(track):
        motion = track.articulation
        return (track.state not in ("moving", "absent") and track.semantic_feature is not None
                and not track.box.partial and track.pending_move is None and track.motion_step is None
                and track.last_motion_ns is None and track.replacement is None and not track.negative_hits
                and track.support is None and not track.settling_geometry and not track.box_review_reason
                and not (motion and (motion.verified or motion.side or motion.angle or motion.pending is not None))
                and track.surface.measured_count >= 7 and track.surface.measured_fraction >= .65)

    def independent_views(self, first, second):
        """True for separately measured masks, not a one-way containment vote."""
        return self._pair_key(first, second) in self._independent

    def distinct_views(self, first, second):
        key = self._pair_key(first, second)
        return key in self._independent or key in self._separate

    def _body_match(self, old, current, projection, frame):
        """Two independently tracked whole objects must explain the same measured skin."""
        if (old.last_seen_ns >= current.first_seen_ns or old.hits < 2
                or old.semantic_feature.shape != current.semantic_feature.shape):
            return False
        if self.distinct_views(old, current):
            return False
        similarity = float(old.semantic_feature @ current.semantic_feature)
        same = old.label == current.label
        if similarity < (.91 if same else .97):
            return False
        a, b = old.box, current.box
        view = current.last_view
        if (view.observation.box.partial or view.surface.measured_fraction < .65
                or not len(projection.rows)):
            return False
        # Independent scene registration can anchor small objects with too
        # few distinct voxels for the usual full-size test. Require stronger
        # appearance and tight coverage, never fit a shift to the object.
        aligned = (getattr(frame, "context_transform", None) is not None
                   and max(a.diagonal, b.diagonal) < .45 and similarity >= .94)
        count = min(old.surface.measured_count, current.surface.measured_count, view.surface.measured_count)
        tiny = count < 20
        if tiny and not (aligned and count >= 7 and same and similarity >= .96):
            return False
        scale = min(a.diagonal, b.diagonal)
        limit = min(.22, .24 * scale + .012)
        if aligned:
            limit = min(.035 if tiny else .085, .32 * scale + .012)
        if np.linalg.norm(a.center - b.center) > limit:
            return False
        da, db = np.sort(a.size), np.sort(b.size)
        ratio = (np.minimum(da, db) + .02) / (np.maximum(da, db) + .02)
        if np.any(ratio < ((.45, .55, .65) if aligned else (.50, .70, .75))):
            return False
        # Raw range and the actual detection mask must both corroborate the
        # dormant surface. Repaired depths and people cannot cast a vote.
        visible = projection.measured & _view_cells(view)[projection.cells]
        if tiny:
            # A whole small item can fit in a single 8-pixel mask cell.
            # Verify its actual pixels, not just the enclosing coarse cell.
            visible &= np.isin(projection.pixels, view.observation.pixels)
        if frame.person_mask is not None:
            visible &= ~frame.person_mask.flat[projection.pixels].astype(bool)
        residual = frame.raw_depth.flat[projection.pixels[visible]] - projection.depth[visible]
        required = (max(6, .65 * len(visible), .35 * old.surface.measured_count)
                    if tiny else max(12, .42 * old.surface.measured_count))
        if np.count_nonzero(np.abs(residual) < (.04 if tiny else .065)) < required:
            return False
        radius = .05 if aligned else min(.055, max(.03, .10 * scale))
        # Bidirectional coverage excludes a top, strip or handle on a larger body.
        # The median offset rejects parallel copies at distinct depths.
        scores = []
        for source, target in ((old.surface, current.surface), (current.surface, old.surface)):
            rows = _sample(np.flatnonzero(source.measured), 192)
            xyz = source.xyz[rows]
            distance, nearest = target.measured_tree.query(xyz, distance_upper_bound=radius)
            close = np.isfinite(distance)
            if close.mean() < .53 or (aligned and np.mean(distance < .03) < (.80 if tiny else .45)):
                return False
            indices = nearest[close]
            delta = target.measured_xyz[indices] - xyz[close]
            if np.linalg.norm(np.median(delta, axis=0)) > (.012 if tiny else .016):
                return False
            colors = target.colors[target.measured][indices].astype(np.int16)
            if np.median(np.max(np.abs(colors - source.colors[rows[close]]), axis=1)) > 36:
                return False
            scores.append(close.mean())
        return max(scores) >= .78

    def revisited_bodies(self, tracks, projections, frame, assignments, horizon_s):
        """Find unique disjoint track histories, including sparse two-frame confirmations."""
        stamp = frame.stamp_ns
        self._body_votes = {k: t for k, t in self._body_votes.items() if stamp - t <= horizon_s * 1e9}
        assigned = set(assignments.values())
        fresh, dormant = [], []
        for track in tracks:
            if track.last_seen_ns == stamp:
                if track.key in assigned and self._stationary_body(track):
                    fresh.append(track)
            elif (track.global_id is not None and track.state != "present"
                  and track.local_track_id in projections and len(projections[track.local_track_id].rows)
                  and self._stationary_body(track)):
                dormant.append(track)
        if not fresh or not dormant:
            return []
        centers = np.stack([t.box.center for t in dormant])
        pairs = []
        for current in fresh:
            near = np.flatnonzero(np.linalg.norm(centers - current.box.center, axis=1) <= .22)
            for i in near:
                old = dormant[i]
                if self._body_match(old, current, projections[old.local_track_id], frame):
                    pairs.append((old, current))
        result = []
        for old, current in pairs:
            key = self._pair_key(old, current)
            if any((a is old) != (b is current) for a, b in pairs):
                self._body_votes.pop(key, None)
                continue
            previous = self._body_votes.setdefault(key, stamp)
            # A parallel association can hold a candidate below publication.
            # Do not mint a second ID just to retire it on the same capture.
            if current.hits >= 2 and stamp - previous >= 150_000_000:
                self._body_votes.pop(key)
                result.append((old, current))
        return result

    def _same_compact_observation(self, view, other, frame):
        """Verify an alternative identity using both cameras and measured surfaces.

        The reference is a complete observation, so it can identify a track
        even when the track's fused box has grown or shrunk. Require independent
        evidence at the original and current viewpoints before retiring a copy.
        """
        ref = self._recent.get(other.local_track_id)
        if (ref is None or ref.motion_ns != other.last_motion_ns or ref.box.partial
                or view.observation.box.partial or frame.stamp_ns - ref.stamp_ns > 90_000_000_000):
            return False
        a, b = ref.surface, view.surface
        if min(len(a.measured_xyz), len(b.measured_xyz)) < 8:
            return False
        extent = min(ref.box.diagonal, view.observation.box.diagonal)
        # Independent samples of a plane can be a diagonal voxel apart
        # even with perfect pose. Below that scale coverage is sampling noise.
        radius = min(0.048, max(np.sqrt(2.) * self.voxel_m, 0.12 * extent))
        delta = view.observation.box.center - ref.box.center
        if np.linalg.norm(delta) > 1.8 * radius:
            return False

        feature = other.last_view.feature
        similarity = None
        if feature is not None and view.feature is not None:
            if feature.shape != view.feature.shape:
                return False
            similarity = float(feature @ view.feature)
            if similarity < 0.75:
                return False
        if (similarity is None or similarity < 0.85) and np.max(np.abs(a.measured_chroma - b.measured_chroma)) > 0.060:
            return False

        # Both models must explain most of the other's raw points. Asymmetric
        # coverage allows a fused copy with spuriously extended edges.
        forward = _overlap(a.measured_tree, b.measured_xyz, radius)
        if forward < 0.50:
            return False
        backward = _overlap(b.measured_tree, a.measured_xyz, radius)
        if 2 * forward * backward < 0.76 * (forward + backward):
            return False
        _, back, _ = _project_to_camera(b.measured_xyz, ref.pose, ref.intrinsics, ref.shape)
        pixels, cells, depth = _project_to_camera(a.measured_xyz, frame.T_map_camera, frame.K, frame.raw_depth.shape)
        if len(back) < 0.8 * len(b.measured_xyz) or len(cells) < 0.8 * len(a.measured_xyz):
            return False
        inside = _view_cells(view)[cells]
        supported = inside & (np.abs(frame.raw_depth.flat[pixels] - depth) <= radius + 0.015)
        before, now = _mask_overlap(ref.mask, back), inside.mean()
        # A few occupied mask cells may shift by a whole cell between
        # observations. Independent appearance permits partial silhouette overlap.
        min_cover = 0.40 if similarity is not None else 0.70
        return (min(before, now) >= min_cover and max(before, now) >= 0.55
                and len(np.unique(pixels[supported])) >= max(4, 0.35 * len(cells)))

    def _reconcile_measured_copies(self, frame, views, static, matches, track_rows, output):
        stale = [track for track in static if track.global_id is not None
                 and track.local_track_id not in track_rows and track.local_track_id in self._recent]
        if not stale:
            return set(), set()
        centers = np.stack([self._recent[track.local_track_id].box.center for track in stale])
        pairs, retired_ids = set(), set()
        stamp = frame.stamp_ns
        static_ids = {track.local_track_id for track in static}
        for row, keeper in matches.items():
            view = views[row]
            if keeper.global_id is None or keeper.local_track_id not in static_ids or view.observation.box.partial:
                continue
            # Upper bound on the center tolerance from the surface comparison.
            close = np.flatnonzero(np.linalg.norm(centers - view.observation.box.center, axis=1) <= 1.8 * 0.048)
            evidence = [stale[i] for i in close if stale[i].local_track_id not in retired_ids
                        and self._same_compact_observation(view, stale[i], frame)]
            if len(evidence) != 1:
                continue
            retired = evidence[0]
            pairs.add(self._pair_key(keeper, retired))
            if self._vote(keeper, retired, "measured_handoff", stamp):
                output.merges.append((keeper, retired))
                retired_ids.add(retired.local_track_id)
                self._retire(keeper, retired, frame.T_map_camera[:3, 3], remember_faces=False)
        return pairs, retired_ids

    @staticmethod
    def _reobservation_score(reference, view, frame, *, require_tight_alignment=False):
        """Compare reliable detections across their original camera views."""
        a, b = reference.surface, view.surface
        box = view.observation.box
        if box.partial or b.measured_fraction < 0.48 or min(len(a.measured_xyz), len(b.measured_xyz)) < 6:
            return None
        scale = min(reference.box.diagonal, box.diagonal)
        lengths = np.sort(reference.box.size), np.sort(box.size)
        ratios = (np.minimum(*lengths) + 0.020) / (np.maximum(*lengths) + 0.020)
        if ratios[1] < 0.65 or ratios[2] < 0.67:
            return None
        offset = box.center - reference.box.center
        distance = np.linalg.norm(offset)
        same_pixels = _same_pixel_footprint(reference, view, frame)
        normal_limit = 0.08 + 0.10 * min(scale, 0.70)
        if distance > normal_limit and not (same_pixels and distance <= 0.115):
            return None
        _, cells_a, _ = _project_to_camera(_sample(a.measured_xyz), frame.T_map_camera, frame.K,
                                            frame.raw_depth.shape)
        _, cells_b, _ = _project_to_camera(_sample(b.measured_xyz), reference.pose,
                                            reference.intrinsics, reference.shape)
        silhouette = min(_mask_overlap(_view_cells(view), cells_a), _mask_overlap(reference.mask, cells_b))
        if min(len(cells_a), len(cells_b)) < 6 or silhouette < 0.57:
            return None
        ca = a.measured_color
        cb = b.measured_color
        color_gap = np.max(np.abs(ca - cb))
        color_match = np.max(np.abs(ca / max(60, ca.sum()) - cb / max(60, cb.sum()))) <= 0.046
        same_pixels = same_pixels and silhouette >= 0.90 and color_match and color_gap < 60
        if not same_pixels and (color_gap > 32 or distance > normal_limit):
            return None
        # A camera change can accompany a tentative motion estimate. Two
        # measured surfaces in the same world position can still verify an ID.
        if require_tight_alignment and (distance > 0.020 or silhouette < 0.78 or not color_match
                                        or min(len(a.measured_xyz), len(b.measured_xyz)) < 10):
            return None
        radius = 0.022 if require_tight_alignment else 0.028 + 0.026 * min(scale, 0.72)
        aligned = min(_overlap(a.measured_tree, b.measured_xyz, radius),
                      _overlap(b.measured_tree, a.measured_xyz, radius))
        if require_tight_alignment:
            return 0.75 * aligned + 0.25 * silhouette if aligned >= 0.86 else None
        if aligned >= 0.76 and distance <= 0.035 + 0.066 * scale:
            return 0.75 * aligned + 0.25 * silhouette

        # A shift in range can create a second model of the same silhouette.
        # Require a near-identical vista and tightly matching translated surfaces.
        camera = frame.T_map_camera[:3, 3]
        ray = box.center - camera
        ray /= max(np.linalg.norm(ray), 1e-6)
        radial = float(offset @ ray)
        if (silhouette < 0.80 or (color_gap > 26 and not same_pixels) or distance < 0.024
                or np.linalg.norm(camera - reference.camera) > 0.095
                or np.linalg.norm(offset - radial * ray) > 0.017 + 0.038 * scale):
            return None
        shifted = min(_overlap(a.measured_tree, b.measured_xyz - offset, radius),
                      _overlap(b.measured_tree, a.measured_xyz + offset, radius))
        if shifted < max(0.64 if same_pixels else 0.79, aligned + 0.13):
            return None
        if same_pixels:
            return 0.65 * shifted + 0.35 * silhouette
        return 0.72 * shifted + 0.24 * silhouette

    def _reconcile_reobservations(self, frame, views, stationary, tentative, matches, track_rows,
                                  output, retired_ids, move_score):
        """Keep an older ID when several detections explain its measured surface."""
        stamp = frame.stamp_ns
        camera = frame.T_map_camera[:3, 3]
        recent = [(track, self._recent.get(track.local_track_id)) for track in stationary
                  if track.global_id is not None and track.local_track_id not in track_rows]
        recent = [(track, ref) for track, ref in recent if ref is not None
                  and ref.motion_ns == track.last_motion_ns and stamp - ref.stamp_ns <= 8_000_000_000]
        if not recent:
            return set()
        centers = np.stack([ref.box.center for _, ref in recent])
        stationary_ids = {track.local_track_id for track in stationary}
        reassigned = set()
        pairs = set()
        for row, view in enumerate(views):
            if row in output.suppressed or row in output.redirected:
                continue
            owner = matches.get(row)
            if owner is not None and (owner.local_track_id not in stationary_ids or owner.local_track_id in retired_ids):
                continue
            if view.observation.box.partial or len(view.surface.xyz) < 8:
                continue
            nearby = np.linalg.norm(centers - view.observation.box.center, axis=1) <= 0.15
            proofs = []
            width = np.sort(view.observation.box.size)[1]
            for index in np.flatnonzero(nearby):
                keeper, ref = recent[index]
                if keeper.local_track_id in reassigned or keeper.local_track_id in retired_ids:
                    continue
                keeper_in_motion = keeper.local_track_id in tentative
                # An unassigned observation can still confirm the movement
                # in the tracker's motion pass. Only revisit a competing ID here.
                if keeper_in_motion and owner is None and move_score(keeper, view, stamp) is not None:
                    continue
                motion_unconfirmed = keeper_in_motion or (owner is not None and owner.local_track_id in tentative)
                # A fragment recently seen on a wide support does not prove
                # that a small detection at that position is the support itself.
                if width + 0.016 < 0.55 * np.sort(keeper.box.size)[1]:
                    continue
                if owner is not None:
                    key = self._pair_key(keeper, owner)
                    if (keeper.first_seen_ns >= owner.first_seen_ns
                            or stamp - self._separate.get(key, -10**18) < 4_000_000_000
                            or width + 0.016 < 0.55 * np.sort(owner.box.size)[1]):
                        continue
                tight = motion_unconfirmed and not _same_pixel_footprint(ref, view, frame)
                score = self._reobservation_score(
                    ref, view, frame, require_tight_alignment=tight,
                )
                if score is not None:
                    proofs.append((score, keeper, tight and keeper_in_motion))
            proofs.sort(key=lambda proof: proof[0], reverse=True)
            if not proofs or len(proofs) > 1 and proofs[0][0] - proofs[1][0] < 0.12:
                continue
            score, keeper, confirmed_stationary = proofs[0]
            if owner is None:
                if score >= 0.87:
                    output.redirected[row] = keeper
                    if confirmed_stationary:
                        output.stationary_reobservations.add(row)
                    reassigned.add(keeper.local_track_id)
                continue
            pairs.add(self._pair_key(keeper, owner))
            if not self._vote(keeper, owner, "reobservation", stamp):
                if owner.global_id is None:
                    output.hold_registration.add(owner.local_track_id)
                continue
            output.merges.append((keeper, owner))
            output.identity_only.add((keeper.local_track_id, owner.local_track_id))
            output.redirected[row] = keeper
            if confirmed_stationary:
                output.stationary_reobservations.add(row)
            reassigned.add(keeper.local_track_id)
            retired_ids.add(owner.local_track_id)
            self._retire(keeper, owner, camera)
        return pairs

    @staticmethod
    def _redirect_fragments(frame, views, static, projections, matches, output, retired_ids, credited):
        """Reuse a stable instance without replacing its geometry with a fragment."""
        stable = [track for track in static if track.global_id is not None
                  and track.local_track_id not in retired_ids and track.hits >= 6
                  and track.support is None and track.box.size[2] >= 0.065]
        compact = [track for track in stable if track.box.diagonal <= 0.32]
        by_track = {}
        for row, view in enumerate(views):
            owner = matches.get(row)
            if row in output.suppressed or row in output.redirected or (owner is not None and owner.global_id is not None):
                continue
            surface = view.surface
            scale = view.observation.box.diagonal
            if scale > 0.20:
                nearby = [track for track in stable if track.local_track_id not in credited
                          and _measured_strip(track, view, projections[track.local_track_id], frame)]
                if len(nearby) == 1:
                    keeper = nearby[0]
                    by_track.setdefault(keeper.local_track_id, (keeper, []))[1].append(row)
                continue
            if len(surface.measured_xyz) < max(5, 0.55 * len(surface.xyz)):
                continue
            nearby = []
            for track in compact:
                if scale > 0.66 * track.box.diagonal or _contained_fraction(track.surface, surface, 0.022) < 0.88:
                    continue
                if _overlap(track.surface.measured_tree, surface.measured_xyz, 0.022) < 0.86:
                    continue
                p = projections[track.local_track_id]
                rows = p.measured & _view_cells(view)[p.cells]
                depth_error = frame.raw_depth.flat[p.pixels[rows]] - p.depth[rows]
                if np.count_nonzero(np.abs(depth_error) <= 0.035) >= max(5, 0.38 * len(depth_error)):
                    nearby.append(track)
            if len(nearby) == 1:
                keeper = nearby[0]
                by_track.setdefault(keeper.local_track_id, (keeper, []))[1].append(row)

        for track_id, (keeper, rows) in by_track.items():
            if track_id not in credited:
                row = max(rows, key=lambda index: len(views[index].surface.measured_xyz))
                output.redirected[row] = keeper
                rows.remove(row)
            output.suppressed.update(rows)

    def _contained_truncation(self, view, owner, child, projected, near, exact):
        """Confirm that a previously clipped 3-D fragment belongs to a fuller body."""
        origin = self._origins.get(child.local_track_id)
        box = view.observation.box
        if (owner.global_id is None or child.global_id is None or box.partial or box.size[2] < 0.38
                or child.box.size[2] < 0.19 or child.box.diagonal > 0.75 * box.diagonal
                or origin is None or not origin.box.partial or exact < 0.55
                or len(projected.cells) < 35 or _contained_fraction(view.surface, child.surface, 0.042) < 0.84):
            return False
        # A slice of a sofa or chair along the camera boundary may never see
        # the entire structure. Compare the visible silhouette in that vista.
        _, cells, _ = _project_to_camera(
            _sample(view.surface.xyz), origin.pose, origin.intrinsics, origin.shape
        )
        if near >= 0.70 and exact >= 0.65 and len(cells) >= 18 and _mask_overlap(origin.mask, cells) >= 0.55:
            return True
        # At an image edge only one side of the original part may be
        # visible. Check the full object's measured points in that original
        # camera against the recorded depth as well as the original mask.
        a, b = origin.surface, view.surface
        if (not child.box.partial or min(len(a.measured_xyz), len(b.measured_xyz)) < 40
                or _overlap(b.measured_tree, a.measured_xyz, 0.055) < 0.50):
            return False
        _, cells, depths = _project_to_camera(b.measured_xyz, origin.pose, origin.intrinsics, origin.shape)
        if not 18 <= len(cells) <= 0.25 * len(b.measured_xyz) or _mask_overlap(origin.mask, cells) < 0.70:
            return False
        verified = origin.mask[cells] & (np.abs(origin.depth[cells] - depths) < 0.06)
        return verified.mean() >= 0.50 and len(np.unique(cells[verified])) >= 10

    def _secondary_projection(self, aliases, view, frame, mask):
        best = (0.0, 0.0)
        for reference in aliases:
            if np.any(_clip_gap(reference.surface, view.surface) > 0.080):
                continue
            _, cells, _ = _project_reference(reference.surface, frame)
            inside = _mask_overlap(mask, cells)
            if inside < 0.47:
                continue
            near = _overlap(view.surface.tree, reference.surface.xyz, 0.050)
            if near * inside > best[0] * best[1]:
                best = (near, inside)
        return best

    def _opposite_faces(self, first, other, view, projected, mask, frame):
        # A close face-to-face envelope is only useful when each copy was seen
        # from a different side and the earlier face projects behind the newer
        # one, within its observed silhouette.
        if other.global_id is None or first.global_id is None and first.hits < 2 or view.observation.box.partial:
            return False
        old = self._origins.get(other.local_track_id)
        if old is None or old.box.partial or old.mask is None or len(projected.pixels) < 20:
            return False
        a, b = other.surface, view.surface
        axis = int(np.argmax(np.abs(other.box.center - view.observation.box.center)))
        if axis == 2:
            return False
        side = abs(float(other.box.center[axis] - view.observation.box.center[axis]))
        if not 0.11 <= side <= 0.34 or np.any(_clip_gap(a, b) > 0.052):
            return False
        shared = np.minimum(a.upper, b.upper) - np.maximum(a.lower, b.lower)
        extent = np.maximum(np.minimum(a.upper - a.lower, b.upper - b.lower), 0.025)
        shared_axes = [direction for direction in range(3) if direction != axis]
        if min((shared / extent)[shared_axes]) < 0.78:
            return False
        sa, sb = np.sort(other.box.size), np.sort(view.observation.box.size)
        shape_ratio = np.minimum(sa, sb) / np.maximum(np.maximum(sa, sb), 0.03)
        if shape_ratio[-1] < 0.73 or shape_ratio[-2] < 0.65 or shape_ratio[0] < 0.48:
            return False
        # A uniform appearance alone is insufficient, but disagreement helps
        # separate a wooden item leaning against a painted metal face.
        color_a = a.median_color
        color_b = b.median_color
        if np.max(np.abs(color_a - color_b)) > 33:
            return False
        old_view = old.camera - old.box.center
        new_view = frame.T_map_camera[:3, 3] - view.observation.box.center
        old_length, new_length = np.linalg.norm(old_view), np.linalg.norm(new_view)
        side_dot = float(old_view @ new_view) / max(1e-6, old_length * new_length)
        if (side_dot > -0.36 or abs(old_view[axis]) < 0.58 * old_length
                or abs(new_view[axis]) < 0.58 * new_length
                or old_view[axis] * new_view[axis] >= 0):
            return False
        inside = mask[projected.cells]
        depths = frame.raw_depth.flat[projected.pixels]
        depth_diff = depths - projected.depth
        valid = depths > 0.10
        visible_behind = inside & valid & (depth_diff < 0.065)
        farther = inside & valid & (depth_diff > 0.095)
        if float(np.mean(inside)) < 0.48 or np.mean(visible_behind) < 0.42 or np.mean(farther) > 0.12:
            return False
        _, old_cells, new_depth = _project_to_camera(_sample(b.xyz), old.pose, old.intrinsics, old.shape)
        if len(old_cells) < 20:
            return False
        previous_depth = old.depth[old_cells]
        old_inside = old.mask[old_cells]
        same_object_depth = ((previous_depth > 0.10) & (previous_depth - new_depth < 0.070)
                             & (previous_depth - new_depth > -0.40))
        return np.mean(old_inside) >= 0.32 and np.mean(old_inside & same_object_depth) >= 0.26

    def review(self, frame, views, tracks, projections, matches, move_score):
        output = Consolidation()
        if not views or not tracks:
            return output
        stamp = frame.stamp_ns
        stationary = [track for track in tracks if track.state != "absent" and not self._recently_relocated(track, stamp)]
        tentative = {track.local_track_id for track in stationary
                     if track.pending_move is not None or track.motion_step is not None}
        static = [track for track in stationary if track.local_track_id not in tentative]
        track_rows = {track.local_track_id: row for row, track in matches.items()}
        if not static:
            self._reconcile_reobservations(frame, views, stationary, tentative, matches,
                                           track_rows, output, set(), move_score)
            return output
        static_ids = {track.local_track_id for track in static}
        camera = frame.T_map_camera[:3, 3]
        self._remember_origins(frame, static, views, track_rows)
        if len(self._origins) > len(tracks) + 16:
            live_ids = {track.local_track_id for track in tracks}
            self._origins = {key: value for key, value in self._origins.items() if key in live_ids}
            self._aliases = {key: value for key, value in self._aliases.items() if key in live_ids}
            self._recent = {key: value for key, value in self._recent.items() if key in live_ids}
        if len(self._votes) > len(tracks) * 3:
            self._votes = {key: value for key, value in self._votes.items()
                           if stamp - value.last < (5_000_000_000 if value.kind in ("reobservation", "measured_handoff") else 3_000_000_000)}
            self._separate = {key: value for key, value in self._separate.items() if stamp - value < 4_000_000_000}

        h, w = frame.raw_depth.shape
        mask_shape = ((h + 7) // 8, (w + 7) // 8)
        masks = [_view_cells(view) for view in views]
        whole_masks = [cv2.dilate(mask.reshape(mask_shape).astype(np.uint8), None).ravel().view(bool)
                       for mask in masks]
        lower = np.stack([track.surface.lower for track in static])
        upper = np.stack([track.surface.upper for track in static])
        ids = np.array([track.local_track_id for track in static])
        size = np.array([track.box.diagonal for track in static])
        matched_wholes = [(row, track) for row, track in matches.items()
                          if track.local_track_id in static_ids]
        # When a broad planar observation is deferred as a suspected mask
        # joining several items, let the actual shared plane decide whether
        # both models represent a single previously segmented surface.
        flat_tracks = [track for track in static if track.global_id is not None and _plane_normal(track.box) is not None]
        for row, view in enumerate(views):
            if row in matches or _plane_normal(view.observation.box) is None:
                continue
            mask = whole_masks[row]
            support = []
            for track in flat_tracks:
                if np.any(_clip_gap(track.surface, view.surface) > 0.050):
                    continue
                p = projections[track.local_track_id]
                inside = _mask_overlap(mask, p.cells)
                if len(p.cells) < 20 or inside < 0.48:
                    continue
                if min(_overlap(view.surface.tree, track.xyz, 0.046),
                       _overlap(track.surface.tree, view.surface.xyz, 0.046)) >= 0.38:
                    support.append((track, inside))
            if len(support) == 2:
                (a, _), (b, weight) = support
                if _flat_duplicate(a.surface, a.box, b.surface, b.box, view, weight):
                    matched_wholes.append((row, a))
        handoff_pairs, retired_ids = self._reconcile_measured_copies(
            frame, views, static, matches, track_rows, output,
        )
        handoff_pairs.update(self._reconcile_reobservations(frame, views, stationary, tentative, matches,
                                                            track_rows, output, retired_ids, move_score))

        for row, owner in matched_wholes:
            if owner.local_track_id in retired_ids:
                continue
            view, mask = views[row], whole_masks[row]
            if len(view.surface.xyz) < 28:
                continue
            view_size = view.observation.box.diagonal
            if view_size < 0.11:
                continue
            gap = np.maximum(view.surface.lower[None] - upper, lower - view.surface.upper[None])
            neighborhood = (gap <= 0.15).all(axis=1) & (ids != owner.local_track_id)
            # The last vista from an absorbed fragment may be visible when
            # the main track has no valid projection from this camera.
            for i, candidate in enumerate(static):
                if self._aliases.get(candidate.local_track_id) and candidate is not owner:
                    neighborhood[i] = True

            for i in np.flatnonzero(neighborhood):
                other = static[i]
                other_id = other.local_track_id
                if other_id in retired_ids or owner.global_id is None and other.global_id is None:
                    continue
                if self._pair_key(owner, other) in handoff_pairs:
                    continue
                other_row = track_rows.get(other_id)
                child = views[other_row] if other_row is not None else None
                exact_containment = _mask_containment(masks[row], masks[other_row]) if child is not None else 0.0
                current_flush = (child is not None and owner.global_id is not None
                                 and not view.observation.box.partial
                                 and _surface_patch(view.surface, view.observation.box, child.surface,
                                                    child.observation.box, exact_containment))
                p = projections[other_id]
                approx = _mask_overlap(mask, p.cells)
                near = 0.0
                if approx >= 0.47 and not np.any(gap[i] > 0.085):
                    near = _overlap(view.surface.tree, other.surface.xyz, 0.045)
                alias_near, alias_overlap = self._secondary_projection(self._aliases.get(other_id, ()), view, frame, mask)
                if alias_near * alias_overlap > near * approx:
                    near, approx = alias_near, alias_overlap
                flat = _flat_duplicate(owner.surface, owner.box, other.surface, other.box, view, approx)
                contained_truncation = (other_row is None and self._contained_truncation(
                    view, owner, other, p, near, _mask_overlap(masks[row], p.cells),
                ))
                replace_fragment = False
                if (near < 0.50 or approx < 0.55) and not (flat or current_flush or contained_truncation):
                    if self._opposite_faces(owner, other, view, p, mask, frame):
                        kind = "opposite"
                    else:
                        continue
                else:
                    kind = "surface"

                if kind == "opposite" and other_row is not None:
                    continue
                if kind == "surface":
                    owner_ref = owner.surface
                    exact_overlap = (exact_containment if child is not None
                                     else _mask_overlap(masks[row], p.cells))
                    flush = current_flush or _surface_patch(owner_ref, owner.box, other.surface, other.box, exact_overlap)
                    if self.verify_patches and flush and not current_flush:
                        # Require the current view to explain a subpart before discarding its own track.
                        flush = _surface_patch(view.surface, view.observation.box, other.surface, other.box, exact_overlap)
                    same_scale = min(size[i], view_size) >= 0.53 * max(size[i], view_size)
                    # Truly separate full detections veto the part relation,
                    # even if they overlap after projection is expanded.
                    if child is not None and not flush and not flat:
                        exact_between = _mask_containment(masks[other_row], masks[row])
                        # A tiny view of a known whole must not veto repeated
                        # evidence that its persistent body and a later broad
                        # observation explain the same large surface.
                        replace_fragment = (near >= 0.79 and size[i] >= 0.66 * view_size and exact_overlap >= 0.76
                                            and child.observation.box.diagonal <= 0.45 * size[i]
                                            and _overlap(view.surface.tree, child.surface.xyz, 0.036) >= 0.72)
                        if min(exact_overlap, exact_between) < 0.73 and not replace_fragment:
                            self._register_separate(self._pair_key(owner, other), stamp)
                            self._remember_independent_views(owner, other, view, child,
                                                             max(exact_overlap, exact_between), stamp)
                            continue
                    if not flush:
                        primary_reverse = _overlap(other.surface.tree, view.surface.xyz, 0.048)
                        narrow = min(owner.box.size[2], other.box.size[2]) < 0.11
                        reciprocal = (same_scale and near >= (0.74 if narrow else 0.61)
                                      and primary_reverse >= (0.72 if narrow else 0.45))
                        partial_bridge = (other.box.partial and near >= 0.79 and approx >= 0.77
                                          and primary_reverse >= 0.19 and view_size >= 0.85 * size[i]
                                          and not narrow)
                        if not (alias_near >= 0.55 and alias_overlap >= 0.65 or
                                reciprocal or partial_bridge or flat or contained_truncation):
                            continue
                        if min(owner.box.size[2], other.box.size[2]) + 0.06 < max(owner.box.size[2], other.box.size[2]):
                            # Vertically partial views may legitimately show
                            # different bounds. A compact support plane must
                            # not claim a distinct item resting on it.
                            if narrow:
                                continue
                    if owner.global_id is None and not (alias_near >= 0.56 or same_scale and near >= 0.75):
                        continue
                if not self._vote(owner, other, kind, stamp):
                    if (kind == "opposite" or current_flush or near >= 0.70 and approx >= 0.68
                            or alias_near >= 0.55 and alias_overlap >= 0.80):
                        output.hold_registration.update(track.local_track_id for track in (owner, other)
                                                        if track.global_id is None)
                    continue
                if kind == "opposite":
                    keeper, retired = sorted((owner, other), key=lambda track: track.first_seen_ns)
                elif owner.global_id is None or alias_near >= 0.55 and size[i] >= 0.92 * view_size:
                    keeper, retired = other, owner
                elif (not flush and not contained_truncation and other.global_id is not None
                      and size[i] >= 0.78 * owner.box.diagonal):
                    keeper, retired = sorted((owner, other), key=lambda track: track.first_seen_ns)
                else:
                    keeper, retired = owner, other
                if keeper.local_track_id in retired_ids:
                    continue
                output.merges.append((keeper, retired))
                if kind == "opposite" or (not flush and not contained_truncation
                                          and min(size[i], view_size) >= 0.48 * max(size[i], view_size)
                                          and min(keeper.box.size[2], retired.box.size[2]) > 0.14):
                    output.complementary.add((keeper.local_track_id, retired.local_track_id))
                retired_ids.add(retired.local_track_id)
                self._retire(keeper, retired, camera)
                if retired is owner:
                    if other_row is None or replace_fragment:
                        if other_row is not None:
                            output.suppressed.add(other_row)
                        output.redirected[row] = keeper
                    else:
                        output.suppressed.add(row)
                    break
                if other_row is not None:
                    output.suppressed.add(other_row)
                if row not in matches and keeper.local_track_id not in track_rows:
                    output.redirected[row] = keeper

        credited = {track.local_track_id for row, track in matches.items() if row not in output.suppressed}
        credited.update(track.local_track_id for track in output.redirected.values())
        for row, view in enumerate(views):
            owner = matches.get(row)
            if row in output.suppressed or row in output.redirected or owner is not None and owner.global_id is not None:
                continue
            proofs = []
            for track in static:
                if track.global_id is None or track.local_track_id in retired_ids:
                    continue
                for reference in self._aliases.get(track.local_track_id, ()):
                    if np.any(_clip_gap(reference.surface, view.surface) > 0.034):
                        continue
                    _, cells, _ = _project_reference(reference.surface, frame)
                    if _mask_overlap(masks[row], cells) < 0.72:
                        continue
                    near = _overlap(view.surface.tree, reference.surface.xyz, 0.041)
                    reverse = _overlap(reference.surface.tree, view.surface.xyz, 0.038)
                    partial_bridge = (reference.box.partial and view.observation.box.partial and near >= 0.65
                                      and reverse >= 0.46 and _mask_overlap(masks[row], cells) >= 0.84
                                      and min(reference.box.size[2], view.observation.box.size[2]) > 0.14)
                    if min(near, reverse) >= 0.77 or partial_bridge:
                        proofs.append((min(near, reverse), track))
                        break
            proofs.sort(key=lambda entry: entry[0], reverse=True)
            if not proofs or len(proofs) > 1 and proofs[0][0] - proofs[1][0] < 0.12:
                continue
            keeper = proofs[0][1]
            if owner is not None and owner.local_track_id not in retired_ids:
                output.merges.append((keeper, owner))
                retired_ids.add(owner.local_track_id)
                self._retire(keeper, owner, camera)
            if keeper.local_track_id in credited:
                output.suppressed.add(row)
            else:
                output.redirected[row] = keeper
                credited.add(keeper.local_track_id)

        # A tiny patch embedded in a larger observed surface may be an
        # unmatched detection rather than a separate instance to register.
        for row, view in enumerate(views):
            if row in matches or row in output.redirected:
                continue
            child_mask = masks[row]
            for parent_row, owner in matched_wholes:
                if owner.local_track_id in retired_ids or owner.global_id is None:
                    continue
                parent = views[parent_row]
                covered = _mask_containment(masks[parent_row], child_mask)
                if _surface_patch(owner.surface, owner.box, view.surface, view.observation.box, covered):
                    output.suppressed.add(row)
                    break
        self._redirect_fragments(frame, views, static, projections, matches, output, retired_ids, credited)
        final_matches = dict(matches)
        final_matches.update(output.redirected)
        for row, track in final_matches.items():
            if row in output.suppressed or track.local_track_id in retired_ids or track.state == "absent":
                continue
            view = views[row]
            box = view.observation.box
            if track.local_track_id not in static_ids and row not in output.stationary_reobservations:
                prior = self._recent.get(track.local_track_id)
                if (track.local_track_id not in tentative or prior is None or prior.motion_ns != track.last_motion_ns
                        or not _same_pixel_footprint(prior, view, frame)):
                    continue
            if not box.partial and view.surface.measured_count >= 6 and view.surface.measured_fraction >= 0.48:
                self._recent[track.local_track_id] = _Reference(
                    view.surface, box, camera, frame.T_map_camera, frame.K, frame.raw_depth.shape,
                    _view_cells(view), motion_ns=track.last_motion_ns, stamp_ns=stamp,
                    mask_bounds=view.observation.mask_bbox,
                )
        return output
