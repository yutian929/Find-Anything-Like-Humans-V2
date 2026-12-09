"""World-space instance association, bounded surface fusion, and presence tracking."""

from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from hashlib import blake2b
from math import log, sqrt
from struct import pack

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..models import Box, Frame, Observation
from .box_review import large_box, large_clear_volume, weak_box_support
from .presence import (ThinReference, body_cleared, exposed_support_clearance, observed_support_plane,
                       remember_thin_observation, repaired_surface_clearance, thin_removal_evidence)
from .consolidation import Consolidator
from .shape import (axes, connected_horizontal_extent, covers_extent, end_on_axes, extension_region, footprint_yaw,
                    panel_alignment, panel_normal, shortens_end_on_axis, union_extent)
from .support import SupportFootprint, compatible_support, measured_support_patch, support_cleared, support_footprint


@dataclass(frozen=True)
class TrackerConfig:
    voxel_m: float = 0.025
    observation_points: int = 900
    surface_points: int = 3200
    surface_distance_m: float = 0.085
    min_surface_overlap: float = 0.32
    max_cost: float = 0.74
    ambiguity_margin: float = 0.055
    confirm_hits: int = 3
    confirm_span_s: float = 0.15
    candidate_timeout_s: float = 4.0
    absence_checks: int = 3
    absence_interval_s: float = 0.18
    absence_reset_s: float = 1.8
    removal_evidence_window_s: float | None = None
    min_depth_samples: int = 10
    absence_fraction: float = 0.72
    move_max_m: float = 0.60
    move_max_gap_s: float = 0.90
    semantic_weight: float = 0.0
    check_replacement: bool = True
    replacement_max_gap_s: float | None = None
    protect_distinct_views: bool = True
    fusion_margin_m: float = 0.024
    fusion_margin_fraction: float = 0.075
    prune_free_space: bool = True
    box_refit_interval_s: float = 0.75
    guard_part_identity: bool = True
    consolidate_instances: bool = True
    check_thin_removal: bool = True
    review_large_boxes: bool = True

    def __post_init__(self):
        if self.voxel_m <= 0 or self.surface_distance_m <= 0:
            raise ValueError("Voxel size and surface distance must be positive")
        if not 8 <= self.observation_points <= self.surface_points:
            raise ValueError("Point budgets must satisfy 8 <= observation_points <= surface_points")
        if min(self.confirm_hits, self.absence_checks, self.min_depth_samples) < 1:
            raise ValueError("Tracking evidence counts must be positive")
        if (self.removal_evidence_window_s is not None
                and (not np.isfinite(self.removal_evidence_window_s)
                     or self.removal_evidence_window_s < self.absence_interval_s * (self.absence_checks - 1))):
            raise ValueError("Removal evidence window must fit the required clearance checks")
        if (self.replacement_max_gap_s is not None
                and (not np.isfinite(self.replacement_max_gap_s) or self.replacement_max_gap_s <= 0)):
            raise ValueError("Replacement gap must be positive")
        if not 0 <= self.semantic_weight <= 1:
            raise ValueError("semantic_weight must be between zero and one")
        if (not np.isfinite([self.fusion_margin_m, self.fusion_margin_fraction]).all()
                or self.fusion_margin_m <= 0 or not 0 <= self.fusion_margin_fraction <= 0.4):
            raise ValueError("Fusion requires a positive metric margin and a relative margin between 0 and 0.4")
        if not np.isfinite(self.box_refit_interval_s) or self.box_refit_interval_s < 0:
            raise ValueError("Box refit interval must be finite and nonnegative")


@dataclass
class Update:
    assignments: dict[int, str] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    associations: list[dict] = field(default_factory=list)
    changed_tracks: set[int] = field(default_factory=set)


@dataclass
class _Surface:
    xyz: np.ndarray
    colors: np.ndarray
    measured: np.ndarray
    lower: np.ndarray = field(init=False, repr=False)
    upper: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.lower = self.xyz.min(axis=0)
        self.upper = self.xyz.max(axis=0)

    @cached_property
    def tree(self):
        return cKDTree(self.xyz)

    @cached_property
    def median_color(self):
        return np.median(self.colors, axis=0)

    @cached_property
    def color_chroma(self):
        color = self.median_color
        brightness = color.sum()
        return color / brightness if brightness >= 135 else None

    @cached_property
    def measured_xyz(self):
        return self.xyz[self.measured]

    @cached_property
    def measured_tree(self):
        return cKDTree(self.measured_xyz)


@dataclass
class _View:
    observation: Observation
    surface: _Surface
    cell_support: np.ndarray
    feature: np.ndarray | None
    observer: np.ndarray

    @cached_property
    def support(self):
        return support_footprint(self.surface.xyz, self.surface.colors, self.observation.box)


@dataclass
class _Projected:
    pixels: np.ndarray
    cells: np.ndarray
    depth: np.ndarray
    measured: np.ndarray
    rows: np.ndarray


@dataclass
class _Pair:
    cost: float
    geometry_cost: float
    overlap: float
    reverse_overlap: float
    mask_support: float
    semantic: float | None
    near_overlap: float
    enclosing: bool
    panel_offset: np.ndarray | None = None


@dataclass
class Track:
    local_track_id: int
    box: Box
    surface: _Surface
    first_seen_ns: int
    last_seen_ns: int
    last_view: _View
    global_id: int | None = None
    state: str = "candidate"
    hits: int = 1
    geometry_revision: int = 1
    labels: Counter = field(default_factory=Counter)
    features: list[np.ndarray] = field(default_factory=list)
    feature_priorities: list[float] = field(default_factory=list, repr=False)
    feature_confidences: list[float] = field(default_factory=list, repr=False)
    detail_features: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    feature_sum: np.ndarray | None = field(default=None, repr=False)
    presence: dict = field(default_factory=dict)
    box_review_reason: str | None = None
    box_review_votes: int = 0
    negative_hits: int = 0
    last_negative_ns: int | None = None
    first_negative_ns: int | None = None
    pending_move: tuple[_View, int] | None = field(default=None, repr=False)
    motion_step: np.ndarray | None = field(default=None, repr=False)
    last_motion_ns: int | None = None
    last_fusion_ns: int = 0
    last_box_refit_ns: int | None = None
    box_fitted_revision: int = 0
    semantic_feature: np.ndarray | None = field(default=None, repr=False)
    reference_revision: int = 0
    anchor: Box | None = field(default=None, repr=False)
    geometry_views: list[_View] = field(default_factory=list, repr=False)
    recent_geometry: _View | None = field(default=None, repr=False)
    free_cells: dict[tuple[int, int, int], int] = field(default_factory=dict, repr=False)
    foreshortened_axis: np.ndarray | None = field(default=None, repr=False)
    settling_geometry: bool = False
    thin_reference: ThinReference | None = field(default=None, repr=False)
    combined_span: float | None = None
    support: SupportFootprint | None = field(default=None, repr=False)
    recent_support: tuple[int, np.ndarray] | None = field(default=None, repr=False)
    left_view: bool = False
    revisit_wait_ns: int | None = None
    replacement: "Track | None" = field(default=None, repr=False)
    resume_pending: bool = False

    @property
    def key(self):
        return f"C{self.local_track_id}" if self.global_id is None else f"G{self.global_id}"

    @property
    def label(self):
        return self.labels.most_common(1)[0][0] if self.labels else ""

    @property
    def xyz(self):
        return self.surface.xyz

    @property
    def colors(self):
        return self.surface.colors

    @property
    def has_established_extent(self):
        return self.anchor is not None and (
            self.anchor.size.max() >= 0.60 or self.combined_span is not None
            or (self.support is not None and not self.anchor.partial)
        )


def _normalized(feature):
    if feature is None:
        return None
    feature = np.asarray(feature, dtype=np.float32)
    norm = float(np.linalg.norm(feature))
    if feature.ndim == 1 and np.isfinite(norm) and norm > 1e-8:
        return feature / norm
    return None


_MAX_SEMANTIC_VIEWS = 64


def _reference_confidences(track):
    confidences = getattr(track, "feature_confidences", None)
    if confidences is None or len(confidences) != len(track.features):
        # An older reference bank has no trustworthy confidence-to-view
        # correspondence. Preserve its embeddings and mark those rows unknown.
        confidences = [float("nan")] * len(track.features)
        track.feature_confidences = confidences
    return confidences


def _keep_reference(track, feature, priority, confidence, detail=None):
    confidences = _reference_confidences(track)
    if len(track.features) < _MAX_SEMANTIC_VIEWS:
        slot = len(track.features)
        track.features.append(feature)
        track.feature_priorities.append(priority)
        confidences.append(confidence)
    else:
        slot = int(np.argmax(track.feature_priorities))
        if priority >= track.feature_priorities[slot]:
            return
        track.features[slot] = feature
        track.feature_priorities[slot] = priority
        confidences[slot] = confidence
    if detail is not None:
        if not hasattr(track, "detail_features"):
            track.detail_features = {}
        track.detail_features[slot] = detail
    elif getattr(track, "detail_features", None):
        track.detail_features.pop(slot, None)


def _remember_feature(track, view, stamp):
    feature = view.feature
    if feature is None:
        return
    obs = view.observation
    left, top, right, bottom = obs.mask_bbox
    scale = sqrt(max(1, (right - left) * (bottom - top)))
    quality = min(2.5, max(0.15, scale / 80)) * (0.4 if obs.box.partial else 1.0)
    quality *= 0.5 + 0.5 * min(1.0, max(0.0, obs.confidence))

    # Weighted reservoir sampling: each observation gets an independent,
    # repeatable draw. Keeping the smallest exponential keys also lets two
    # tracks merge their sampled histories without resampling either bank.
    digest = blake2b(pack(">qq", stamp, obs.local_id), digest_size=8).digest()
    uniform = (int.from_bytes(digest, "big") + 1) / (2**64 + 1)
    detail = _normalized(getattr(obs, "detail_feature", None))
    _keep_reference(track, feature, -log(uniform) / quality, obs.confidence, detail)
    contribution = quality * feature
    if track.feature_sum is None:
        track.feature_sum = contribution
    else:
        track.feature_sum += contribution
    track.semantic_feature = _normalized(track.feature_sum)


def _merge_features(keeper, retired):
    if retired.feature_sum is None:
        return
    details = getattr(retired, "detail_features", {})
    references = zip(retired.features, retired.feature_priorities, _reference_confidences(retired), strict=True)
    for slot, (feature, priority, confidence) in enumerate(references):
        _keep_reference(keeper, feature, priority, confidence, details.get(slot))
    if keeper.feature_sum is None:
        keeper.feature_sum = retired.feature_sum.copy()
    else:
        keeper.feature_sum += retired.feature_sum
    keeper.semantic_feature = _normalized(keeper.feature_sum)


def _voxel_rows(xyz, measured, voxel_m):
    keys = np.floor(xyz / voxel_m).astype(np.int32)
    if len(keys) <= 1:
        return np.arange(len(keys))
    # Measured representatives take priority. Otherwise retain the previous
    # surface point for a voxel already represented in the fused map.
    x, y, z = keys.T
    order = np.lexsort((~measured, z, y, x))
    sorted_keys = keys[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    return order[first]


def _voxel_indices(xyz, measured, voxel_m, limit):
    rows = _voxel_rows(xyz, measured, voxel_m)
    if len(rows) > limit:
        rows = rows[(np.arange(limit) * len(rows)) // limit]
    return rows


def _cells(pixels, width):
    y, x = np.divmod(pixels, width)
    return y // 8 * ((width + 7) // 8) + x // 8


def _depth_layer(z, measured, observation, intrinsics):
    """Return all points, a supported layer's indices, or no usable layer."""
    x0, y0, x1, y1 = observation.mask_bbox
    angular_span = max((x1 - x0) / intrinsics[0, 0], (y1 - y0) / intrinsics[1, 1])
    if np.ptp(z) <= max(0.24, 1.4 * angular_span * np.mean(z)):
        return slice(None)

    order = np.argsort(z)
    depth = z[order]
    median = depth[len(depth) // 2]
    core = max(1, len(depth) // 30)
    span = depth[-core - 1] - depth[core]
    if span <= max(0.24, 1.4 * angular_span * median):
        return slice(None)
    gaps = np.diff(depth)
    cut = int(np.argmax(gaps)) + 1
    if gaps[cut - 1] < max(0.08, 0.045 + 0.023 * median, 0.14 * span):
        return slice(None)

    near, far = order[:cut], order[cut:]
    near_measured, far_measured = measured[near].sum(), measured[far].sum()
    near_agreement, far_agreement = near_measured / len(near), far_measured / len(far)
    # Well measured surfaces on both sides can be real geometry seen through
    # an occlusion. A depth hole alone is insufficient to remove either side.
    if min(near_agreement, far_agreement) >= 0.55:
        return slice(None)
    if near_measured >= 6 and near_agreement >= 0.60 and far_agreement <= 0.48:
        return near
    if far_measured >= 6 and far_agreement >= 0.60 and near_agreement <= 0.48:
        return far
    return None


def _views(frame, config):
    height, width = frame.raw_depth.shape
    cell_count = ((height + 7) // 8) * ((width + 7) // 8)
    camera = frame.T_map_camera
    result = []
    for observation in frame.observations:
        box = observation.box
        if (box is None or not np.isfinite(box.center).all() or not np.isfinite(box.size).all()
                or not np.isfinite(box.yaw) or np.any(np.asarray(box.size) < 0)):
            continue
        x0, y0, x1, y1 = observation.mask_bbox
        if not box.partial and min(x0, y0, width - x1, height - y1) < 3:
            box = replace(box, partial=True)
            observation = replace(observation, box=box)
        valid = (np.isfinite(observation.xyz).all(axis=1) & (observation.pixels >= 0)
                 & (observation.pixels < height * width))
        xyz, pixels = observation.xyz[valid], observation.pixels[valid]
        if len(xyz) < 4:
            continue
        colors = observation.colors[valid]
        z = (xyz - camera[:3, 3]) @ camera[:3, 2]
        depth = frame.raw_depth.flat[pixels]
        measured = (np.isfinite(depth) & (depth > 0.10) & (np.abs(depth - z) <= 0.05 + 0.018 * z))
        layer = _depth_layer(z, measured, observation, frame.K)
        if layer is None:
            continue
        trimmed = isinstance(layer, np.ndarray)
        if trimmed:
            xyz, colors = xyz[layer], colors[layer]
            pixels, measured = pixels[layer], measured[layer]
        connected = connected_horizontal_extent(xyz, measured, box)
        if connected is None:
            continue
        trimmed_extent = isinstance(connected, np.ndarray)
        if trimmed_extent:
            xyz, colors = xyz[connected], colors[connected]
            pixels, measured = pixels[connected], measured[connected]
        selected = _voxel_indices(xyz, measured, config.voxel_m, config.observation_points)
        # A few measured voxels at one tip of a rejected mask cannot
        # represent that observation or keep a neighboring track present.
        if trimmed and len(selected) < 12:
            y, x = np.divmod(pixels, width)
            if max(np.ptp(x), np.ptp(y)) < 0.22 * max(x1 - x0, y1 - y0):
                continue
        surface = _Surface(xyz[selected], colors[selected], measured[selected])
        if trimmed or trimmed_extent:
            box = _fit_box(surface, box.yaw, box.partial)
            observation = replace(observation, box=box, xyz=xyz, colors=colors, pixels=pixels)
        cell_support = np.zeros(cell_count, dtype=bool)
        cell_support[_cells(pixels, width)] = True
        if trimmed_extent:
            y, x = np.divmod(pixels, width)
            bounds = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
            observation = replace(observation, mask_bbox=bounds, mask_cells=cell_support)
        result.append(_View(observation, surface, cell_support, _normalized(observation.feature), camera[:3, 3]))
    return result


def _project(surface, frame):
    camera = frame.T_map_camera
    xyz = (surface.xyz - camera[:3, 3]) @ camera[:3, :3]
    z = xyz[:, 2]
    front = np.flatnonzero(z > 0.08)
    xy = xyz[front] @ frame.K[:2].T / z[front, None]
    height, width = frame.raw_depth.shape
    inside = ((xy[:, 0] >= 0.0) & (xy[:, 0] < width - 0.5)
              & (xy[:, 1] >= 0.0) & (xy[:, 1] < height - 0.5))
    u, v = np.rint(xy[inside]).astype(np.intp).T
    rows = front[inside]
    px = v * width + u
    if not len(px):
        return _EMPTY_PROJECTION
    order = np.lexsort((z[rows], px))
    sorted_pixels = px[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_pixels[1:] != sorted_pixels[:-1]
    rows = rows[order[first]]
    px = sorted_pixels[first]
    return _Projected(px, _cells(px, width), z[rows], surface.measured[rows], rows)


_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T.astype(bool)
_EMPTY_PROJECTION = _Projected(np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp),
                               np.empty(0), np.empty(0, dtype=bool), np.empty(0, dtype=np.intp))


def _projections(tracks, frame):
    if not tracks:
        return {}
    lower = np.stack([track.surface.lower for track in tracks])
    upper = np.stack([track.surface.upper for track in tracks])
    bounds = np.where(_CORNERS, upper[:, None], lower[:, None])
    camera = frame.T_map_camera
    points = (bounds - camera[:3, 3]) @ camera[:3, :3]
    depth = points[..., 2]
    horizontal, vertical = np.moveaxis(points @ frame.K[:2].T, -1, 0)
    height, width = frame.raw_depth.shape
    # Each pinhole frustum plane is linear in camera coordinates. Only reject
    # when every corner of the surface envelope lies outside the same plane.
    visible = ((depth > 0.08).any(axis=1) & (horizontal >= 0).any(axis=1) &
               (vertical >= 0).any(axis=1) & (horizontal < (width - 0.5) * depth).any(axis=1) &
               (vertical < (height - 0.5) * depth).any(axis=1))
    return {track.local_track_id: _project(track.surface, frame) if inside else _EMPTY_PROJECTION
            for track, inside in zip(tracks, visible)}


def _plausible_pairs(views, tracks, radius):
    boxes_a = [view.observation.box for view in views]
    boxes_b = [track.box for track in tracks]
    centers_a = np.stack([box.center for box in boxes_a])
    centers_b = np.stack([box.center for box in boxes_b])
    scales_a = np.linalg.norm(np.stack([box.size for box in boxes_a]), axis=1)
    scales_b = np.linalg.norm(np.stack([box.size for box in boxes_b]), axis=1)
    scale = np.minimum(scales_a[:, None], scales_b[None, :])
    largest = np.maximum(scales_a[:, None], scales_b[None, :])
    delta = np.linalg.norm(centers_a[:, None] - centers_b[None, :], axis=2)
    lower_a = np.stack([view.surface.lower for view in views])
    lower_b = np.stack([track.surface.lower for track in tracks])
    upper_a = np.stack([view.surface.upper for view in views])
    upper_b = np.stack([track.surface.upper for track in tracks])
    gap = np.maximum(lower_a[:, None] - upper_b[None, :], lower_b[None, :] - upper_a[:, None])
    panels_a = np.array([panel_normal(box) is not None for box in boxes_a])
    panels_b = np.array([track.global_id is not None and panel_normal(box) is not None
                         for track, box in zip(tracks, boxes_b)])
    plane_pair = panels_a[:, None] & panels_b[None, :]
    gap_limit = np.where(plane_pair, max(radius * 1.65, 0.18), radius * 1.65)
    # A broad observation may extend much farther than the visible fragment
    # used to register the instance. Surface and mask evidence still decide the match.
    center_limit = np.maximum(np.maximum(0.30, scale * 0.85 + 0.16), 0.54 * largest + 0.08)
    plausible = (gap <= gap_limit[..., None]).all(axis=2) & (delta <= center_limit)
    heights_a = np.array([box.size[2] for box in boxes_a])
    heights_b = np.array([box.size[2] for box in boxes_b])
    z_a, z_b = centers_a[:, 2, None], centers_b[None, :, 2]
    partial_a = np.array([box.partial for box in boxes_a])[:, None]
    partial_b = np.array([box.partial for box in boxes_b])[None, :]
    # A thin support at the bottom of a standing object provides evidence
    # for the support plane and should never continue the tall object's ID.
    low_a = np.where(heights_a >= 0.30, np.minimum(0.11, 0.057 + 0.09 * heights_a), 0.045)
    low_b = np.where(heights_b >= 0.30, np.minimum(0.11, 0.057 + 0.09 * heights_b), 0.045)
    a_is_support = ((heights_a[:, None] < low_b[None, :]) & (heights_b[None, :] > 0.14) &
                    (z_a <= z_b - heights_b[None, :] * 0.30) & ~partial_a)
    b_is_support = ((heights_b[None, :] < low_a[:, None]) & (heights_a[:, None] > 0.14) &
                    (z_b <= z_a - heights_a[:, None] * 0.30) & ~partial_b)
    # A cropped low item can still lie entirely at the foot of a tall track.
    # Preserve the tall identity until a view of its standing geometry returns.
    a_is_support |= ((heights_b[None, :] >= 0.30) & (heights_a[:, None] < low_b[None, :]) &
                     (z_a <= z_b - 0.44 * heights_b[None, :]))
    b_is_support |= ((heights_a[:, None] >= 0.30) & (heights_b[None, :] < low_a[:, None]) &
                     (z_b <= z_a - 0.44 * heights_a[:, None]))
    plausible &= ~(a_is_support | b_is_support)
    return np.argwhere(plausible), delta, scale


def _fit_box(surface, yaw, partial):
    rotation = axes(yaw)
    local = surface.xyz @ rotation
    if len(local) >= 100:
        lower, upper = np.quantile(local, [0.01, 0.99], axis=0)
    else:
        lower, upper = local.min(axis=0), local.max(axis=0)
    center = ((lower + upper) * 0.5) @ rotation.T
    return Box(center, np.maximum(upper - lower, 0.01), yaw, partial)


def _box_support(xyz, box, padding):
    return (np.abs((xyz - box.center) @ axes(box.yaw)) <= box.size * 0.5 + padding).all(axis=1)


def _subset(surface, keep):
    return _Surface(surface.xyz[keep], surface.colors[keep], surface.measured[keep])


def _translated(surface, offset):
    return _Surface(surface.xyz + offset, surface.colors, surface.measured)


def _different_surface_color(first, second):
    a, b = first.color_chroma, second.color_chroma
    if a is None or b is None:
        return False
    red_a, red_b = a[0] - a[1], b[0] - b[1]
    return max(np.abs(a - b)) > 0.075 or (abs(red_a - red_b) > 0.075 and max(red_a, red_b) > 0.135)


def _revisit_similarity(track, feature):
    if feature is None:
        return None
    references = [*track.features, track.last_view.feature]
    return max((float(ref @ feature) for ref in references
                if ref is not None and ref.shape == feature.shape), default=None)


def _appearance_evidence(track, view):
    sim = _revisit_similarity(track, view.feature)
    if sim is None:
        return "missing"
    contradicts = sim < 0.60 or (sim < 0.72 and view.observation.label not in track.labels)
    if sim < 0.86 and not contradicts:
        current = view.surface.median_color
        old = track.surface.median_color
        different_color = _different_surface_color(track.surface, view.surface)
        contradicts = different_color or abs(np.median(current) - np.median(old)) > 70
    return "conflict" if contradicts else "agree"


def _replacement_evidence(track, view, projection):
    """Only comparable, depth-supported views of the same location can prove a swap."""
    appearance = _appearance_evidence(track, view)
    if appearance != "conflict":
        return appearance
    box = view.observation.box
    span = np.linalg.norm(track.box.size)
    if (box.partial or np.count_nonzero(view.surface.measured) < 8
            or not 0.60 * span <= np.linalg.norm(box.size) <= 1.60 * span
            or np.linalg.norm(track.box.center - box.center) > max(0.045, 0.25 * span)
            or not len(projection.cells) or view.cell_support[projection.cells].mean() < 0.45):
        return "incomplete"
    return "conflict"


def _support_reveals_replacement(track, view, projection, frame):
    """Check a changed footprint against raw support and the historical appearance bank."""
    old, new = track.box, view.observation.box
    if (track.global_id is None or old.partial or new.partial or track.support is not None
            or len(projection.pixels) < 24 or not _clear_view(view) or view.feature is None
            or np.prod(new.size[:2]) >= 0.52 * np.prod(old.size[:2])):
        return False
    references = [ref for ref in track.features if ref.shape == view.feature.shape]
    if len(references) < 5 or np.median(np.stack(references) @ view.feature) >= 0.70:
        return False
    support = observed_support_plane(projection.pixels, frame)
    if support is None:
        return False
    level, on_plane = support
    if np.count_nonzero(view.surface.measured & (view.surface.xyz[:, 2] > level + 0.035)) < 8:
        return False
    y, x = np.divmod(projection.pixels, frame.raw_depth.shape[1])
    left, top, right, bottom = view.observation.mask_bbox
    outside = (x < left - 2) | (x >= right + 2) | (y < top - 2) | (y >= bottom + 2)
    far_from_view = view.surface.tree.query(track.xyz[projection.rows], distance_upper_bound=0.033)[0]
    delta = frame.raw_depth.flat[projection.pixels] - projection.depth
    cleared = on_plane & outside & ~np.isfinite(far_from_view) & (delta >= -0.02)
    return (np.count_nonzero(cleared) >= max(16, 0.28 * len(projection.pixels))
            and len(np.unique(projection.cells[cleared])) >= 4)


def _extends_shape(track, view, margin):
    anchor = track.anchor
    current = view.surface
    if (anchor is None or current.measured.mean() < 0.46
            or _different_surface_color(track.surface, current)):
        return None
    extension = extension_region(anchor, current, margin)
    if not extension.any():
        return None
    # Require the new observation to explain previously recorded geometry.
    # This keeps an unrelated overlapping object from extending the anchor.
    overlap = current.tree.query(track.xyz, distance_upper_bound=0.055)[0]
    if np.mean(np.isfinite(overlap)) < 0.50:
        return None
    return extension


def _representative(views):
    """Choose a full observation with geometry consistent with the other recent views."""
    full = [view for view in views if not view.observation.box.partial]
    choices = full if len(full) >= 2 else views
    if len(choices) == 1:
        return choices[0]
    boxes = [view.observation.box for view in choices]
    centers = np.stack([box.center for box in boxes])
    sizes = np.sort(np.stack([box.size for box in boxes]), axis=1)
    normalized = np.maximum(np.maximum(sizes[:, None], sizes[None]), 0.06)
    shape_delta = np.mean(np.abs(sizes[:, None] - sizes[None]) / normalized, axis=2)
    center_delta = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    # Prefer well supported, untruncated views when size and center scores are close.
    quality = np.array([0.08 * np.mean(view.surface.measured) - 0.08 * view.observation.box.partial
                        for view in choices])
    score = np.mean(shape_delta + 2.5 * center_delta, axis=1) - quality
    return choices[int(np.argmin(score))]


def _merge_surface(previous, current, admit, config):
    if not admit.any():
        return previous
    xyz = np.concatenate((previous.xyz, current.xyz[admit]))
    colors = np.concatenate((previous.colors, current.colors[admit]))
    measured = np.concatenate((previous.measured, current.measured[admit]))
    voxel = config.voxel_m
    rows = _voxel_rows(xyz, measured, voxel)
    # A dense close-up can otherwise use most of the point budget, repeatedly
    # thinning parts of the object that were only visible in earlier views.
    while len(rows) > config.surface_points:
        voxel *= 1.25
        rows = _voxel_rows(xyz, measured, voxel)
    if len(rows) == len(previous.xyz) and np.all(rows < len(previous.xyz)):
        return previous
    return _Surface(xyz[rows], colors[rows], measured[rows])


def _combine_faces(first, second, config):
    """Keep verified complementary geometry within a finite object envelope."""
    low = max(first.surface.lower[2], second.surface.lower[2])
    high = min(first.surface.upper[2], second.surface.upper[2])
    extent = min(first.box.size[2], second.box.size[2])
    if (high - low < min(0.022, 0.45 * extent)
            and (extent > 0.024 or low - high > 0.023)):
        return None
    largest = max(np.linalg.norm(first.box.size), np.linalg.norm(second.box.size))
    limit = (first.combined_span if first.combined_span is not None else largest) * 1.45 + 0.050
    combined = _merge_surface(first.surface, second.surface, np.ones(len(second.xyz), dtype=bool), config)
    if combined is first.surface:
        return None
    box = _fit_box(combined, first.box.yaw, first.box.partial and second.box.partial)
    if np.linalg.norm(box.size) > limit:
        return None
    return combined, box, largest if first.combined_span is None else first.combined_span


def _combine_support_surfaces(track, other, other_box, footprint, config):
    if (other_box.partial and not track.box.partial) or not compatible_support(track.support, footprint):
        return None
    original = track.support
    top = max(original.height, footprint.height)
    # Both surfaces can contribute the support and its sides. A point above
    # that surface is evidence about a different object resting on it.
    area_ratio = float(np.prod(footprint.spans) / np.prod(original.spans))
    shared = np.minimum(original.bounds[1], footprint.bounds[1]) - np.maximum(original.bounds[0], footprint.bounds[0])
    if (track.box.partial and not other_box.partial and area_ratio >= 1.20
            and np.all(shared >= 0.82 * original.spans) and other.measured.mean() >= 0.42):
        # Replace a clipped reference only when a clear view spans its edges
        # in both directions. A bigger area can still miss an entire side.
        surface = _subset(other, other.xyz[:, 2] <= top + 0.032)
    elif area_ratio <= 1 / 1.20 and np.mean(track.surface.measured) >= 0.42:
        surface = _subset(track.surface, track.xyz[:, 2] <= top + 0.032)
    else:
        previous = track.surface
        keep = previous.xyz[:, 2] <= top + 0.032
        if not keep.all():
            previous = _subset(previous, keep)
        admit = other.xyz[:, 2] <= top + 0.032
        surface = _merge_surface(previous, other, admit, config)
    box = _fit_box(surface, track.box.yaw, track.box.partial and other_box.partial)
    combined = support_footprint(surface.xyz, surface.colors, box)
    if combined is None:
        return None
    limit = np.maximum(original.spans, footprint.spans) * 1.30 + 0.035
    if np.any(combined.spans > limit):
        return None
    return surface, box, combined


def _free_space(surface, observation, frame, *, measured_only=True):
    """Return older points contradicted by currently visible sensor rays."""
    pose = frame.T_map_camera
    points = (surface.xyz - pose[:3, 3]) @ pose[:3, :3]
    depth = points[:, 2]
    rows = np.flatnonzero((depth > 0.08) & (surface.measured | (not measured_only)))
    xy = np.rint((points[rows] @ frame.K[:2].T) / depth[rows, None]).astype(np.intp)
    height, width = frame.raw_depth.shape
    x, y = xy.T
    inside = (x > 0) & (y > 0) & (x + 1 < width) & (y + 1 < height)
    rows, x, y = rows[inside], x[inside], y[inside]
    # A whole pixel neighborhood needs to see behind the model. Depth holes
    # and nearer surfaces at silhouettes then supply no negative evidence.
    background = np.minimum.reduce([frame.raw_depth[y + dy, x + dx]
                                    for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    free = np.isfinite(background) & (background > depth[rows] + 0.055 + 0.020 * depth[rows])
    if frame.person_mask is not None:
        free &= ~frame.person_mask[y, x]
    rows = rows[free]
    supported = observation.tree.query(surface.xyz[rows], distance_upper_bound=0.046)[0]
    return rows[~np.isfinite(supported)]


def _clear_view(view):
    return (not view.observation.box.partial and np.count_nonzero(view.surface.measured) >= 8
            and view.surface.measured.mean() >= 0.55)


def _visible_outside_mask(surface, view, frame):
    """Find prior points visibly beyond the current silhouette, excluding occluders."""
    p = _project(surface, frame)
    if len(p.rows) < 0.72 * len(surface.xyz):
        return np.empty(0, dtype=np.intp)
    height, width = frame.raw_depth.shape
    y, x = np.divmod(p.pixels, width)
    inside = (x > 0) & (x + 1 < width) & (y > 0) & (y + 1 < height)
    rows, x, y = p.rows[inside], x[inside], y[inside]
    depth = p.depth[inside]
    saved = frame.raw_depth[y, x]
    tolerance = 0.027 + 0.013 * depth
    valid = np.isfinite(saved) & (saved > 0.10)
    occluded = valid & (saved < depth - tolerance)
    if frame.person_mask is not None:
        occluded |= frame.person_mask[y, x]
    if np.mean(valid) < 0.72 or np.mean(occluded) > 0.23:
        return np.empty(0, dtype=np.intp)
    x0, y0, x1, y1 = view.observation.mask_bbox
    outside_box = (x < x0 - 3) | (x >= x1 + 3) | (y < y0 - 3) | (y >= y1 + 3)
    outside_mask = ~view.observation.mask_cells[p.cells[inside]]
    return rows[valid & ~occluded & outside_box & outside_mask]


class MapTracker:
    """Update candidate and global instances once per RGB-D timestamp."""

    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self.tracks: dict[int, Track] = {}
        self._next_track_id = 1
        self._next_global_id = 1
        self._last_stamp_ns = None
        self.aliases: dict[str, str] = {}
        self._consolidation = Consolidator() if self.config.consolidate_instances else None
        self._held_candidates: set[int] = set()

    def _pair(self, view, track, projected, delta, scale):
        current, previous = view.surface, track.surface
        mask_support = float(np.mean(view.cell_support[projected.cells])) if len(projected.cells) else 0.0
        anchor = track.anchor
        box = view.observation.box
        if (self.config.guard_part_identity and anchor is not None and not anchor.partial
                and not box.partial and mask_support < 0.32
                and np.linalg.norm(box.size) < 0.48 * np.linalg.norm(anchor.size)):
            # The image support veto is independent of the surface distances.
            return None
        radius = self.config.surface_distance_m
        distance = previous.tree.query(current.xyz, distance_upper_bound=radius)[0]
        cover = float(np.mean(np.isfinite(distance)))
        panel_offset = None
        if anchor is not None and mask_support >= 0.17:
            panel = panel_alignment(previous, anchor, current, box)
            if panel is not None:
                panel_offset, aligned = panel
                if np.mean(aligned <= 0.045) >= np.mean(distance <= 0.045):
                    distance = aligned
                    cover = float(np.mean(np.isfinite(distance)))
        near_cover = float(np.mean(distance <= 0.038))
        enclosing = False
        expanding = False
        if anchor is not None and (anchor.partial or anchor.size.max() >= 0.34 or anchor.size.min() >= 0.085):
            # Lifting the enclosing-mask veto needs actual observed extension,
            # not just a larger detection box.
            if (mask_support >= 0.44 and (cover < self.config.min_surface_overlap or near_cover < 0.56)
                    and np.linalg.norm(box.size) >= 1.18 * np.linalg.norm(anchor.size)):
                margin = np.minimum(0.080, 0.032 + 0.025 * anchor.size)
                expanding = _extends_shape(track, view, margin) is not None
        if self.config.guard_part_identity and anchor is not None and not anchor.partial:
            anchor_span = float(np.linalg.norm(anchor.size))
            observation_span = float(np.linalg.norm(box.size))
            enclosing = not expanding and observation_span > 1.55 * anchor_span and near_cover < 0.56
            if (panel_offset is None and mask_support < 0.49
                    and (near_cover < 0.65 or observation_span < 0.62 * anchor_span)
                    and _different_surface_color(current, previous)):
                return None
        if (not expanding and panel_offset is None and anchor is not None and not anchor.partial and len(current.xyz) >= 22
                and near_cover < 0.25 and mask_support < 0.30 and delta > 0.08):
            padding = np.minimum(0.16, 0.035 + 0.12 * anchor.size)
            if np.mean(_box_support(current.xyz, anchor, padding)) < 0.30:
                return None
        if cover < self.config.min_surface_overlap and not expanding:
            # An adjacent view can expose a largely fresh surface on the same
            # object. The image support and its 3-D envelope must also agree.
            span = np.maximum(np.minimum(current.upper, previous.upper) -
                              np.maximum(current.lower, previous.lower) + radius, 0)
            extent = np.minimum(current.upper - current.lower, previous.upper - previous.lower) + radius
            overlap_bounds = float(np.prod(span / extent))
            if cover < 0.12 or mask_support < 0.40 or overlap_bounds < 0.25:
                return None
        close = float(np.mean(np.minimum(distance / radius, 1.0)))
        recent = track.last_view
        # Tiny fragments are enough for a short ID update, but must not become
        # the sole reference that the next full observation needs to explain.
        fragment = (anchor is not None and not anchor.partial
                    and np.linalg.norm(recent.observation.box.size) < 0.72 * np.linalg.norm(anchor.size))
        reference = previous if fragment else recent.surface
        reverse_radius = min(radius, 0.050) if fragment else radius
        points = reference.xyz if panel_offset is None else reference.xyz + panel_offset
        reverse = current.tree.query(points, distance_upper_bound=reverse_radius)[0]
        reverse_cover = float(np.mean(np.isfinite(reverse)))
        if (self.config.protect_distinct_views and not expanding and panel_offset is None and track.global_id is not None and
                not view.observation.box.partial and len(current.xyz) >= 22 and
                np.linalg.norm(view.observation.box.size) >= 0.14 and
                mask_support < 0.20 and reverse_cover < 0.48 and near_cover < 0.52):
            recent = track.last_view.surface.tree.query(current.xyz, distance_upper_bound=0.022)[0]
            if np.mean(np.isfinite(recent)) < 0.42:
                return None
        position = min(delta / max(0.24, 0.56 * scale), 1.0)
        # Allow a real fragment to retain its parent's identity without making
        # it equivalent to a well-observed full object during assignment.
        geometry = (0.46 * (1.0 - cover) + 0.19 * close + 0.15 * position +
                    0.09 * (1.0 - mask_support) + 0.11 * (1.0 - reverse_cover))
        if panel_offset is not None:
            # The center of a clipped panel is free to move along the plane.
            geometry -= 0.12 * position
        if track.global_id is None:
            geometry += 0.025
        semantic = None
        cost = geometry
        if self.config.semantic_weight and view.feature is not None and track.semantic_feature is not None:
            if view.feature.shape == track.semantic_feature.shape:
                semantic = float(view.feature @ track.semantic_feature)
                cost += self.config.semantic_weight * float(np.clip((0.75 - semantic) * 2.0, -1.0, 1.0))
        return _Pair(cost, geometry, cover, reverse_cover, mask_support, semantic, near_cover, enclosing, panel_offset)

    def _mixed_observations(self, views, tracks, pairs, result):
        plausible = {}
        for (row, col), pair in pairs.items():
            if 0.22 <= pair.overlap <= 0.83 and pair.reverse_overlap >= 0.68 and tracks[col].global_id is not None:
                plausible.setdefault(row, []).append(col)
        mixed = set()
        for row, cols in plausible.items():
            if len(cols) < 2:
                continue
            radius = min(self.config.surface_distance_m, 0.045)
            xyz = views[row].surface.xyz
            supports = [np.isfinite(tracks[col].surface.tree.query(xyz, distance_upper_bound=radius)[0])
                        for col in cols]
            for right, mask in enumerate(supports):
                for left, other in enumerate(supports[:right]):
                    if (np.mean(mask & ~other) >= 0.22 and np.mean(other & ~mask) >= 0.22 and
                            np.mean(mask | other) >= 0.78):
                        mixed.add(row)
                        result.events.append(dict(type="merged_observation", local_id=views[row].observation.local_id,
                                                  tracks=[tracks[cols[left]].key, tracks[cols[right]].key]))
                        break
                if row in mixed:
                    break
        return mixed

    def _separate_proposals(self, views, tracks, pairs):
        """Prefer the mask that explains a known surface over a nearby small detection."""
        preferred = {}
        for (row, col), pair in pairs.items():
            if (tracks[col].global_id is not None and not pair.enclosing
                    and pair.mask_support >= 0.50 and pair.overlap >= 0.80):
                if col not in preferred or pair.mask_support > pairs[preferred[col], col].mask_support:
                    preferred[col] = row
        for (row, col), pair in pairs.items():
            other = preferred.get(col)
            if other is None or other == row or pair.enclosing or pair.mask_support > 0.25:
                continue
            reference = pairs[other, col]
            if (reference.mask_support - pair.mask_support < 0.30
                    or not reference.cost - 0.10 <= pair.cost <= reference.cost + self.config.ambiguity_margin):
                continue
            small, large = views[row].cell_support, views[other].cell_support
            small_area = np.count_nonzero(small)
            if (2.2 * small_area <= np.count_nonzero(large)
                    and np.count_nonzero(small & large) < 0.48 * small_area):
                yield row, col

    def _associate(self, views, tracks, projections, result):
        if not views or not tracks:
            return {}, set()
        config = self.config
        cost = np.full((len(views), len(tracks) + len(views)), config.max_cost, dtype=np.float64)
        pairs = {}
        diagnostics = {}
        plausible, delta, scale = _plausible_pairs(views, tracks, config.surface_distance_m)
        for row, col in plausible:
            view, track = views[row], tracks[col]
            pair = self._pair(view, track, projections[track.local_track_id],
                              float(delta[row, col]), float(scale[row, col]))
            if pair is not None and pair.geometry_cost < config.max_cost:
                pairs[row, col] = pair
                if not pair.enclosing:
                    cost[row, col] = pair.cost
                diagnostic = dict(
                    local_id=view.observation.local_id, track=track.key, cost=round(pair.cost, 4),
                    geometry_cost=round(pair.geometry_cost, 4), surface=round(pair.overlap, 4),
                        image=round(pair.mask_support, 4), semantic=pair.semantic,
                        enclosing=pair.enclosing, selected=False,
                )
                diagnostics[row, col] = diagnostic
                result.associations.append(diagnostic)
        for row, col in list(self._separate_proposals(views, tracks, pairs)):
            del pairs[row, col]
            cost[row, col] = config.max_cost
            diagnostics[row, col]["separate_proposal"] = True
        matches = {}
        # A strong partial/overlapping observation can be deferred without
        # immediately registering a second representation of the same object.
        deferred = {row for (row, col), pair in pairs.items()
                    if not pair.enclosing and pair.overlap >= 0.62 and (pair.near_overlap >= 0.50 or pair.mask_support >= 0.32)
                    and tracks[col].state != "absent"}
        mixed = self._mixed_observations(views, tracks, pairs, result)
        for row in mixed:
            cost[row] = config.max_cost
        deferred.update(mixed)
        rows, cols = linear_sum_assignment(cost)
        # A track already claimed by a distinctly better observation cannot also
        # be a viable alternative for an adjacent item in this frame.
        owners = {col: row for row, col in zip(rows, cols)
                  if row not in mixed and (row, col) in pairs and cost[row, col] < config.max_cost}
        claimed = {row: col for col, row in owners.items()}
        options_by_row = {}
        options_by_col = {}
        for row, col in pairs:
            if row not in mixed:
                options_by_row.setdefault(row, []).append(col)
                options_by_col.setdefault(col, []).append(row)
        for row, col in zip(rows, cols):
            pair = pairs.get((row, col))
            if row in mixed or pair is None or pair.enclosing or pair.cost >= config.max_cost:
                continue
            rivals = [(row, other) for other in options_by_row[row]
                      if other != col and cost[row, other] - pair.cost < config.ambiguity_margin
                      and (other not in owners or cost[row, other] <= cost[owners[other], other] + 0.10)]
            rivals.extend((other, col) for other in options_by_col[col]
                          if other != row and cost[other, col] - pair.cost < config.ambiguity_margin
                          and (other not in claimed or cost[other, col] <= cost[other, claimed[other]] + 0.10)
                          and not self._same_panel_view(pair, pairs[other, col]))
            if rivals:
                if not self._confirm_ambiguous_pair(row, col, rivals, views, tracks, cost):
                    deferred.add(row)
                    result.events.append(dict(type="ambiguous", local_id=views[row].observation.local_id,
                                              track=tracks[col].key))
                    continue
                result.events.append(dict(type="label_image_confirmation", local_id=views[row].observation.local_id,
                                          track=tracks[col].key))
            matches[row] = tracks[col]
            diagnostics[row, col]["selected"] = True
        return matches, deferred

    def _confirm_ambiguous_pair(self, row, col, rivals, views, tracks, cost):
        # Only the preselected assignment is eligible. Repeated
        # detector labels and actual image features must independently favour
        # this pair over every row or column competing for the same identity.
        view, track = views[row], tracks[col]
        name = view.observation.label
        if (track.global_id is None or view.observation.confidence < 0.45
                or not name or track.labels[name] < 2):
            return False
        prior = track.labels[name] / sum(track.labels.values())
        similarity = _revisit_similarity(track, view.feature)
        if prior < 0.50 or similarity is None or similarity < 0.86:
            return False
        for rival_row, rival_col in rivals:
            rival_cost = cost[rival_row, rival_col]
            if rival_cost >= self.config.max_cost or rival_cost < cost[row, col] - self.config.ambiguity_margin:
                return False
            other, candidate = views[rival_row], tracks[rival_col]
            other_prior = candidate.labels[other.observation.label] / max(sum(candidate.labels.values()), 1)
            other_similarity = _revisit_similarity(candidate, other.feature)
            if (other_similarity is None or prior - other_prior < 0.25
                    or similarity - other_similarity < 0.035):
                return False
        return True

    @staticmethod
    def _same_panel_view(first, second):
        # Two slices of an established planar surface can both explain its
        # pose. Select the stronger observation without starting a second ID.
        return (first.panel_offset is not None and second.panel_offset is not None
                and np.linalg.norm(first.panel_offset - second.panel_offset) <= 0.032)

    def _state(self, track, state, result):
        if track.state != state:
            result.events.append(dict(type="state", track=track.key, previous=track.state, state=state))
            track.state = state
            result.changed_tracks.add(track.local_track_id)

    def review_published_boxes(self, frame, result):
        if not self.config.review_large_boxes:
            return
        for track in self.tracks.values():
            if track.global_id is None or track.state == "absent":
                continue
            reason = track.box_review_reason
            if not large_box(track.box):
                track.box_review_votes = 0
                new_reason = None
            else:
                suspect = weak_box_support(track.box, track.xyz)
                if suspect is None and reason is None:
                    track.box_review_votes = 0
                    continue
                if suspect is not None and reason is not None:
                    track.box_review_votes = 0
                    continue
                clear = large_clear_volume(track.box, frame)
                if clear is None:
                    continue
                new_reason = reason
                if reason is None:
                    track.box_review_votes = track.box_review_votes + 1 if clear else 0
                    if track.box_review_votes >= 3:
                        new_reason = suspect
                elif suspect is None and not clear and track.last_seen_ns == frame.stamp_ns:
                    track.box_review_votes -= 1
                    if track.box_review_votes <= -3:
                        new_reason = None
                else:
                    track.box_review_votes = 0
            if reason != new_reason:
                track.box_review_reason = new_reason
                track.box_review_votes = 0
                result.changed_tracks.add(track.local_track_id)
                result.events.append(dict(type="box_review", track=track.key,
                                          evidence=new_reason or "geometry_reconfirmed"))

    def _needs_revisit(self, track, stamp):
        return (self.config.check_replacement and bool(track.features) and track.global_id is not None
                and (track.resume_pending or (track.left_view and stamp - track.last_seen_ns >= 750_000_000)))

    def _reconciliation_tracks(self, tracks, views, projections, stamp):
        revisits = [track for track in tracks if self._needs_revisit(track, stamp)]
        if not revisits or not views:
            return tracks
        # Reconciliation can redirect an unmatched fragment or combine whole
        # tracks. A similarly sized detection covering the old projected
        # surface can compete for the identity, even when LAP deferred it.
        lower = np.stack([view.surface.lower for view in views]) - 0.16
        upper = np.stack([view.surface.upper for view in views]) + 0.16
        spans = np.array([np.linalg.norm(view.observation.box.size) for view in views])
        masks = [view.cell_support if view.observation.mask_cells is None else view.observation.mask_cells
                 for view in views]
        blocked = set()
        for track in revisits:
            nearby = ((lower <= track.surface.upper) & (upper >= track.surface.lower)).all(axis=1)
            span = np.linalg.norm(track.box.size)
            nearby &= (spans >= 0.50 * span) & (spans <= 1.8 * span)
            cells = projections[track.local_track_id].cells
            if (track.replacement is not None or (len(cells) and any(
                    masks[row][cells].mean() >= 0.40 and _appearance_evidence(track, views[row]) != "agree"
                    for row in np.flatnonzero(nearby)))):
                blocked.add(track.local_track_id)
        return [track for track in tracks if track.local_track_id not in blocked]

    def _check_revisit(self, track, view, projection, frame, result):
        stamp = frame.stamp_ns
        support_conflict = _support_reveals_replacement(track, view, projection, frame)
        if not support_conflict and not self._needs_revisit(track, stamp):
            return False
        evidence = "conflict" if support_conflict else _replacement_evidence(track, view, projection)
        candidate = track.replacement
        if evidence == "agree":
            return False
        if evidence == "conflict":
            # An isolated low-similarity return never retires an instance.
            # Keep both the old geometry and its feature bank untouched while
            # accumulating a separate, spatially and visually coherent track.
            if (candidate is None
                    or np.linalg.norm(candidate.last_view.observation.box.center - view.observation.box.center)
                    > max(0.05, 0.25 * np.linalg.norm(view.observation.box.size))
                    or (_revisit_similarity(candidate, view.feature) or 0.0) < 0.85):
                candidate = self._new_track(view, stamp, result, provisional=True)
                track.replacement = candidate
            else:
                if candidate.hits < 2:
                    self._held_candidates.add(candidate.local_track_id)
                self._integrate(candidate, view, frame, result)
            track.revisit_wait_ns = stamp
            result.assignments[view.observation.local_id] = candidate.key
            if candidate.global_id is not None:
                self.tracks[candidate.local_track_id] = candidate
                track.replacement = None
                track.presence = dict(evidence="replaced", successor=candidate.key)
                self._state(track, "absent", result)
                result.events.append(dict(type="replaced", track=track.key, successor=candidate.key))
                return True
        else:
            if track.revisit_wait_ns is None:
                track.revisit_wait_ns = stamp
            elif (evidence == "missing"
                  and (stamp - track.revisit_wait_ns) * 1e-9 > self.config.absence_reset_s):
                return False
        presence = dict(evidence="revisit_pending", reason="exposed_support" if support_conflict else evidence)
        if track.presence != presence:
            track.presence = presence
            result.changed_tracks.add(track.local_track_id)
        self._state(track, "unknown", result)
        return True

    def _new_track(self, view, stamp, result, *, provisional=False):
        obs = view.observation
        track = Track(self._next_track_id, obs.box, view.surface, stamp, stamp, view, last_fusion_ns=stamp)
        track.geometry_views.append(view)
        self._next_track_id += 1
        track.labels[obs.label] += 1
        _remember_feature(track, view, stamp)
        if not provisional:
            self.tracks[track.local_track_id] = track
        result.events.append(dict(type="candidate", track=track.key, local_id=obs.local_id))
        return track

    def _remember_presence(self, track, observation, frame, *, moved=False):
        if not self.config.check_thin_removal:
            return
        shape = track.box.size
        if track.support is not None or shape[2] > min(0.09, 0.48 * max(shape[:2])):
            track.thin_reference = None
            return
        previous = None if moved else track.thin_reference
        track.thin_reference = remember_thin_observation(previous, observation, frame)

    def _promote(self, track, stamp, result):
        if (track.global_id is not None or track.hits < self.config.confirm_hits
                or (stamp - track.first_seen_ns) * 1e-9 < self.config.confirm_span_s
                or track.local_track_id in self._held_candidates):
            return
        candidate = track.key
        track.global_id = self._next_global_id
        self._next_global_id += 1
        track.state = "present"
        representative = _representative(track.geometry_views)
        self._seed_surface(track, representative)
        track.geometry_views.clear()
        track.last_fusion_ns = stamp
        result.changed_tracks.add(track.local_track_id)
        result.events.append(dict(type="confirmed", track=track.key, candidate=candidate))

    def _seed_surface(self, track, view):
        obs = view.observation.box
        box = _fit_box(view.surface, obs.yaw, obs.partial)
        keep = _box_support(view.surface.xyz, box, np.maximum(0.012, 0.025 * box.size))
        track.surface = _subset(view.surface, keep) if np.any(~keep) and keep.sum() >= 4 else view.surface
        track.anchor = box
        track.box = box
        major = int(np.argmax(box.size))
        oblique = end_on_axes(box, view.observer)[major]
        slender = box.size[major] >= 1.35 * np.sort(box.size)[-2]
        track.foreshortened_axis = axes(box.yaw)[:, major] if oblique and slender else None
        track.support = support_footprint(track.surface.xyz, track.surface.colors, box)
        track.recent_support = None
        track.geometry_revision += 1
        track.box_fitted_revision = track.geometry_revision
        track.recent_geometry = view
        track.free_cells.clear()

    def _store_support(self, track, merged):
        track.surface, track.box, track.support = merged
        track.anchor = track.box
        track.recent_support = None
        track.thin_reference = None
        track.foreshortened_axis = None
        track.free_cells.clear()
        track.geometry_revision += 1

    def _extend_clipped_support(self, track, view, frame):
        config = self.config
        footprint, current = track.support, view.surface
        patch = measured_support_patch(footprint, track.surface, current, config.voxel_m)
        if patch is None or not len(patch[0]):
            return False
        rows, gap = patch
        prior = track.recent_support
        stamp = frame.stamp_ns
        track.recent_support = stamp, current.xyz[rows]
        if prior is None or stamp - prior[0] > 2_000_000_000:
            return False
        new = rows[gap >= max(0.018, 0.85 * config.voxel_m)]
        repeated = cKDTree(prior[1]).query(current.xyz[new], distance_upper_bound=max(0.032, 1.4 * config.voxel_m))[0]
        new = new[np.isfinite(repeated)]
        if len(new) < 8:
            return False
        cells = np.floor(current.xyz[new, :2] / max(0.038, 1.5 * config.voxel_m))
        if len(np.unique(cells, axis=0)) < 4:
            return False

        free = _free_space(track.surface, current, frame)
        if len(free) and support_cleared(track.xyz, track.surface.measured, free, np.ones(len(free), dtype=bool), footprint):
            track.recent_support = None
            return False
        admit = np.zeros(len(current.xyz), dtype=bool)
        admit[new] = True
        merged = _merge_surface(track.surface, current, admit, config)
        if merged is track.surface:
            return False
        box = track.box
        fitted = _fit_box(merged, box.yaw, box.partial)
        low, high = np.quantile(current.xyz[new, :2], (0.02, 0.98), axis=0)
        bounds = np.array((np.minimum(footprint.bounds[0], low), np.maximum(footprint.bounds[1], high)))
        track.surface = merged
        track.anchor = track.box = union_extent(box, fitted, partial=box.partial)
        track.support = replace(footprint, bounds=bounds)
        track.geometry_revision += 1
        return True

    def _refit_heading(self, track, stamp, *, changed_extent=False):
        if track.box.partial or (not changed_extent and track.box_fitted_revision == track.geometry_revision):
            return False
        if (not changed_extent and track.last_box_refit_ns is not None
                and stamp - track.last_box_refit_ns < self.config.box_refit_interval_s * 1e9):
            return False
        track.last_box_refit_ns = stamp
        track.box_fitted_revision = track.geometry_revision
        yaw = footprint_yaw(track.xyz, track.box, self.config.voxel_m)
        if yaw is None or not covers_extent(track.anchor, track.xyz, 0.82):
            return False
        track.anchor = track.box = _fit_box(track.surface, yaw, track.box.partial)
        track.support = support_footprint(track.xyz, track.colors, track.box)
        track.geometry_revision += 1
        track.box_fitted_revision = track.geometry_revision
        return True

    def _prune_surface(self, track, view, frame):
        base, current, anchor = track.surface, view.surface, track.anchor
        removed = np.empty(0, dtype=np.intp)
        if not self.config.prune_free_space or not _clear_view(view):
            track.free_cells.clear()
            return base, None
        free = _free_space(base, current, frame, measured_only=False)
        edges = self._verify_foreshortened_extent(track, view, frame)
        free_rows = set(free)
        free = np.union1d(free, edges)
        if len(free):
            measured = current.xyz[current.measured]
            core = base.tree.query(measured, distance_upper_bound=0.055)[0]
            if np.mean(np.isfinite(core)) < 0.74:
                free = free[:0]
            protected = end_on_axes(anchor, frame.T_map_camera[:3, 3])
            if protected.any() and len(free):
                rotation = axes(anchor.yaw)[:, protected]
                low, high = np.quantile((measured - anchor.center) @ rotation, (0.02, 0.98), axis=0)
                ends = (base.xyz[free] - anchor.center) @ rotation
                guard = ((ends < low - 0.015) | (ends > high + 0.015)).any(axis=1)
                free = free[~guard]
            keys = [tuple(cell) for cell in np.floor(base.xyz[free] / self.config.voxel_m).astype(np.int32)]
            confirmed = {key: track.free_cells.get(key, 0) + 1 for key in keys}
            removed = np.asarray([row for key, row in zip(keys, free)
                                  if confirmed[key] >= (2 if row in free_rows else 3)], dtype=np.intp)
            track.free_cells = confirmed
        else:
            track.free_cells.clear()
        # Depth must repeatedly clear the same voxels while the visible core
        # still matches. Preserve the existing model through larger disagreements.
        if max(3, 0.01 * len(base.xyz)) <= len(removed) <= 0.27 * len(base.xyz):
            keep = np.ones(len(base.xyz), dtype=bool)
            keep[removed] = False
            return _subset(base, keep), base.xyz[removed]
        return base, None

    def _verify_foreshortened_extent(self, track, view, frame):
        """Review uncertain compact edges once a broadside view becomes available."""
        axis = track.foreshortened_axis
        current, base = view.surface, track.surface
        mask = view.observation.mask_cells
        empty = np.empty(0, dtype=np.intp)
        if axis is None or track.has_established_extent or mask is None or current.measured.mean() < 0.74:
            return empty
        ray = track.box.center - view.observer
        if abs(ray @ axis) >= 0.78 * np.linalg.norm(ray):
            return empty
        observed = (current.measured_xyz - track.box.center) @ axis
        known = (base.xyz - track.box.center) @ axis
        lo, hi = np.quantile(observed, (0.02, 0.98))
        known_lo, known_hi = np.quantile(known, (0.02, 0.98))
        margin = max(0.017, 0.75 * self.config.voxel_m)
        if lo <= known_lo + margin and hi >= known_hi - margin:
            track.foreshortened_axis = None
            return empty
        outside = (known < lo - margin) | (known > hi + margin)
        visible = _visible_outside_mask(base, view, frame)
        rows = visible[outside[visible]]
        close = current.tree.query(base.xyz[rows], distance_upper_bound=max(0.032, 1.4 * self.config.voxel_m))[0]
        return rows[~np.isfinite(close)]

    def _correct_panel_pose(self, track, view, previous):
        """Adjust the depth of a planar model once two views support the shift."""
        match = panel_alignment(track.surface, track.anchor, view.surface, view.observation.box)
        if match is None or np.linalg.norm(match[0]) < 0.024:
            return False
        prior = panel_alignment(track.surface, track.anchor, previous.surface, previous.observation.box)
        if prior is None or np.linalg.norm(prior[0] - match[0]) > 0.034 or prior[0] @ match[0] <= 0:
            return False
        offset = (match[0] + prior[0]) / 2
        track.surface = _translated(track.surface, offset)
        track.box = replace(track.box, center=track.box.center + offset)
        track.anchor = replace(track.anchor, center=track.anchor.center + offset)
        track.free_cells.clear()
        track.geometry_revision += 1
        return True

    def _recover_compact_pose(self, track, view, previous, frame):
        """Repair a stale nearby pose after the object is seen resting again."""
        old, current = track.surface, view.surface
        box, prior = view.observation.box, previous.observation.box
        anchor = track.anchor
        if (box.partial or prior.partial or anchor.size[2] < 0.11 or box.size[2] < 0.11
                or anchor.size.max() > 0.55 or current.measured.mean() < 0.52
                or _different_surface_color(old, current)
                or np.linalg.norm(box.center - prior.center) > 0.044):
            return False
        offset = box.center - anchor.center
        if not 0.058 <= np.linalg.norm(offset) <= min(0.31, 0.87 * np.linalg.norm(anchor.size)):
            return False
        a, b = np.sort(anchor.size), np.sort(box.size)
        if np.min((np.minimum(a, b) + 0.025) / (np.maximum(a, b) + 0.025)) < 0.55:
            return False
        repeat = previous.surface.tree.query(current.xyz, distance_upper_bound=0.048)[0]
        if np.mean(np.isfinite(repeat)) < 0.72:
            return False

        forward = old.tree.query(current.xyz - offset, distance_upper_bound=0.058)[0]
        reverse = current.tree.query(old.xyz + offset, distance_upper_bound=0.058)[0]
        overlap = min(np.mean(np.isfinite(forward)), np.mean(np.isfinite(reverse)))
        if overlap < 0.67:
            return False
        unshifted = old.tree.query(current.xyz, distance_upper_bound=0.058)[0]
        if (overlap - np.mean(np.isfinite(unshifted)) < 0.21
                or len(_free_space(old, current, frame)) < max(12, 0.19 * len(old.xyz))):
            return False
        # The departed surface has direct clearance evidence. Seed from the
        # consistent new view so the former pose leaves no points in the map.
        self._seed_surface(track, view)
        track.combined_span = None
        track.settling_geometry = False
        track.geometry_views.clear()
        return True

    def _fuse_surface(self, track, view, frame):
        config = self.config
        anchor = track.anchor
        observed = view.observation.box
        if anchor is None:
            return
        if observed.partial and track.support is not None and not anchor.partial:
            track.free_cells.clear()
            if self._extend_clipped_support(track, view, frame):
                return "support_extended"
            return
        previous = track.recent_geometry
        track.recent_geometry = view
        if previous is not None:
            if self._correct_panel_pose(track, view, previous):
                return "panel_pose_corrected"
            if self._recover_compact_pose(track, view, previous, frame):
                return "object_pose_recovered"
        if track.settling_geometry:
            if self._settle_surface(track, view, frame) or not track.has_established_extent:
                # Keep two distinct poses out of the same surface while the
                # object is being put down and the reference is settling.
                return
        if track.support is not None and previous is not None:
            support = view.support
            if (compatible_support(track.support, support) and compatible_support(previous.support, support)
                    and np.any(support.spans > track.support.spans + 0.045)
                    and np.all(previous.support.spans >= 0.78 * support.spans)):
                merged = _combine_support_surfaces(track, view.surface, view.observation.box, support, config)
                if merged is not None:
                    self._store_support(track, merged)
                    return
        padding = np.minimum(0.16, config.fusion_margin_m + config.fusion_margin_fraction * anchor.size)
        current = view.surface
        if (anchor.size.max() < 0.50 and 0.12 <= anchor.size[2] <= 0.42
                and not observed.partial and observed.size[2] >= 0.74 * anchor.size[2]
                and abs(observed.center[2] - anchor.center[2]) >= 0.060):
            return
        admit = _box_support(current.xyz, anchor, padding)

        # Two matching full views can replace a partially visible reference.
        # Require the new views to explain the old surface before releasing its envelope.
        if anchor.partial and previous is not None and not (view.observation.box.partial or previous.observation.box.partial):
            dist = previous.surface.tree.query(current.xyz, distance_upper_bound=0.045)[0]
            if (np.mean(np.isfinite(dist)) >= 0.60 and covers_extent(anchor, current.xyz, 0.74)
                    and not shortens_end_on_axis(anchor, current.xyz, frame.T_map_camera[:3, 3])):
                old = current.tree.query(track.surface.xyz, distance_upper_bound=0.065)[0]
                if np.mean(np.isfinite(old)) >= 0.62:
                    self._seed_surface(track, _representative([previous, view]))
                    self._refit_heading(track, frame.stamp_ns, changed_extent=True)
                    return "complete_view"

        growth = None
        if previous is not None and np.count_nonzero(~admit & current.measured) >= 10:
            extra_margin = np.minimum(padding, 0.060)
            growth = _extends_shape(track, view, extra_margin)
            if growth is not None:
                reference = previous.surface.measured_tree if observed.partial and not anchor.partial else previous.surface.tree
                repeated = reference.query(current.xyz[growth], distance_upper_bound=0.050)[0]
                growth[growth] = np.isfinite(repeated)
                if np.count_nonzero(growth) >= 8:
                    admit |= growth
                else:
                    growth = None
        if previous is None or admit.mean() < 0.50:
            track.free_cells.clear()
            return
        if observed.partial and not anchor.partial:
            # A clipped view can extend a known body with repeated measured
            # points. Its overlapping fragment cannot change the existing shape.
            track.free_cells.clear()
            if growth is None:
                return
            base, cleared, admit = track.surface, None, growth
        else:
            base, cleared = self._prune_surface(track, view, frame)
            keep_radius = max(0.026, 1.40 * config.voxel_m)
            repeat = previous.surface.tree.query(current.xyz[admit], distance_upper_bound=keep_radius)[0]
            admit[admit] = np.isfinite(repeat)
            if growth is not None:
                admit |= growth
        surface = _merge_surface(base, current, admit, config)
        if surface is not track.surface:
            track.surface = surface
            partial = anchor.partial if growth is None else anchor.partial and observed.partial
            fitted = _fit_box(surface, anchor.yaw, partial)
            extent_changed = growth is not None or cleared is not None
            if extent_changed or track.has_established_extent:
                track.box = union_extent(anchor, fitted, partial=partial, cleared=cleared)
            else:
                track.box = fitted
            if extent_changed:
                track.anchor = track.box
                track.support = support_footprint(track.xyz, track.colors, track.box)
            if cleared is not None:
                track.recent_support = None
            track.geometry_revision += 1
            turned = not observed.partial and self._refit_heading(track, frame.stamp_ns, changed_extent=growth is not None)
            if growth is not None:
                return "extent_expanded"
            if cleared is not None:
                return "surface_pruned"
            if turned:
                return "box_reoriented"
        elif not observed.partial and self._refit_heading(track, frame.stamp_ns):
            return "box_reoriented"

    def _settle_surface(self, track, view, frame):
        """Rebuild the reference once complete views agree after a movement."""
        prior = track.geometry_views
        obs = view.observation.box
        anchor = track.anchor
        anchor_span = np.linalg.norm(anchor.size)
        span = np.linalg.norm(obs.size)
        if (obs.partial or np.linalg.norm(obs.center - anchor.center) > max(0.13, 0.55 * anchor_span)
                or not 0.55 * anchor_span <= span <= 1.65 * anchor_span):
            prior.clear()
            return False
        if prior:
            previous = prior[-1].surface
            current = view.surface
            forward = previous.tree.query(current.xyz, distance_upper_bound=0.044)[0]
            reverse = current.tree.query(previous.xyz, distance_upper_bound=0.044)[0]
            if min(np.mean(np.isfinite(forward)), np.mean(np.isfinite(reverse))) < 0.70:
                prior.clear()
        prior.append(view)
        if len(prior) < 3:
            return False
        if ((track.has_established_extent and not covers_extent(anchor, view.surface.xyz, 0.75))
                or shortens_end_on_axis(anchor, view.surface.xyz, frame.T_map_camera[:3, 3])):
            prior.clear()
            track.settling_geometry = False
            return False
        self._seed_surface(track, _representative(prior))
        self._refit_heading(track, frame.stamp_ns, changed_extent=True)
        prior.clear()
        track.settling_geometry = False
        return True

    def _transport_shape(self, track, view, frame):
        """Carry the mapped shape to a confirmed new pose when it fits there."""
        anchor = track.anchor
        observed = view.observation.box
        if anchor is None or (anchor.size.max() < 0.48 and track.combined_span is None and not observed.partial):
            return False
        old, current = track.surface, view.surface
        offset = observed.center - anchor.center
        radius = min(self.config.surface_distance_m, 0.050)
        distances = old.tree.query(current.xyz - offset, distance_upper_bound=radius)[0]
        if np.mean(np.isfinite(distances)) < 0.78:
            return False
        reverse = current.tree.query(old.xyz + offset, distance_upper_bound=radius)[0]
        if np.mean(np.isfinite(reverse)) >= 0.90 and covers_extent(anchor, current.xyz - offset, 0.80):
            return False
        previous = _translated(old, offset)
        keep = np.ones(len(previous.xyz), dtype=bool)
        keep[_free_space(previous, current, frame)] = False
        if keep.mean() < 0.70:
            return False
        track.surface = _merge_surface(current, previous, keep, self.config)
        track.anchor = track.box = replace(anchor, center=anchor.center + offset)
        track.support = support_footprint(track.xyz, track.colors, track.box)
        track.recent_geometry = view
        track.recent_support = None
        track.free_cells.clear()
        track.geometry_revision += 1
        if not observed.partial:
            self._refit_heading(track, frame.stamp_ns)
        return True

    def _integrate(self, track, view, frame, result, *, moved=False, hold_geometry=False):
        stamp = frame.stamp_ns
        obs = view.observation
        if moved:
            distance = float(np.linalg.norm(obs.box.center - track.box.center))
            result.events.append(dict(type="moved", track=track.key, displacement_m=round(distance, 4)))
            carried = self._transport_shape(track, view, frame)
            if not carried:
                self._seed_surface(track, view)
                track.combined_span = None
            track.settling_geometry = True
            track.geometry_views.clear()
            track.last_fusion_ns = stamp
            track.last_motion_ns = stamp
        elif track.global_id is None:
            track.geometry_views.append(view)
            del track.geometry_views[:-5]
        elif (not hold_geometry and not self._recent_motion(track, stamp)
              and stamp - track.last_fusion_ns >= 180_000_000):
            change = self._fuse_surface(track, view, frame)
            if change is not None:
                result.events.append(dict(type=change, track=track.key, local_id=obs.local_id))
            track.last_fusion_ns = stamp
        elif hold_geometry:
            track.free_cells.clear()
        track.hits += 1
        track.labels[obs.label] += 1
        track.last_seen_ns = stamp
        track.last_view = view
        track.left_view = False
        track.resume_pending = False
        track.revisit_wait_ns = None
        track.replacement = None
        self._reset_negative_presence(track)
        track.pending_move = None
        track.presence = {"evidence": "matched"}
        _remember_feature(track, view, stamp)
        if track.global_id is not None:
            self._state(track, "moving" if moved else "present", result)
        self._promote(track, stamp, result)
        self._remember_presence(track, obs, frame, moved=moved)
        if track.global_id is not None:
            result.changed_tracks.add(track.local_track_id)

    @staticmethod
    def _reset_negative_presence(track):
        track.negative_hits = 0
        track.first_negative_ns = track.last_negative_ns = None

    def _expire_negative_presence(self, track, stamp):
        window = self.config.removal_evidence_window_s
        if window is None:
            reference, window = track.last_negative_ns, self.config.absence_reset_s
        else:
            reference = track.first_negative_ns
        if reference is not None and (stamp - reference) * 1e-9 > window:
            self._reset_negative_presence(track)

    def _negative_presence(self, track, stamp):
        config = self.config
        self._expire_negative_presence(track, stamp)
        if track.last_negative_ns is None or (stamp - track.last_negative_ns) * 1e-9 >= config.absence_interval_s:
            if track.negative_hits == 0:
                track.first_negative_ns = stamp
            track.negative_hits += 1
            track.last_negative_ns = stamp
        return "absent" if track.negative_hits >= config.absence_checks else "unknown"

    def _presence(self, track, projected, frame, result, thin_evidence=None):
        config = self.config
        if track.state == "absent":
            return
        if thin_evidence is not None:
            state = self._negative_presence(track, frame.stamp_ns)
            track.presence = dict(thin_evidence, absence_checks=track.negative_hits)
            if state == "absent":
                result.events.append(dict(type="removed", track=track.key, **thin_evidence))
            self._state(track, state, result)
            return
        if not len(projected.pixels):
            track.left_view = True
            track.presence = {"evidence": "out_of_view"}
            self._reset_negative_presence(track)
            self._state(track, "out_of_view", result)
            return
        observed = frame.raw_depth.flat[projected.pixels]
        delta = observed - projected.depth
        tolerance = 0.07 + 0.018 * projected.depth
        valid = np.isfinite(observed) & (observed > 0.10)
        person = (np.zeros(len(observed), dtype=bool) if frame.person_mask is None
                  else frame.person_mask.flat[projected.pixels].astype(bool))
        near = valid & (delta < -tolerance)
        backed = valid & projected.measured & ~person
        same = backed & (np.abs(delta) <= tolerance)
        far = backed & (delta > tolerance + 0.025)
        count = int(np.count_nonzero(backed))
        n_far, n_near, n_same = map(np.count_nonzero, (far, near, same))
        occlusion = n_near / max(1, int(np.count_nonzero(valid)))
        verified = (count >= config.min_depth_samples and
                    len(np.unique(projected.cells[far])) >= 2 and
                    n_far / count >= config.absence_fraction and occlusion < 0.25)
        partial_clearance = False
        if verified:
            if track.support is not None:
                verified = support_cleared(track.xyz, track.surface.measured, projected.rows, far, track.support)
            else:
                verified = body_cleared(track.xyz, track.surface.measured, projected.rows[far], track.box)
                partial_clearance = not verified
        support_evidence = None
        if (not verified and track.support is None and not track.box.partial
                and count >= 14 and n_far >= 0.25 * count and occlusion < 0.15):
            support_evidence = exposed_support_clearance(projected.pixels, projected.depth, projected.cells,
                                                         backed, track.xyz[projected.rows, 2], frame)
        if support_evidence is not None:
            state = self._negative_presence(track, frame.stamp_ns)
            track.presence = dict(support_evidence, absence_checks=track.negative_hits)
            if state == "absent":
                result.events.append(dict(type="removed", track=track.key, **support_evidence))
            self._state(track, state, result)
            return
        repaired_clear = 0
        if (not verified and track.support is None and not track.box.partial
                and np.count_nonzero(projected.measured) < config.min_depth_samples):
            rows = repaired_surface_clearance(projected.pixels, projected.depth, frame)
            if (len(rows) >= max(config.min_depth_samples, 0.72 * len(observed))
                    and len(np.unique(projected.cells[rows])) >= 3
                    and body_cleared(track.xyz, np.ones(len(track.xyz), dtype=bool), projected.rows[rows], track.box)):
                repaired_clear = len(rows)
        stamp = frame.stamp_ns
        if verified or repaired_clear:
            state = self._negative_presence(track, stamp)
            evidence = "repaired_surface_cleared" if repaired_clear else "visible_behind"
        elif partial_clearance:
            self._reset_negative_presence(track)
            state, evidence = "unknown", "partial_clearance"
        elif occlusion >= 0.38 or np.mean(person) >= 0.45:
            self._reset_negative_presence(track)
            state, evidence = "occluded", "nearer_surface"
        elif n_same >= config.min_depth_samples and n_same / max(count, 1) >= 0.60:
            self._reset_negative_presence(track)
            state, evidence = "unknown", "surface_depth_agrees"
        else:
            self._expire_negative_presence(track, stamp)
            state, evidence = "unknown", "insufficient_depth"
        track.presence = dict(evidence=evidence, projected=len(observed), valid=count, farther=int(n_far),
                              nearer=int(n_near), same=int(n_same), absence_checks=track.negative_hits)
        if repaired_clear:
            track.presence["repaired_clearance"] = repaired_clear
            if state == "absent":
                result.events.append(dict(type="removed", track=track.key, **track.presence))
        self._state(track, state, result)

    def _recent_motion(self, track, stamp):
        return (track.last_motion_ns is not None and
                (stamp - track.last_motion_ns) * 1e-9 <= self.config.move_max_gap_s)

    def _translation(self, previous, view, minimum):
        config = self.config
        old, new = previous.observation.box, view.observation.box
        if old.partial or new.partial:
            return None
        offset = new.center - old.center
        displacement = float(np.linalg.norm(offset))
        if not minimum <= displacement <= config.move_max_m:
            return None
        extent = np.maximum(np.sort(old.size), np.sort(new.size))
        if np.mean(np.abs(np.sort(old.size) - np.sort(new.size)) / np.maximum(extent, 0.06)) > 0.25:
            return None
        radius = min(config.surface_distance_m, 0.055)
        forward = previous.surface.tree.query(view.surface.xyz - offset, distance_upper_bound=radius)[0]
        reverse = view.surface.tree.query(previous.surface.xyz + offset, distance_upper_bound=radius)[0]
        support = min(float(np.mean(np.isfinite(forward))), float(np.mean(np.isfinite(reverse))))
        return (offset, support - 0.08 * displacement) if support >= 0.70 else None

    def _match_motion(self, track, view, frame, result):
        stamp = frame.stamp_ns
        moved = hold = False
        step = None
        if (track.global_id is not None and self.config.move_max_m > 0 and
                (stamp - track.last_seen_ns) * 1e-9 <= self.config.move_max_gap_s):
            previous = track.last_view
            active = self._recent_motion(track, stamp)
            size = float(np.linalg.norm(previous.observation.box.size))
            minimum = max(0.035 if active else 0.045, min(0.18, size * 0.18))
            proposed = self._translation(previous, view, minimum)
            if proposed is not None:
                step, support = proposed
                # A shifted surface should agree substantially better after
                # translation than at the previous pose.
                unshifted = previous.surface.tree.query(view.surface.xyz, distance_upper_bound=0.035)[0]
                if support - np.mean(np.isfinite(unshifted)) > 0.17:
                    old_step = track.motion_step
                    coherent = old_step is not None and float(old_step @ step) > 0.2 * np.linalg.norm(old_step) * np.linalg.norm(step)
                    moved, hold = active or coherent, True
                else:
                    step = None
            if active and not moved and np.linalg.norm(view.observation.box.center - track.box.center) > minimum:
                hold = True
        self._integrate(track, view, frame, result, moved=moved, hold_geometry=hold)
        track.motion_step = step

    def _move_score(self, track, view, stamp):
        previous, last_stamp = track.pending_move or (track.last_view, track.last_seen_ns)
        if (stamp - last_stamp) * 1e-9 > self.config.move_max_gap_s:
            return None
        if self._needs_revisit(track, stamp) and _appearance_evidence(track, view) != "agree":
            return None
        recent = self._recent_motion(track, stamp)
        if track.pending_move:
            minimum = 0.0
        elif recent or track.motion_step is not None:
            minimum = 0.045
        else:
            minimum = 0.11
        proposed = self._translation(previous, view, minimum)
        if proposed is not None and track.motion_step is not None and not recent:
            step = proposed[0]
            if float(track.motion_step @ step) <= 0.20 * np.linalg.norm(track.motion_step) * np.linalg.norm(step):
                return None
        return None if proposed is None else proposed[1]

    def _moves(self, views, tracks, matches, deferred, frame, result):
        if self.config.move_max_m <= 0:
            return set()
        taken = {track.local_track_id for track in matches.values()}
        choices = []
        for row, view in enumerate(views):
            if row in matches or row in deferred:
                continue
            for track in tracks:
                if (track.local_track_id in taken or track.global_id is None or track.state == "absent" or
                        not (track.pending_move or track.motion_step is not None or
                             self._recent_motion(track, frame.stamp_ns) or
                             track.presence.get("evidence") == "visible_behind")):
                    continue
                score = self._move_score(track, view, frame.stamp_ns)
                if score is not None:
                    choices.append((score, row, track))
        retained = set()
        for score, row, track in sorted(choices, key=lambda item: item[0], reverse=True):
            if row in retained or track.local_track_id in taken:
                continue
            if any((other_row == row or other_track is track) and other_score >= score - 0.065
                   for other_score, other_row, other_track in choices
                   if (other_row, other_track.local_track_id) != (row, track.local_track_id)):
                continue
            stamp = frame.stamp_ns
            taken.add(track.local_track_id)
            retained.add(row)
            if track.pending_move is not None or track.motion_step is not None or self._recent_motion(track, stamp):
                self._integrate(track, views[row], frame, result, moved=True)
                result.assignments[views[row].observation.local_id] = track.key
                track.motion_step = None
            else:
                track.pending_move = (views[row], stamp)
                self._state(track, "moving", result)
                result.events.append(dict(type="possible_move", track=track.key,
                                          local_id=views[row].observation.local_id))
        return retained

    def _combine_tracks(self, keeper, retired, result, *, adopt_view=False, faces=False):
        if (keeper is retired or self.tracks.get(keeper.local_track_id) is not keeper
                or self.tracks.get(retired.local_track_id) is not retired):
            return
        merged_support = _combine_support_surfaces(keeper, retired.surface, retired.box, retired.support, self.config)
        keep_complete_support = keeper.support is not None and not keeper.box.partial and retired.box.partial
        assembled = None
        if faces and merged_support is None and not keep_complete_support:
            assembled = _combine_faces(keeper, retired, self.config)
        if (adopt_view and merged_support is None and assembled is None
                and not retired.box.partial and retired.anchor is not None
                and (not keeper.has_established_extent or covers_extent(keeper.anchor, retired.xyz, 0.75))):
            keeper.surface = retired.surface
            keeper.box = retired.box
            keeper.anchor = retired.anchor
            keeper.last_view = retired.last_view
            keeper.recent_geometry = retired.recent_geometry
            keeper.recent_support = None
            keeper.foreshortened_axis = retired.foreshortened_axis
            keeper.geometry_revision += 1
            keeper.free_cells.clear()
            keeper.thin_reference = retired.thin_reference
            keeper.support = retired.support
        if merged_support is not None:
            self._store_support(keeper, merged_support)
            keeper.settling_geometry = False
            keeper.last_fusion_ns = max(keeper.last_fusion_ns, retired.last_fusion_ns)
        elif assembled is not None:
            keeper.surface, keeper.box, keeper.combined_span = assembled
            keeper.anchor = keeper.box
            keeper.recent_support = None
            keeper.foreshortened_axis = None
            keeper.support = support_footprint(keeper.xyz, keeper.colors, keeper.box)
            keeper.geometry_revision += 1
            self._refit_heading(keeper, max(keeper.last_seen_ns, retired.last_seen_ns), changed_extent=True)
            keeper.free_cells.clear()
            keeper.settling_geometry = False
            keeper.last_fusion_ns = max(keeper.last_fusion_ns, retired.last_fusion_ns)
        if retired.global_id is not None:
            for alias, primary in self.aliases.items():
                if primary == retired.key:
                    self.aliases[alias] = keeper.key
            self.aliases[retired.key] = keeper.key
            if np.linalg.norm(retired.box.size) >= 0.72 * np.linalg.norm(keeper.box.size):
                _merge_features(keeper, retired)
                keeper.reference_revision += 1
        del self.tracks[retired.local_track_id]
        result.changed_tracks.update((keeper.local_track_id, retired.local_track_id))
        result.events.append(dict(type="consolidated", track=keeper.key, retired=retired.key,
                                  combined_faces=assembled is not None or merged_support is not None))

    def update(self, frame: Frame) -> Update:
        stamp = frame.stamp_ns
        if self._last_stamp_ns is not None and stamp <= self._last_stamp_ns:
            raise ValueError("Map frames must have strictly increasing capture timestamps")
        self._last_stamp_ns = stamp
        result = Update()
        self._held_candidates.clear()
        for track_id, track in list(self.tracks.items()):
            if track.global_id is None and (stamp - track.last_seen_ns) * 1e-9 > self.config.candidate_timeout_s:
                result.events.append(dict(type="expired", track=track.key))
                del self.tracks[track_id]
            if track.motion_step is not None and (stamp - track.last_seen_ns) * 1e-9 > self.config.move_max_gap_s:
                track.motion_step = None
            if track.pending_move and (stamp - track.pending_move[1]) * 1e-9 > self.config.move_max_gap_s:
                track.pending_move = None
            if (track.replacement is not None
                    and (stamp - track.replacement.last_seen_ns) * 1e-9 >
                    (self.config.replacement_max_gap_s or self.config.absence_reset_s)):
                track.replacement = None
        views = _views(frame, self.config)
        # Confirmed departures are history. Only active tracks can keep an ID.
        tracks = [track for track in self.tracks.values() if track.state != "absent"]
        projections = _projections(tracks, frame)
        thin_evidence = {}
        if self.config.check_thin_removal:
            thin_evidence = {track.local_track_id: evidence for track in tracks if track.global_id is not None
                             and (evidence := thin_removal_evidence(track.thin_reference, frame)) is not None}
        # A weaker color change may accompany illumination or depth drift on
        # a matched instance. Only the stronger test preempts association.
        confirmed_thin_evidence = {local_id for local_id, item in thin_evidence.items()
                                   if item["evidence"] == "thin_surface_replaced"}
        assignable = [track for track in tracks if track.local_track_id not in confirmed_thin_evidence]
        matches, deferred = self._associate(views, assignable, projections, result)
        if self.config.check_replacement:
            held = {row for row, track in matches.items()
                    if self._check_revisit(track, views[row], projections[track.local_track_id], frame, result)}
            if held:
                # Isolate disputed tracks and observations from consolidation,
                # motion recovery, depth removal, and normal fusion this frame.
                protected = {matches[row].local_track_id for row in held}
                local_ids = {views[row].observation.local_id for row in held}
                for pair in result.associations:
                    if pair["selected"] and pair["local_id"] in local_ids:
                        pair.update(selected=False, revisit_pending=True)
                kept = [row for row in range(len(views)) if row not in held]
                matches = {i: matches[row] for i, row in enumerate(kept) if row in matches}
                deferred = {i for i, row in enumerate(kept) if row in deferred}
                views = [views[row] for row in kept]
                tracks = [track for track in tracks if track.local_track_id not in protected]
                assignable = [track for track in assignable if track.local_track_id not in protected]
            assignable = self._reconciliation_tracks(assignable, views, projections, stamp)
        redirected = set()
        if self._consolidation is not None:
            reconciliation = self._consolidation.review(frame, views, assignable, projections, matches, self._move_score)
            self._held_candidates.update(reconciliation.hold_registration)
            for keeper, retired in reconciliation.merges:
                pair = (keeper.local_track_id, retired.local_track_id)
                adopt = pair not in reconciliation.identity_only and any(
                    other is keeper and matches.get(row) is retired for row, other in reconciliation.redirected.items())
                faces = pair in reconciliation.complementary
                revision = keeper.geometry_revision
                self._combine_tracks(keeper, retired, result, adopt_view=adopt, faces=faces)
                if keeper.geometry_revision != revision:
                    projections[keeper.local_track_id] = _project(keeper.surface, frame)
            deferred.update(reconciliation.suppressed)
            matches = {row: track for row, track in matches.items()
                       if row not in reconciliation.suppressed and track.local_track_id in self.tracks}
            for row, track in reconciliation.redirected.items():
                if (track.local_track_id in self.tracks and
                        all(track is not other for other in matches.values())):
                    matches[row] = track
                    redirected.add(row)
                else:
                    deferred.add(row)
            assignable = [track for track in assignable if track.local_track_id in self.tracks]
            selected = {views[row].observation.local_id: track.key for row, track in matches.items()}
            for pair in result.associations:
                if pair["selected"] and selected.get(pair["local_id"]) != pair["track"]:
                    pair["selected"] = False
        taken = {track.local_track_id for track in matches.values()}
        for row, track in matches.items():
            if row in redirected:
                if row in reconciliation.stationary_reobservations:
                    track.motion_step = None
                self._integrate(track, views[row], frame, result, hold_geometry=True)
            else:
                self._match_motion(track, views[row], frame, result)
            result.assignments[views[row].observation.local_id] = track.key
        for track in tracks:
            if (track.global_id is not None and track.local_track_id in self.tracks
                    and track.local_track_id not in taken):
                track.free_cells.clear()
                presence = track.presence
                self._presence(track, projections[track.local_track_id], frame, result, thin_evidence.get(track.local_track_id))
                if track.presence != presence:
                    result.changed_tracks.add(track.local_track_id)
        moved = self._moves(views, assignable, matches, deferred, frame, result)
        for row, view in enumerate(views):
            if row not in matches and row not in deferred and row not in moved:
                track = self._new_track(view, stamp, result)
                self._promote(track, stamp, result)
                self._remember_presence(track, view.observation, frame)
                result.assignments[view.observation.local_id] = track.key
        return result
