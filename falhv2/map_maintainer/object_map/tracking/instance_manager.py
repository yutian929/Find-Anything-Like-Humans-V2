"""In-memory instance registration and conservative, detector-independent checks.

Only final reconciled observations register candidates. Historical surface samples
are checked BEFORE learning from this frame. No SAM prompts are made for candidates.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import copy
from dataclasses import dataclass, field
import weakref

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .global_box_prompts import shrink_reference_box, tighten_global_boxes
from .depth_reliability import DepthReliability, BLOCKED_DEPTH_REASONS
from .current_frame_association import CurrentFrameAssociation
from .candidate_geometry import CandidateGeometry
from .composite_observation import CompositeObservationGuard
from .reference_policy import ReferencePolicy
from .reference_projection import FrameReferenceProjector


@dataclass
class OBB:
    center: np.ndarray
    axes: np.ndarray  # rows are unit local axes in map coordinates
    extent: np.ndarray  # full lengths

    @classmethod
    def from_corners(cls, corners):
        corners = np.asarray(corners, np.float32)
        edges = corners[[1, 3, 4]] - corners[0]
        extent = np.linalg.norm(edges, axis=1)
        if not np.isfinite(corners).all() or np.any(extent < 1e-4):
            return None
        axes = edges / extent[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=.05):
            return None
        return cls(corners.mean(0).copy(), axes.copy(), extent.copy())

    def corners(self):
        signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                          [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], np.float32)
        return self.center + (signs * self.extent * .5) @ self.axes

    def inside(self, points, margin=.05):
        inside = np.abs((points-self.center) @ self.axes.T) <= self.extent*.5+margin
        if type(inside) is np.ndarray and inside.ndim == 2 and inside.shape[1] == 3:
            return inside[:, 0] & inside[:, 1] & inside[:, 2]
        return inside.all(1)


@dataclass
class ReferenceView:
    """Reference arrays are immutable after being attached to a tracked instance."""
    feature: np.ndarray | None
    points_world: np.ndarray
    camera_world: np.ndarray
    quality: float
    qualified: bool = False
    point_rgb: np.ndarray | None = None  # uint8 [N,3], aligned with points_world
    source_frame_id: int | None = None
    source_timestamp_ns: int | None = None
    bbox_world: OBB | None = None
    truncated: bool | None = None
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        # Recorded references may be loaded independently of the replay helper.
        if isinstance(self.bbox_world, dict):
            self.bbox_world = OBB(**{k: np.asarray(v, np.float32) for k, v in self.bbox_world.items()})

    def __getstate__(self):
        # The finite-points cache holds a weakref and can be rebuilt on demand.
        return {k: v for k, v in vars(self).items() if k != '_finite_points_source'}

    def __setstate__(self, state):
        self.__dict__.update(state)

    def has_finite_points(self):
        """Validate external arrays once; attached reference arrays are immutable."""
        known = getattr(self, '_finite_points_source', None)
        if known is not None and known() is self.points_world:
            return True
        finite = bool(np.isfinite(self.points_world).all())
        if finite:
            self._finite_points_source = weakref.ref(self.points_world)
        return finite


@dataclass
class Observation:
    frame_id: int
    timestamp_ns: int
    local_index: int
    source_indices: list[int]
    bbox_2d: np.ndarray
    bbox_world: OBB
    mask: np.ndarray
    reference: ReferenceView
    depth_points: int
    support_ratio: float
    truncated: bool
    qualified: bool
    association: str | None = None
    association_method: str | None = None
    segmentation_score: float | None = None
    reference_validation: dict = field(default_factory=dict)


@dataclass
class AuxiliaryChild:
    observation: Observation
    parent_index: int
    provenance: str = 'remove_partial'


# Candidate evidence capacity is bounded independently of the count window.
_CANDIDATE_HISTORY_EXTENSION_CAP = 64


def _empty_candidate_history(cls, history_size, span_ns, maxlen):
    # Copy/unpickle is state restoration, not fresh policy ingestion. In
    # particular, never call __init__/append and silently trim existing items.
    result = cls.__new__(cls)
    deque.__init__(result, (), maxlen=maxlen)
    result.history_size = history_size
    result.span_ns = span_ns
    return result


class CandidateHistory(deque):
    """Keep actual records in order; count and elapsed-time capacity are separate."""
    def __init__(self, values=(), *, history_size, span_ns, extension_cap=_CANDIDATE_HISTORY_EXTENSION_CAP):
        self.history_size = int(history_size)
        self.span_ns = span_ns
        values = list(values)
        cap = max(self.history_size, int(extension_cap))
        if len(values) > cap:
            raise ValueError('Recorded candidate history exceeds the explicit effective cap')
        super().__init__((), maxlen=cap)
        for value in values:
            self.append(value)

    def monotone(self):
        times = [entry[0] for entry in self]
        return (all(isinstance(t, (int, np.integer)) and not isinstance(t, bool) for t in times)
                and all(a <= b for a, b in zip(times, times[1:])))

    @property
    def surface_capacity(self):
        return self.maxlen if self.monotone() else self.history_size

    def append(self, value):
        super().append(value)
        if not self.monotone():
            while len(self) > self.history_size:
                self.popleft()
            return
        while (len(self) > self.history_size
               and self[-1][0] - self[1][0] >= self.span_ns):
            self.popleft()

    def __copy__(self):
        result = _empty_candidate_history(type(self), self.history_size, self.span_ns, self.maxlen)
        result.__setstate__((self.__dict__.copy(), list(self)))
        return result
    def __reduce_ex__(self, protocol):
        return (_empty_candidate_history,
                (type(self), self.history_size, self.span_ns, self.maxlen),
                (self.__dict__.copy(), list(self)))
    def __setstate__(self, state):
        attributes, items = state
        self.__dict__.update(attributes)
        deque.extend(self, items)
    def copy(self):
        return self.__copy__()


@dataclass
class CandidateInstance:
    candidate_id: int
    created_ns: int
    last_seen_ns: int
    bbox: OBB
    references: list[ReferenceView]
    history: deque
    matched_count: int = 1
    qualified_support_count: int = 0
    missed_count: int = 0
    last_frame_id: int = -1
    bbox_truncated: bool = False
    surface_history: list[ReferenceView] = field(default_factory=list)
    geometry_history: list[dict] = field(default_factory=list)
    geometry_evidence: dict = field(default_factory=dict)
    pending_reference: dict | None = None
    display_reference: ReferenceView | None = None
    reference_evidence: dict = field(default_factory=dict)
    anchor_reference: ReferenceView | None = None


@dataclass
class GlobalInstance:
    global_id: int
    candidate_id: int
    registered_ns: int
    bbox: OBB
    references: list[ReferenceView]
    position_state: str = "present"
    visibility: str = "insufficient"
    last_check_ns: int = 0
    last_confirmed_ns: int = 0
    last_detection_ns: int = 0
    negative_count: int = 0
    last_negative_ns: int = 0
    geometry_version: int = 1
    absent_frame_count: int = 0
    bbox_truncated: bool = False
    pending_reference: dict | None = None
    display_reference: ReferenceView | None = None
    reference_evidence: dict = field(default_factory=dict)
    anchor_reference: ReferenceView | None = None
    immediate_reference: ReferenceView | None = None
    immediate_reference_evidence: dict = field(default_factory=dict)


@dataclass
class GlobalCheckResult:
    global_id: int
    decision: str
    reason: str
    valid_points: int | None = None
    same_ratio: float | None = None  # Whole valid set, retained for diagnostics compatibility.
    nearer_ratio: float | None = None
    farther_ratio: float | None = None
    similarity: float | None = None
    sam_score: float | None = None
    projected_points: int | None = None
    valid_fraction: float | None = None
    support_cells: int | None = None
    remaining_points: int | None = None
    remaining_support_cells: int | None = None
    remaining_same_ratio: float | None = None
    remaining_farther_ratio: float | None = None
    remaining_mask_ratio: float | None = None
    depth_comparable_points: int | None = None
    depth_comparable_fraction: float | None = None
    depth_large_diff_ratio: float | None = None
    depth_learning_blocked: bool = False
    depth_joint_clearance: bool = False
    depth_joint_checked: bool = False
    depth_joint_reason: str | None = None
    depth_joint_remaining_points: int | None = None
    depth_joint_nearer_ratio: float | None = None
    depth_raw_farther_ratio: float | None = None
    depth_filtered_farther_ratio: float | None = None
    depth_joint_valid_points: int | None = None
    depth_joint_farther_ratio: float | None = None
    depth_joint_farther_points: int | None = None
    depth_joint_support_cells: int | None = None
    nearby_mask_ratio: float | None = None
    reference_selection: dict = field(default_factory=dict)
    fallback_depth_ratio: float | None = None
    reference_admitted: bool = False
    joint_evidence: dict = field(default_factory=dict)
    image_coverage_ratio: float | None = None
    color_compared_points: int | None = None
    color_match_points: int | None = None
    color_match_ratio: float | None = None
    remaining_color_ratio: float | None = None
    color_mean_delta_e: float | None = None
    thresholds: dict[str, float | int] = field(default_factory=dict)


def _first_voxel_indices(voxels):
    """First indices of Nx3 int64 rows, in the original opaque byte-key order."""
    if not len(voxels):
        return np.empty(0, dtype=np.intp)
    # Unsigned big-endian words preserve lexicographic order of each 8-byte
    # block, including negative native int64 representations. Stable lexsort
    # preserves the first point of each voxel, exactly as unique(return_index).
    words = voxels.view('>u8')
    order = np.lexsort((words[:, 2], words[:, 1], words[:, 0]))
    sorted_voxels = voxels[order]
    first = np.empty(len(voxels), dtype=bool)
    first[0] = True
    first[1:] = np.any(sorted_voxels[1:] != sorted_voxels[:-1], axis=1)
    return order[first]


def _count_support_cells(cells):
    """Count pixel-cell IDs with histogram scratch bounded by input length.

    The four callers supply nonnegative, one-dimensional intp cell IDs from
    validated pixels. Other domains retain np.unique's existing semantics.
    """
    values = np.asarray(cells)
    if not values.size:
        return 0
    if (values.ndim == 1 and np.issubdtype(values.dtype, np.signedinteger)
            and values.min() >= 0 and int(values.max()) + 1 <= values.size):
        return int(np.count_nonzero(np.bincount(values)))
    return len(np.unique(values))


def normalized(feature):
    if feature is None:
        return None
    feature = np.asarray(feature, np.float32)
    norm = np.linalg.norm(feature)
    return feature / norm if np.isfinite(feature).all() and norm > 1e-8 else None


def appearance(feature, references):
    feature = normalized(feature)
    values = [float(feature @ r.feature) for r in references
              if feature is not None and r.feature is not None]
    return max(values) if values else None


def pool_features(encoder, patches, image_hw, masks):
    """TextRegion returns compact valid rows; restore original mask alignment."""
    if not len(masks):
        return []
    vectors, valid = encoder.encode_regions_from_patches(
        patches, image_hw, masks, remove_global_patch=False)
    vectors = vectors.detach().float().cpu().numpy()
    valid = valid.detach().cpu().numpy().astype(bool)
    result, row = [], 0
    for ok in valid:
        result.append(normalized(vectors[row]) if ok else None)
        row += int(ok)
    return result


def _valid_auxiliary_feature(feature):
    if feature is None:return False
    try:vector=np.asarray(feature,dtype=np.float64)
    except (TypeError,ValueError,OverflowError):return False
    if vector.ndim!=1 or not len(vector) or not np.isfinite(vector).all():return False
    with np.errstate(over='ignore',invalid='ignore'):
        norm=float(np.linalg.norm(vector))
    return bool(np.isfinite(norm) and norm>0 and np.isclose(norm,1.,rtol=1e-4,atol=1e-6))


class InstanceManager:
    # Bound optional native storage; larger configured samples are unchanged
    # and use the original uncached tree construction path.
    _SURFACE_TREE_LIMIT = 32
    _SURFACE_TREE_POINT_LIMIT = 2048

    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(cfg.get('enabled', False))
        self.candidates: dict[int, CandidateInstance] = {}
        self.globals: dict[int, GlobalInstance] = {}
        self.next_candidate_id = self.next_global_id = 1
        self.last_update_frame = None
        self.check_results: dict[int, GlobalCheckResult] = {}
        self.deleted_global_ids: list[int] = []
        self._projection_frame = None
        self._projection_references: dict[int, ReferenceView | None] = {}
        self._projection_reference_selection = {}
        self._projection_box_cache = {}
        self._global_cloud_cache = {}
        self._surface_sample_cache = {}
        self._reference_projector = FrameReferenceProjector()
        self._surface_tree_lru = OrderedDict()
        self.observations: list[Observation] = []
        self.capture_diagnostics = False
        self.association_diagnostics = []
        self.auxiliary_admission_events = []
        self.current_association = CurrentFrameAssociation(cfg.get('current_mask_match', {}))
        self.candidate_geometry = CandidateGeometry(cfg)
        self.composite_observation_guard = CompositeObservationGuard(cfg.get('composite_observation_guard', {}))
        self.reference_policy = ReferencePolicy(cfg, self._sample_surface_points)
        immediate = cfg.get('immediate_reference', {})
        if not isinstance(immediate, dict):
            raise ValueError('instance_tracking.immediate_reference must be a mapping')
        for name, default in (('stale_after_sec', 5.), ('min_volume_support', .80)):
            value = immediate.get(name, default)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value) or value <= 0
                    or (name == 'min_volume_support' and value > 1)):
                raise ValueError(f'immediate_reference.{name} must be positive and finite (coverage <= 1)')
        self._identity_step = 0
        window = int(cfg.get('history_size', 8))
        if window < int(cfg.get('min_support', 3)) or int(cfg.get('min_support', 3)) < 2:
            raise ValueError('instance_tracking requires history_size >= min_support >= 2')
        if int(cfg.get('max_references', 6)) < 1:
            raise ValueError('instance_tracking reference limits must be positive')
        for name, default in (('surface_point_stride', 2), ('max_surface_points', 512)):
            value = cfg.get(name, default)
            if name == 'max_surface_points' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'instance_tracking.{name} must be a positive integer'
                                 + (' or null' if name == 'max_surface_points' else ''))
        margin = cfg.get('surface_bbox_margin_m', .05)
        if (isinstance(margin, bool)
                or not isinstance(margin, (int, float, np.integer, np.floating))
                or not np.isfinite(margin) or margin < 0):
            raise ValueError('instance_tracking.surface_bbox_margin_m must be finite and nonnegative')
        self._validate_presence_config()
        self.depth_reliability = DepthReliability(cfg.get('presence_check', {}).get('depth_reliability', {}))
        self._validate_surface_match_config()

    def _surface_match_value(self, name, default):
        return self.cfg.get('surface_match', {}).get(name, default)

    def _validate_surface_match_config(self):
        settings = self.cfg.get('surface_match', {})
        if not isinstance(settings, dict):
            raise ValueError('instance_tracking.surface_match must be a mapping')
        if not isinstance(settings.get('enabled', True), bool):
            raise ValueError('instance_tracking.surface_match.enabled must be a boolean')
        for name, default in (('min_points', 20), ('max_points', 2048)):
            value = settings.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'instance_tracking.surface_match.{name} must be a positive integer')
        if settings.get('max_points', 2048) < settings.get('min_points', 20):
            raise ValueError('surface_match.max_points must be >= min_points')
        for name, default in (('voxel_size_m', .02), ('distance_m', .05),
                              ('min_coverage', .75), ('min_reverse_coverage', .20),
                              ('min_similarity', .60)):
            value = settings.get(name, default)
            if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value <= 0
                    or (name.startswith('min_') and value > 1)):
                raise ValueError(f'instance_tracking.surface_match.{name} has an invalid value')
        if settings.get('min_reverse_coverage', .20) > settings.get('min_coverage', .75):
            raise ValueError('surface_match.min_reverse_coverage must be <= min_coverage')

    def _value(self, name, default):
        return self.cfg.get(name, default)

    def _presence_value(self, group, name, default):
        """New grouped settings take precedence over both previous config layouts."""
        settings = self.cfg.get('presence_check', {}).get(group, {})
        if name in settings:
            return settings[name]
        if group == 'evidence' and name in ('presence_min_sam_score', 'absence_min_sam_score'):
            return self._presence_value(group, 'min_sam_score', default)
        legacy_projection = self.cfg.get('global_projection', {})
        if group == 'projection' or (group == 'reference' and name == 'max_view_angle_deg'):
            if name in legacy_projection:
                return legacy_projection[name]
        legacy_names = dict(depth_tightening='global_prompt_depth_tightening',
                            depth_min_points='global_prompt_min_points',
                            padding_px='global_prompt_padding_px', min_side_px='min_prompt_side_px')
        legacy_name = (legacy_names.get(name, name) if group == 'projection' else
                       'min_depth_points' if group == 'reference' and name == 'min_points' else name)
        return self.cfg.get(legacy_name, default)

    def _validate_presence_config(self):
        settings = self.cfg.get('presence_check', {})
        if not isinstance(settings, dict) or not isinstance(self.cfg.get('global_projection', {}), dict):
            raise ValueError('instance_tracking presence_check and legacy global_projection must be mappings')
        for group in ('reference', 'projection', 'evidence', 'state'):
            if not isinstance(settings.get(group, {}), dict):
                raise ValueError(f'instance_tracking.presence_check.{group} must be a mapping')
        if self._presence_value('reference', 'fallback_check_mode', 'relaxed') not in ('relaxed', 'standard'):
            raise ValueError('presence_check.reference.fallback_check_mode must be relaxed or standard')
        counts = (('reference', 'min_points', 20), ('projection', 'reference_min_points', 20),
                  ('projection', 'depth_min_points', 20), ('evidence', 'min_depth_points', 20),
                  ('evidence', 'min_support_cells', 4), ('evidence', 'support_cell_size_px', 8),
                  ('evidence', 'min_remaining_points', 20), ('evidence', 'min_remaining_support_cells', 4),
                  ('state', 'absence_checks', 3), ('state', 'delete_after_absent_frames', 5))
        for group, name, default in counts:
            value = self._presence_value(group, name, default)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'instance_tracking.presence_check.{group}.{name} must be a positive integer')
        numbers = (('reference', 'max_view_angle_deg', 40., 0., 180., False),
                   ('reference', 'min_distance_ratio', .5, 0., None, False),
                   ('reference', 'max_distance_ratio', 2., 0., None, True),
                   ('reference', 'new_view_similarity', .70, -1., 1., False),
                   ('evidence', 'fallback_presence_similarity', .70, -1., 1., False),
                   ('evidence', 'fallback_depth_tolerance_m', .15, 0., None, False),
                   ('evidence', 'fallback_depth_relative_tolerance', .03, 0., None, False),
                   ('evidence', 'fallback_depth_ratio', .50, 0., 1., True),
                   ('projection', 'reference_padding_m', .02, 0., None, False),
                   ('projection', 'reference_min_extent_m', .01, 0., None, True),
                   ('projection', 'near_plane_m', .05, 0., None, True),
                   ('projection', 'min_image_coverage_ratio', .5, 0., 1., False),
                   ('projection', 'corner_padding_px', 2., 0., None, False),
                   ('projection', 'padding_px', 2., 0., None, False),
                   ('projection', 'min_side_px', 6., 0., None, True),
                   ('evidence', 'min_depth_m', .1, 0., None, False),
                   ('evidence', 'depth_tolerance_m', .06, 0., None, False),
                   ('evidence', 'depth_relative_tolerance', .02, 0., None, False),
                   ('evidence', 'min_valid_fraction', .4, 0., 1., False),
                   ('evidence', 'min_sam_score', .5, 0., 1., False),
                   ('evidence', 'presence_min_sam_score', .5, 0., 1., False),
                   ('evidence', 'absence_min_sam_score', .5, 0., 1., False),
                   ('evidence', 'presence_ratio', .5, 0., 1., False),
                   ('evidence', 'presence_similarity', .75, -1., 1., False),
                   ('evidence', 'presence_color_ratio', .50, 0., 1., True),
                   ('evidence', 'presence_color_match_ratio', .70, 0., 1., True),
                   ('evidence', 'presence_color_max_delta_e', 20., 0., None, True),
                   ('evidence', 'absence_similarity', .5, -1., 1., False),
                   ('evidence', 'occlusion_ratio', .8, 0., 1., False),
                   ('evidence', 'occlusion_fallback_ratio', .4, 0., 1., False),
                   ('evidence', 'absence_ratio', .75, 0., 1., False),
                   ('evidence', 'conflict_depth_tolerance_m', .15, 0., None, False),
                   ('evidence', 'conflict_depth_relative_tolerance', .03, 0., None, False),
                   ('evidence', 'conflict_mask_ratio', .5, 0., 1., True),
                   ('state', 'evidence_interval_sec', .2, 0., None, False),
                   ('state', 'negative_max_gap_sec', 3., 0., None, True))
        for group, name, default, lower, upper, strict_lower in numbers:
            value = self._presence_value(group, name, default)
            if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value < lower or (strict_lower and value == lower)
                    or (upper is not None and value > upper)):
                raise ValueError(f'instance_tracking.presence_check.{group}.{name} has an invalid value')
        for name in ('reference_bbox_shrink', 'depth_tightening'):
            if not isinstance(self._presence_value('projection', name, True), bool):
                raise ValueError(f'instance_tracking.presence_check.projection.{name} must be a boolean')
        if not isinstance(self._presence_value('evidence', 'presence_color_enabled', False), bool):
            raise ValueError('presence_check.evidence.presence_color_enabled must be a boolean')
        if not isinstance(self._presence_value('evidence', 'depth_conflict_guard', True), bool):
            raise ValueError('presence_check.evidence.depth_conflict_guard must be a boolean')
        maximum = self._presence_value('evidence', 'max_depth_m', None)
        if maximum is not None and (isinstance(maximum, bool)
                or not isinstance(maximum, (int, float, np.integer, np.floating))
                or not np.isfinite(maximum)
                or maximum <= self._presence_value('evidence', 'min_depth_m', .1)):
            raise ValueError('presence_check.evidence.max_depth_m must exceed min_depth_m or be null')
        if (self._presence_value('reference', 'min_distance_ratio', .5)
                > self._presence_value('reference', 'max_distance_ratio', 2.)):
            raise ValueError('presence_check.reference.min_distance_ratio must not exceed max_distance_ratio')
        if (self._presence_value('state', 'evidence_interval_sec', .2)
                > self._presence_value('state', 'negative_max_gap_sec', 3.)):
            raise ValueError('presence_check.state.evidence_interval_sec must not exceed negative_max_gap_sec')
        if (self._presence_value('evidence', 'occlusion_fallback_ratio', .4)
                > self._presence_value('evidence', 'occlusion_ratio', .8)):
            raise ValueError('presence_check.evidence.occlusion_fallback_ratio must not exceed occlusion_ratio')
        if (self._presence_value('evidence', 'absence_similarity', .5)
                >= self._presence_value('evidence', 'presence_similarity', .75)):
            raise ValueError('presence_check.evidence.absence_similarity must be below presence_similarity')

    def _check_thresholds(self):
        """Capture thresholds with each frame's evidence for asynchronous labels."""
        defaults = dict(depth_tolerance_m=.06, depth_relative_tolerance=.02, min_depth_m=.1,
                        min_depth_points=20, min_valid_fraction=.4, min_support_cells=4,
                        support_cell_size_px=8, min_remaining_points=20,
                        min_remaining_support_cells=4, min_sam_score=.5,
                        presence_min_sam_score=.5, absence_min_sam_score=.5,
                        presence_similarity=.75, absence_similarity=.5, presence_ratio=.5, absence_ratio=.75,
                        presence_color_ratio=.50, presence_color_match_ratio=.70, presence_color_max_delta_e=20.,
                        conflict_depth_tolerance_m=.15, conflict_depth_relative_tolerance=.03,
                        conflict_mask_ratio=.5, fallback_presence_similarity=.70,
                        fallback_depth_tolerance_m=.15, fallback_depth_relative_tolerance=.03,
                        fallback_depth_ratio=.50,
                        occlusion_ratio=.8, occlusion_fallback_ratio=.4)
        result = {}
        for name, default in defaults.items():
            value = self._presence_value('evidence', name, default)
            result[name] = int(value) if isinstance(default, int) else float(value)
        result['max_depth_m'] = self._presence_value('evidence', 'max_depth_m', None)
        result['absence_checks'] = int(self._presence_value('state', 'absence_checks', 3))
        result['depth_conflict_guard'] = self._presence_value('evidence', 'depth_conflict_guard', True)
        result['presence_color_enabled'] = self._presence_value('evidence', 'presence_color_enabled', False)
        result['delete_after_absent_frames'] = int(self._presence_value('state', 'delete_after_absent_frames', 5))
        result['min_image_coverage_ratio'] = float(self._presence_value('projection', 'min_image_coverage_ratio', .5))
        return result

    def build_observations(self, frame, geometry, indices, masks, corners,
                           scores, mask_scores, features, sources=None):
        result = []
        for row, index in enumerate(indices):
            index = int(index)
            mask = masks[index]
            left, top, width, height = cv2.boundingRect(mask.view(np.uint8))
            if not width or not height:
                continue
            world_corners = corners[index] @ frame.T_map_camera[:3,:3].T + frame.T_map_camera[:3,3]
            box = OBB.from_corners(world_corners)
            if box is None:
                continue
            points, py, px = geometry.sample(
                mask, stride=int(self._value('surface_point_stride', 2)),
                minimum=.1, maximum=7., world=True, bounds=(left, top, width, height))
            inside = box.inside(points, margin=self._value('surface_bbox_margin_m', .05))
            support = float(inside.mean()) if len(points) else 0.
            # Trust filtered depth, retaining final-mask points within the expanded OBB.
            surface = points if inside.all() else points[inside]
            point_rgb = (frame.rgb[py[inside], px[inside]]
                         if self._value('store_reference_rgb', True) else None)
            limit = self._value('max_surface_points', 512)
            if limit is not None and len(surface) > limit:
                selected = np.linspace(0, len(surface)-1, limit, dtype=int)
                surface = surface[selected]
                if point_rgb is not None:
                    point_rgb = point_rgb[selected]
            truncated = bool(left <= 1 or top <= 1 or
                             left+width >= mask.shape[1]-1 or top+height >= mask.shape[0]-1)
            stride = int(self._value('surface_point_stride', 2))
            sampled_pixels = np.count_nonzero(mask[top:top+height:stride, left:left+width:stride])
            valid_fraction = float(len(points)/max(sampled_pixels, 1))
            # Compatibility scalar describes measurement support, never detector confidence.
            quality = float(np.clip(valid_fraction, 0, 1)*support)
            feature = normalized(features[row])
            # Image clipping describes visibility, not whether a real object can
            # register. Depth support and repeated stable observations still gate it.
            qualified = bool(feature is not None and np.isfinite(quality)
                             and len(surface) >= self._value('min_depth_points', 20)
                             and support >= self._value('min_geometry_support', .5))
            reference = ReferenceView(feature, surface, frame.T_map_camera[:3,3].copy(),
                                      quality, qualified, point_rgb, int(frame.frame_id), int(frame.timestamp_ns),
                                      OBB(box.center.copy(), box.axes.copy(), box.extent.copy()), truncated)
            # Valid-depth samples surviving the finite OBB bounds are finite.
            reference._finite_points_source = weakref.ref(surface)
            result.append(Observation(int(frame.frame_id), int(frame.timestamp_ns), index,
                list((sources or {}).get(index, [index])),
                np.array([left,top,left+width,top+height], np.float32),
                box, mask, reference, len(points), support, truncated, qualified,
                segmentation_score=float(mask_scores[index])))
            reference.metrics = dict(depth_validity=float(np.clip(valid_fraction, 0, 1)),
                                     geometry_support=support, completeness=float(not truncated),
                                     resolution=min(1., min(width, height)/64.))
            raw_depth = getattr(frame, 'depth_m', None)
            if raw_depth is None:
                continue
            raw = raw_depth[py[inside], px[inside]]
            measured = geometry.depth_m[py[inside], px[inside]]
            comparable = np.isfinite(raw) & (raw > .1)
            if int(comparable.sum()) >= self._value('min_depth_points', 20):
                depth_cfg = self.depth_reliability.settings
                tolerance = depth_cfg['abs_threshold_m'] + depth_cfg['relative_threshold']*raw[comparable]
                reference.metrics['depth_agreement'] = float((
                    np.abs(measured[comparable]-raw[comparable]) <= tolerance).mean())
        return result

    def project_globals(self, frame, points_world=None, *, depth_comparison=None, depth_m=None):
        """Shrink temporary boxes with the same reference used for this frame's check."""
        self._reference_projector.clear()
        self.check_results = {}
        self._projection_frame = frame
        self._joint_context = None
        self._projection_raw_depth = (depth_comparison.raw_depth if depth_comparison is not None
                                      else getattr(frame, 'depth_m', None))
        self._projection_references = {}
        self._projection_reference_selection = {}
        self._depth_reliability_diagnostics = {}
        # One small temporary box per live global, never a retained point cloud.
        for gid in self._projection_box_cache.keys() - self.globals.keys():
            del self._projection_box_cache[gid]
        self.current_association.clear_frame(frame)
        ids, boxes, prompt_obbs = [], [], []
        h, w = frame.rgb.shape[:2]
        for gid, instance in self.globals.items():
            # Measure the whole stored instance before reference shrinking or
            # depth checks can select only a small visible fragment.
            coverage, reason = self._instance_image_coverage(instance.bbox, frame)
            if reason is None and coverage < self._presence_value('projection', 'min_image_coverage_ratio', .5):
                reason = 'insufficient_image_coverage'
            if reason is not None:
                instance.visibility = ('insufficient' if reason in ('near_plane', 'invalid_projection')
                                       else 'out_of_view')
                self.check_results[gid] = GlobalCheckResult(
                    gid, 'unknown', reason, image_coverage_ratio=coverage,
                    thresholds=self._check_thresholds())
                continue
            selection = {}
            ref = self._reference_for_view(instance, frame.T_map_camera[:3,3], selection)
            self._projection_references[gid] = ref
            self._projection_reference_selection[gid] = selection
            if self.depth_reliability.settings['enabled'] and ref is not None:
                if depth_comparison is None:
                    reason, diagnostics = 'insufficient_depth_comparison', dict(
                        depth_comparable_points=0, depth_comparable_fraction=0.)
                else:
                    reason, diagnostics = self.depth_reliability.assess(
                        frame, ref, depth_comparison, self._presence_value('projection', 'near_plane_m', .05),
                        observed_depth=depth_m, thresholds=dict(self._check_thresholds(),
                            min_depth_m=self._presence_value('evidence', 'min_depth_m', .1),
                            max_depth_m=self._presence_value('evidence', 'max_depth_m', None),
                            depth_tolerance_m=self._presence_value('evidence', 'fallback_depth_tolerance_m', .15)
                                if self._relaxed_reference_fallback(selection) else self._presence_value('evidence', 'depth_tolerance_m', .06),
                            depth_relative_tolerance=self._presence_value('evidence', 'fallback_depth_relative_tolerance', .03)
                                if self._relaxed_reference_fallback(selection) else self._presence_value('evidence', 'depth_relative_tolerance', .02)),
                        projector=self._reference_projector)
                self._depth_reliability_diagnostics[gid] = diagnostics
                if reason is not None and not diagnostics.get('depth_joint_clearance', False):
                    joint_reason = diagnostics.get('depth_joint_reason')
                    if joint_reason in ('joint_foreground_depth', 'joint_occlusion_fallback'):
                        reason = joint_reason
                    occluded = reason in ('foreground_depth', 'joint_foreground_depth', 'joint_occlusion_fallback')
                    thresholds = self._check_thresholds()
                    thresholds.update(self.depth_reliability.settings)
                    self.check_results[gid] = GlobalCheckResult(
                        gid, 'occluded' if occluded else 'unknown',
                        reason, thresholds=thresholds, reference_selection=selection.copy(), **diagnostics)
                    instance.visibility = 'occluded' if occluded else 'insufficient'
                    continue
            learning_blocked = self._depth_reliability_diagnostics.get(gid, {}).get('depth_learning_blocked', False)
            prompt_box = instance.bbox
            if ref is not None and self._presence_value('projection', 'reference_bbox_shrink', True):
                prompt_box = self._reference_prompt_box(gid, prompt_box, ref)
            else:
                self._projection_box_cache.pop(gid, None)
            camera = (prompt_box.corners()-frame.T_map_camera[:3,3]) @ frame.T_map_camera[:3,:3]
            # Conservative near-plane policy: do not use unbounded projections.
            near_plane = self._presence_value('projection', 'near_plane_m', .05)
            if np.any(camera[:,2] <= near_plane):
                reason = 'behind_camera' if np.all(camera[:,2] <= near_plane) else 'near_plane'
                instance.visibility = 'out_of_view' if reason == 'behind_camera' else 'insufficient'
                self.check_results[gid] = GlobalCheckResult(gid, 'unknown', reason,
                                                           depth_learning_blocked=learning_blocked,
                                                           reference_selection=selection.copy(),
                                                           thresholds=self._check_thresholds())
                continue
            uv = camera @ frame.K.T
            uv = uv[:,:2]/uv[:,2:3]
            padding = self._presence_value('projection', 'corner_padding_px', 2.)
            low, high = uv.min(0)-padding, uv.max(0)+padding
            low = np.maximum(low, [0,0]); high = np.minimum(high, [w-1,h-1])
            if np.any(high-low < self._presence_value('projection', 'min_side_px', 6)):
                instance.visibility = 'out_of_view'
                self.check_results[gid] = GlobalCheckResult(gid, 'unknown', 'outside_or_tiny',
                                                           depth_learning_blocked=learning_blocked,
                                                           reference_selection=selection.copy(),
                                                           thresholds=self._check_thresholds())
                continue
            ids.append(gid); boxes.append(np.r_[low, high])
            prompt_obbs.append(prompt_box)
        boxes = np.asarray(boxes, np.float32).reshape(-1,4)
        if points_world is not None and self._presence_value('projection', 'depth_tightening', True):
            rows = [i for i, gid in enumerate(ids)
                    if not self._relaxed_reference_fallback(self._projection_reference_selection[gid])]
            if rows:
                boxes[rows] = tighten_global_boxes(
                    points_world, boxes[rows], [prompt_obbs[i] for i in rows],
                    min_points=self._presence_value('projection', 'depth_min_points', 20),
                    padding=self._presence_value('projection', 'padding_px', 2.),
                    min_side=self._presence_value('projection', 'min_side_px', 6))
        return ids, boxes

    def _instance_image_coverage(self, obb, frame):
        """Unpadded full-OBB silhouette fraction inside the image rectangle."""
        camera = (obb.corners()-frame.T_map_camera[:3, 3]) @ frame.T_map_camera[:3, :3]
        if not np.isfinite(camera).all():
            return None, 'invalid_projection'
        near = camera[:, 2] <= self._presence_value('projection', 'near_plane_m', .05)
        if near.any():
            return None, 'behind_camera' if near.all() else 'near_plane'
        projected = camera @ frame.K.T
        uv = projected[:, :2]/projected[:, 2:3]
        if not np.isfinite(uv).all():
            return None, 'invalid_projection'
        hull = cv2.convexHull(uv.astype(np.float32))
        area = cv2.contourArea(hull)
        if not np.isfinite(area) or area <= 0:
            return None, 'invalid_projection'
        h, w = frame.rgb.shape[:2]
        rectangle = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)
        inside_area, _ = cv2.intersectConvexConvex(hull, rectangle)
        return float(np.clip(inside_area/area, 0., 1.)), None

    def _reference_prompt_box(self, gid, obb, reference):
        """Reuse exact shrink bounds while immutable reference and box are unchanged."""
        parameters = (self._presence_value('projection', 'reference_min_points', 20),
                      self._presence_value('projection', 'reference_padding_m', .02),
                      self._presence_value('projection', 'reference_min_extent_m', .01))
        # Copy the tiny OBB values into the signature: callers may replace arrays
        # or update geometry in place without changing geometry_version.
        signature = (parameters, tuple((value.dtype.str, value.shape, value.tobytes())
                                       for value in (obb.center, obb.axes, obb.extent)))
        cached = self._projection_box_cache.get(gid)
        if (cached is not None and cached[0]() is reference
                and cached[1]() is reference.points_world and cached[2] == signature):
            return cached[3]
        result = shrink_reference_box(obb, reference.points_world,
                                     min_points=parameters[0], padding=parameters[1],
                                     min_extent=parameters[2])
        if result is obb:
            # The fallback returns its input. Own these tiny arrays so replacing
            # an equal-valued OBB and later mutating the old one cannot poison it.
            result = OBB(obb.center.copy(), obb.axes.copy(), obb.extent.copy())
        self._projection_box_cache[gid] = (weakref.ref(reference),
                                           weakref.ref(reference.points_world), signature, result)
        return result

    def _relaxed_reference_fallback(self, selection):
        return (selection.get('fallback', False)
                and selection.get('check_path', self._presence_value(
                    'reference', 'fallback_check_mode', 'relaxed')) == 'relaxed')

    def _active_immediate_reference(self, instance, timestamp_ns=None):
        settings = self.cfg.get('immediate_reference', {})
        ref = getattr(instance, 'immediate_reference', None)
        if not settings.get('enabled', True) or ref is None:
            return None
        if timestamp_ns is None:
            timestamp_ns = getattr(self._projection_frame, 'timestamp_ns', None)
        if (timestamp_ns is None or ref.source_timestamp_ns is None
                or timestamp_ns < ref.source_timestamp_ns):
            return None
        return ref

    def _update_immediate_reference(self, instance, observation):
        """Independent historical identity permits one-frame learning, never a chain of self-matches."""
        validation = observation.reference_validation
        ref = observation.reference
        method = observation.association_method
        if (not self.cfg.get('immediate_reference', {}).get('enabled', True)
                or method not in ('current_mask', 'geometry')
                or not observation.qualified or not ref.qualified
                or not validation.get('identity')
                or (method == 'current_mask' and not validation.get('consensus'))
                or validation.get('conflict') or validation.get('depth_reliable') is not True
                or validation.get('historical_volume_support', 0.) < self.cfg.get(
                    'immediate_reference', {}).get('min_volume_support', .80)
                or self.reference_policy.metrics(ref)['depth_agreement'] < self.reference_policy.settings['min_depth_agreement']):
            return False
        # Close support surfaces alone do not disqualify this independently matched
        # view. Full-gallery admission retains its stricter foreign-surface guard.
        instance.immediate_reference = ref
        instance.immediate_reference_evidence = dict(action='committed',
            source_frame_id=ref.source_frame_id, source_timestamp_ns=ref.source_timestamp_ns,
            reason='trusted_current_mask' if method == 'current_mask' else 'trusted_geometry',
            foreign_fraction=validation.get('foreign_fraction', 0.))
        return True

    def _reference_for_view(self, instance, camera, selection=None):
        direction = camera-instance.bbox.center
        distance = np.linalg.norm(direction)
        eligible, available = [], []
        immediate = self._active_immediate_reference(instance)
        references = instance.references + ([immediate] if immediate is not None else [])
        for index, ref in enumerate(references):
            if (not len(ref.points_world) or not ref.has_finite_points()
                    or not np.isfinite(ref.camera_world).all()):
                continue
            old = ref.camera_world-instance.bbox.center
            old_distance = np.linalg.norm(old)
            cosine = float(np.clip(direction @ old / max(distance*old_distance, 1e-8), -1., 1.))
            ratio = float(distance/max(old_distance, 1e-8))
            failures = []
            if not ref.qualified:
                failures.append('unqualified_reference')
            if len(ref.points_world) < self._presence_value('reference', 'min_points', 20):
                failures.append('insufficient_reference_points')
            if cosine < np.cos(np.deg2rad(self._presence_value('reference', 'max_view_angle_deg', 40))):
                failures.append('view_angle')
            if not (self._presence_value('reference', 'min_distance_ratio', .5) <= ratio
                    <= self._presence_value('reference', 'max_distance_ratio', 2.)):
                failures.append('distance_ratio')
            item = (cosine, self.reference_policy.rank(ref), index, ref, ratio, failures)
            available.append(item)
            if not failures:
                eligible.append(item)
        pool = eligible or available
        if not pool:
            if selection is not None:
                selection.update(fallback=False, reason='no_usable_reference')
            return None
        now = getattr(self._projection_frame, 'timestamp_ns', None)
        stale = (immediate is not None and now is not None
                 and now-immediate.source_timestamp_ns > self.cfg.get(
                     'immediate_reference', {}).get('stale_after_sec', 5.)*1e9)
        # Keep old measurements. A stale slot pays a modest direction penalty,
        # so a substantially better camera direction can still win selection.
        def priority(item):
            return item[0] - (.04 if stale and item[3] is immediate else 0.)
        best_priority = max(priority(item) for item in pool)
        best = max((item for item in pool if priority(item) >= best_priority-1e-4), key=lambda item:item[1])
        cosine, _, index, reference, ratio, failures = best
        if selection is not None:
            selection.update(fallback=not bool(eligible), reference_index=index,
                             reference_kind='immediate' if reference is immediate else 'trusted',
                             immediate_stale=bool(stale),
                             reason='nearest_direction_fallback' if not eligible else 'compatible_reference',
                             view_angle_deg=float(np.rad2deg(np.arccos(cosine))),
                             distance_ratio=ratio, failed_conditions=failures,
                             check_path=self._presence_value('reference', 'fallback_check_mode', 'relaxed')
                                 if not eligible else 'standard')
            selection['depth_tightening_skipped'] = self._relaxed_reference_fallback(selection)
        return reference

    def _thin_plane_depth_conflict(self, instance, reference, frame, geometry,
                                   mask, score, x, y, tolerance, thresholds):
        """Withhold clearance for a masked oblique thin surface still in its volume.

        Axial depth error is amplified at grazing wall views. This is only a
        negative-evidence veto: no presence confirmation, identity or learning.
        Thick volumes and front-facing surfaces cannot use this exception.
        """
        if (not thresholds['depth_conflict_guard'] or instance.bbox_truncated
                or score is None or score < thresholds['presence_min_sam_score']):
            return False
        box = instance.bbox
        axis = int(np.argmin(box.extent))
        thickness = box.extent[axis]
        depth_tolerance = float(np.median(tolerance))
        if (thickness > depth_tolerance
                or 4*thickness > np.min(np.delete(box.extent, axis))):
            return False
        normal = box.axes[axis]
        view = box.center-frame.T_map_camera[:3, 3]
        if abs(float(view @ normal)) >= .5*np.linalg.norm(view):
            return False
        plane = reference.points_world @ normal
        if not np.isfinite(plane).all() or np.ptp(plane) > depth_tolerance:
            return False
        margin = min(self._value('surface_bbox_margin_m', .05), depth_tolerance)
        support = mask[y, x] & box.inside(geometry.world[y, x], margin=margin)
        if (int(support.sum()) < thresholds['min_remaining_points']
                or float(support.mean()) < thresholds['conflict_mask_ratio']):
            return False
        cell = thresholds['support_cell_size_px']
        columns = (mask.shape[1]+cell-1)//cell
        cells = _count_support_cells((y[support]//cell)*columns+x[support]//cell)
        return cells >= thresholds['min_remaining_support_cells']

    def _check(self, instance, frame, geometry, mask, feature, sam_score, *, reference=None, use_immediate=True):
        gid = instance.global_id
        immediate = self._active_immediate_reference(instance, frame.timestamp_ns) if use_immediate else None
        similarity = appearance(feature, instance.references + ([immediate] if immediate is not None else []))
        selection = {}
        if reference is not None:
            ref = reference
        elif self._projection_frame is frame and gid in self._projection_references:
            ref = self._projection_references[gid]
            selection = getattr(self, '_projection_reference_selection', {}).get(gid, {}).copy()
        else:
            ref = self._reference_for_view(instance, frame.T_map_camera[:3,3], selection)
        thresholds = self._check_thresholds()
        score = float(sam_score) if np.isfinite(sam_score) else None
        result = GlobalCheckResult(gid, 'unknown', 'no_compatible_reference', similarity=similarity,
                                   sam_score=score, thresholds=thresholds, reference_selection=selection)
        if ref is None:
            return result
        h,w = mask.shape
        projection = self._reference_projector.project(
            frame, ref, self._presence_value('projection', 'near_plane_m', .05), (h, w))
        if not len(projection.projected_pixels):
            result.projected_points = 0
            result.reason = 'reference_outside_image'
            return result
        color_projection = None
        if (thresholds['presence_color_enabled'] and ref.point_rgb is not None
                and np.shape(ref.point_rgb) == (len(ref.points_world), 3)):
            zbuffer = np.full(h*w, np.inf, dtype=projection.expected.dtype)
            zbuffer[projection.pixels] = projection.expected
            color_projection = (projection.projected_pixels, projection.depths,
                                projection.point_indices, zbuffer)
        pixels = projection.pixels
        uv, expected = np.column_stack((pixels%w, pixels//w)), projection.expected
        result.projected_points = len(uv)
        x,y = uv.T
        observed = geometry.depth_m[y,x]
        tolerance = (self._presence_value('evidence', 'depth_tolerance_m', .06)
                     + self._presence_value('evidence', 'depth_relative_tolerance', .02)*expected)
        # Filtered depth is authoritative; raw depth does not gate presence evidence.
        usable_depth = np.isfinite(observed) & (observed > self._presence_value('evidence', 'min_depth_m', .1))
        maximum = self._presence_value('evidence', 'max_depth_m', None)
        if maximum is not None:
            usable_depth &= observed <= maximum
        result.valid_points = int(usable_depth.sum())
        result.valid_fraction = float(usable_depth.mean())
        cell = thresholds['support_cell_size_px']
        result.support_cells = _count_support_cells((y[usable_depth]//cell)*((w+cell-1)//cell)+x[usable_depth]//cell)
        if (result.valid_points < thresholds['min_depth_points']
                or result.valid_fraction < thresholds['min_valid_fraction']):
            result.reason = 'insufficient_depth'
            return result
        x,y,expected,observed,tolerance = (x[usable_depth],y[usable_depth],expected[usable_depth],
                                          observed[usable_depth],tolerance[usable_depth])
        # Require spatially distributed support, not a few pixels on one edge.
        if result.support_cells < thresholds['min_support_cells']:
            result.reason = 'concentrated_support'
            return result
        delta = observed-expected
        same = np.abs(delta)<=tolerance
        nearer = delta < -tolerance
        farther = delta > tolerance
        result.same_ratio = float((same & mask[y,x]).mean())
        result.nearer_ratio = float(nearer.mean())
        result.farther_ratio = float(farther.mean())
        remaining = ~nearer
        result.remaining_points = int(remaining.sum())
        result.remaining_support_cells = _count_support_cells((y[remaining]//cell)*((w+cell-1)//cell)+x[remaining]//cell)
        if result.remaining_points:
            result.remaining_same_ratio = float((same & mask[y,x])[remaining].mean())
            result.remaining_farther_ratio = float(farther[remaining].mean())
        if self._relaxed_reference_fallback(selection):
            masked = mask[y, x]
            masked_count = int(masked.sum())
            mask_cells = _count_support_cells((y[masked]//cell)*((w+cell-1)//cell)+x[masked]//cell)
            result.reason = 'fallback_insufficient_mask_support'
            if (masked_count < thresholds['min_remaining_points']
                    or mask_cells < thresholds['min_remaining_support_cells']):
                return result
            loose_tolerance = (thresholds['fallback_depth_tolerance_m']
                               + thresholds['fallback_depth_relative_tolerance']*expected[masked])
            result.fallback_depth_ratio = float((np.abs(observed[masked]-expected[masked]) <= loose_tolerance).mean())
            if similarity is None or similarity < thresholds['fallback_presence_similarity']:
                result.reason = 'fallback_appearance_mismatch'
            elif result.fallback_depth_ratio < thresholds['fallback_depth_ratio']:
                result.reason = 'fallback_depth_mismatch'
            else:
                result.decision, result.reason = 'present', 'fallback_depth_and_appearance'
            if result.decision != 'present' and self._color_presence(
                    frame, ref, result, mask, (x, y, same, remaining), color_projection):
                result.decision, result.reason = 'present', 'depth_and_color'
            return result
        # The strict upper boundary permits an attempt at exactly 80% occlusion.
        if result.nearer_ratio > thresholds['occlusion_ratio']:
            result.decision, result.reason = 'occluded', 'foreground_depth'
            return result
        fallback = ('occluded' if result.nearer_ratio >= thresholds['occlusion_fallback_ratio'] else 'unknown')
        if result.remaining_points < thresholds['min_remaining_points']:
            result.decision, result.reason = fallback, 'insufficient_remaining_depth'
            return result
        if result.remaining_support_cells < thresholds['min_remaining_support_cells']:
            result.decision, result.reason = fallback, 'concentrated_remaining_support'
            return result
        if (result.remaining_same_ratio >= thresholds['presence_ratio']
              and similarity is not None and similarity >= thresholds['presence_similarity']
              and score is not None and score >= thresholds['presence_min_sam_score']):
            result.decision, result.reason = 'present', 'depth_and_appearance'
        elif self._color_presence(frame, ref, result, mask, (x, y, same, remaining), color_projection):
            result.decision, result.reason = 'present', 'depth_and_color'
        elif result.remaining_farther_ratio >= thresholds['absence_ratio']:
            # A bounded, distributed mask at a nearby depth contradicts clearance.
            # This veto never confirms presence, moves geometry or learns appearance.
            nearby = (mask[y,x] & (np.abs(delta) <= thresholds['conflict_depth_tolerance_m']
                      + thresholds['conflict_depth_relative_tolerance']*expected))
            result.nearby_mask_ratio = float(nearby.mean())
            nearby_cells = _count_support_cells((y[nearby]//cell)*((w+cell-1)//cell)+x[nearby]//cell)
            if (thresholds['depth_conflict_guard']
                    and similarity is not None and similarity >= thresholds['presence_similarity']
                    and score is not None and score >= thresholds['presence_min_sam_score']
                    and result.nearby_mask_ratio >= thresholds['conflict_mask_ratio']
                    and int(nearby.sum()) >= thresholds['min_remaining_points']
                    and nearby_cells >= thresholds['min_remaining_support_cells']):
                result.decision, result.reason = 'unknown', 'appearance_depth_conflict'
            # Masked foreground cannot veto clearance of the remaining rays.
            elif self._thin_plane_depth_conflict(instance, ref, frame, geometry,
                                                 mask, score, x[farther], y[farther],
                                                 tolerance[farther], thresholds):
                result.decision, result.reason = 'unknown', 'thin_plane_depth_conflict'
            else:
                raw_depth = (getattr(self, '_projection_raw_depth', None)
                             if self._projection_frame is frame else None)
                if raw_depth is None:
                    raw_depth = getattr(frame, 'depth_m', None)
                joint = self.depth_reliability.joint_clearance(
                    expected, observed, None if raw_depth is None else raw_depth[y, x],
                    y*w+x, w, projected_count=result.projected_points, thresholds=thresholds)
                for name, value in joint.items():
                    setattr(result, name, value)
                if result.depth_joint_clearance:
                    result.decision, result.reason = 'negative', 'raw_and_filtered_surface_cleared'
                else:
                    result.decision = ('occluded' if result.depth_joint_reason in (
                        'joint_foreground_depth', 'joint_occlusion_fallback') else 'unknown')
                    result.reason = result.depth_joint_reason
                    result.depth_learning_blocked = True
        elif (similarity is not None and similarity < thresholds['absence_similarity']
              and score is not None and score >= thresholds['absence_min_sam_score']
              and fallback == 'unknown'):
            # A reliable replacement/background mask can invalidate identity even
            # when its depth is unchanged. Missing/occluded/small masks cannot.
            masked = remaining & mask[y, x]
            result.remaining_mask_ratio = float(masked.sum() / result.remaining_points)
            mask_cells = _count_support_cells((y[masked]//cell)*((w+cell-1)//cell)+x[masked]//cell)
            if (result.remaining_mask_ratio >= thresholds['presence_ratio']
                    and int(masked.sum()) >= thresholds['min_remaining_points']
                    and mask_cells >= thresholds['min_remaining_support_cells']):
                result.decision, result.reason = 'negative', 'appearance_mismatch'
            else:
                result.reason = 'insufficient_appearance_mask'
        else:
            result.decision = fallback
            result.reason = ('partial_occlusion_weak_evidence' if fallback == 'occluded'
                             else 'conflicting_or_weak_evidence')
        if result.decision == 'negative':
            # A camera-facing historical surface cannot prove removal from an
            # incompatible direction. Apply this to explicit review references
            # too, so the second check cannot bypass the same constraint.
            single_view = copy.copy(instance)
            single_view.references = [ref]
            single_view.immediate_reference = None
            compatibility = {}
            self._reference_for_view(single_view, frame.T_map_camera[:3, 3], compatibility)
            if compatibility.get('fallback') or compatibility.get('reason') == 'no_usable_reference':
                result.reference_selection['negative_veto'] = dict(
                    reason='incompatible_reference',
                    view_angle_deg=compatibility.get('view_angle_deg'),
                    distance_ratio=compatibility.get('distance_ratio'))
                result.decision, result.reason = 'unknown', 'incompatible_reference_negative'
        return result

    def _color_presence(self, frame, reference, result, mask, support, projection):
        """Alternative positive evidence: corresponding visible surface colors.

        Colors belong to the very same nearest historical points as the depth
        z-buffer. Compare only same-depth pixels in the current SAM mask.
        """
        thresholds = result.thresholds
        if (not thresholds['presence_color_enabled'] or projection is None
                or result.sam_score is None or result.sam_score < thresholds['presence_min_sam_score']
                or result.nearer_ratio > thresholds['occlusion_ratio']
                or result.remaining_points < thresholds['min_remaining_points']
                or result.remaining_support_cells < thresholds['min_remaining_support_cells']
                or result.remaining_same_ratio < thresholds['presence_color_ratio']):
            return False
        x, y, same, remaining = support
        selected = same & remaining & mask[y, x]
        selected_x, selected_y = x[selected], y[selected]
        flat, depth, source, zbuffer = projection
        front = depth == zbuffer[flat]
        # Resolve equal-depth ties deterministically to the first source point.
        lookup = np.full(zbuffer.shape, len(reference.points_world), dtype=np.intp)
        np.minimum.at(lookup, flat[front], source[front])
        historical = reference.point_rgb[lookup[selected_y*mask.shape[1]+selected_x]]
        current = frame.rgb[selected_y, selected_x]
        colors = np.stack((historical, current)).astype(np.float32)/255.
        lab = cv2.cvtColor(colors, cv2.COLOR_RGB2LAB)
        delta_e = np.linalg.norm(lab[0]-lab[1], axis=1)
        matching = delta_e <= thresholds['presence_color_max_delta_e']
        result.color_compared_points = len(delta_e)
        result.color_match_points = int(matching.sum())
        result.color_match_ratio = float(matching.mean())
        result.remaining_color_ratio = result.color_match_points/result.remaining_points
        result.color_mean_delta_e = float(delta_e.mean())
        return result.color_match_ratio >= thresholds['presence_color_match_ratio']

    def check_globals(self, frame, geometry, ids, masks, features, scores):
        self.current_association.cache(frame, geometry, ids, masks, scores)
        for row, gid in enumerate(ids):
            instance = self.globals[gid]
            result = self._check(instance, frame, geometry, masks[row], features[row], scores[row])
            immediate = self._active_immediate_reference(instance, frame.timestamp_ns)
            if immediate is not None and result.decision == 'negative':
                selected = self._projection_references.get(gid)
                other = copy.copy(instance)
                other.immediate_reference = None
                if selected is immediate:
                    other_ref = self._reference_for_view(other, frame.T_map_camera[:3, 3])
                else:
                    other.references = [immediate]
                    other_ref = immediate
                supporting = (self._check(other, frame, geometry, masks[row], features[row], scores[row],
                                          reference=other_ref, use_immediate=False)
                              if other_ref is not None else None)
                result.reference_selection['negative_review'] = dict(
                    other_kind='trusted' if selected is immediate else 'immediate',
                    decision=supporting.decision if supporting is not None else 'unknown',
                    reason=supporting.reason if supporting is not None else 'no_usable_reference')
                # Only two agreeing negative checks may accumulate absence.
                # Reuse the same mask/features: no additional model calls.
                if supporting is None or supporting.decision != 'negative':
                    result.decision, result.reason = 'unknown', 'immediate_reference_conflict'
            diagnostics = getattr(self, '_depth_reliability_diagnostics', {}).get(gid)
            if diagnostics is not None:
                checked_in_check = result.depth_joint_checked
                for name, value in diagnostics.items():
                    if name.startswith('depth_'):
                        # The proposed negative was checked on its exact projection.
                        if checked_in_check and name.startswith(('depth_joint_', 'depth_raw_', 'depth_filtered_')):
                            continue
                        setattr(result, name, value)
                result.thresholds.update(self.depth_reliability.settings)
            if result.depth_learning_blocked:
                # Clearance may contribute absence evidence, never presence or learning.
                # _check has already applied the existing appearance/thin-plane vetoes.
                if result.reason == 'raw_and_filtered_surface_cleared':
                    pass  # Joint clearance permits absence evidence while learning stays frozen.
                elif result.depth_joint_checked and not result.depth_joint_clearance:
                    pass  # Preserve the exact raw/filtered rejection reason.
                elif result.decision == 'present':
                    result.decision, result.reason = 'unknown', 'appearance_depth_conflict'
                elif result.reason not in ('incompatible_reference_negative', 'immediate_reference_conflict', 'appearance_depth_conflict', 'thin_plane_depth_conflict',
                                           'foreground_depth'):
                    result.decision, result.reason = 'unknown', 'unreliable_depth_refinement'
            self.check_results[gid] = result
        # Keep geometry alive only until update; no state or gallery mutation here.
        self._joint_context = (frame, geometry)

    def _commit_presence(self, frame):
        if self._projection_frame is not frame:
            return
        for gid, result in self.check_results.items():
            instance = self.globals.get(gid)
            if instance is None:
                continue
            instance.last_check_ns = int(frame.timestamp_ns)
            if result.reason in ('outside_or_tiny', 'reference_outside_image', 'insufficient_image_coverage',
                                 'behind_camera'):
                instance.visibility = 'out_of_view'
            else:
                instance.visibility = ('occluded' if result.decision == 'occluded' else
                                   'visible' if result.decision in ('present','negative') else 'insufficient')
            if result.decision == 'present':
                instance.position_state = 'present'
                instance.negative_count = 0
                instance.last_negative_ns = 0
                instance.last_confirmed_ns = int(frame.timestamp_ns)
            elif result.reason in ('incompatible_reference_negative', 'immediate_reference_conflict', 'appearance_depth_conflict', 'thin_plane_depth_conflict', 'joint_mask_conflict',
                                  'joint_identity_uncertain'):
                instance.position_state = 'uncertain'
                instance.negative_count = 0
                instance.last_negative_ns = 0
            elif result.decision == 'negative':
                gap = (frame.timestamp_ns-instance.last_negative_ns)/1e9
                if gap > self._presence_value('state', 'negative_max_gap_sec', 3.):
                    instance.negative_count = 0
                if not instance.last_negative_ns or gap >= self._presence_value('state', 'evidence_interval_sec', .2):
                    instance.negative_count += 1
                    instance.last_negative_ns = int(frame.timestamp_ns)
                instance.position_state = ('absent' if instance.negative_count >= self._presence_value('state', 'absence_checks', 3)
                                           else 'uncertain')
            # Unknown/occlusion never contribute negative evidence or learn appearance.

    def _joint_review(self, frame, observations, instances, matches, blocked_pairs, excluded):
        """Reconcile H/P/O before presence, deletion, identity or reference learning."""
        context = getattr(self, '_joint_context', None)
        if context is None or context[0] is not frame:
            return
        geometry = context[1]
        policy = self.reference_policy.settings
        assigned = {i: j for i, j in matches}
        matched = {j: i for i, j in matches}
        for j, instance in enumerate(instances):
            result = self.check_results.get(instance.global_id)
            if result is None:
                continue
            initial_decision, initial_reason = result.decision, result.reason
            if result.depth_learning_blocked or result.reason in BLOCKED_DEPTH_REASONS:
                if j in matched:
                    blocked_pairs.add((matched[j], j))
                result.joint_evidence = dict(observations=[], initial_decision=initial_decision,
                    initial_reason=initial_reason, negative_rescued=False, reference_update_blocked=True)
                self.reference_policy.reject(instance, 'unreliable_depth')
                continue
            anchor = self.reference_policy.anchor(instance)
            related = []
            for i, obs in enumerate(observations):
                if i in excluded or (i in assigned and assigned[i] != j):
                    continue
                radius = self._value('match_distance_m', .12)+self._value('match_size_fraction', .25)*max(
                    np.linalg.norm(obs.bbox_world.extent), np.linalg.norm(instance.bbox.extent))
                relation = self.current_association.relation(obs, instance, radius)
                if i != matched.get(j) and not (relation.get('conflict') and relation.get('iou', 0) > 0):
                    continue
                # Re-evaluate the observation against pre-frame history, not against P
                # or a pending view. P/O consensus is never two independent votes.
                history_instance = copy.copy(instance)
                history_instance.references = [anchor] if anchor is not None else instance.references
                score = obs.segmentation_score
                history = self._check(history_instance, frame, geometry, obs.mask,
                                      obs.reference.feature, score if score is not None else 0.,
                                      reference=anchor, use_immediate=False)
                identity = history.decision == 'present'
                # A complementary view needs a distributed bridge to history,
                # not coverage of most of the previous camera-facing surface.
                bridge = False
                if not identity and history.decision not in ('negative',) and anchor is not None:
                    _, same = self.reference_policy.view_distances([anchor, obs.reference], instance.bbox.center)
                    if (not same[0, 1] and obs.qualified and obs.support_ratio >= .8
                            and self.reference_policy.similarity(anchor, obs.reference) >= .8):
                        new, _ = self.reference_policy.sample(obs.reference)
                        old, _ = self.reference_policy.sample(anchor)
                        if len(old) and len(new):
                            overlap = np.isfinite(cKDTree(old).query(new,
                                distance_upper_bound=self._surface_match_value('distance_m', .05))[0])
                            shared = new[overlap]
                            # Reject a tiny contact patch between neighbouring objects.
                            spread = (np.linalg.norm(np.ptp(shared, axis=0)) if len(shared) else 0.)
                            bridge = (len(shared) >= self._surface_match_value('min_points', 20)
                                      and overlap.mean() >= policy['min_bridge_coverage']
                                      and spread >= .2*np.linalg.norm(instance.bbox.extent))
                identity = bool(identity or bridge)
                conflict = bool(relation.get('conflict'))
                related.append(dict(observation_index=obs.local_index, relation=relation,
                                    history_decision=history.decision, history_reason=history.reason,
                                    complementary_bridge=bool(bridge)))
                if conflict:
                    blocked_pairs.add((i, j))
                if i == matched.get(j):
                    foreign = self._foreign_surface_fraction(obs, instance, instances)
                    consensus = (relation.get('reliable', False)
                                 and relation.get('observation_coverage', 0.) >= policy['min_mask_coverage']
                                 and relation.get('global_coverage', 0.) >= policy['min_mask_coverage'])
                    sampled, _ = self.reference_policy.sample(obs.reference)
                    volume_support = float(instance.bbox.inside(sampled, margin=.05).mean()) if len(sampled) else 0.
                    clipped_growth = False
                    if instance.bbox_truncated and anchor is not None:
                        retained, _ = self.reference_policy._coverage(anchor, obs.reference)
                        clipped_growth = (retained >= .95
                                          and self.reference_policy.similarity(anchor, obs.reference) >= .8)
                    obs.reference_validation = dict(identity=bool(identity), conflict=conflict,
                        historical_volume_support=volume_support,
                        consensus=bool(consensus), foreign_fraction=foreign,
                        depth_reliable=not result.depth_learning_blocked,
                        # New surfaces require history, current agreement and no neighbour ownership.
                        new_surface_verified=bool(identity and consensus
                                                  and foreign < policy['max_foreign_surface_fraction']
                                                  and (volume_support >= policy['min_volume_support'] or clipped_growth)))
                if conflict:
                    result.decision = 'present' if identity and i == matched.get(j) else 'unknown'
                    result.reason = 'joint_observation_supported' if result.decision == 'present' else 'joint_mask_conflict'
                elif identity and i == matched.get(j):
                    result.decision, result.reason = 'present', 'joint_history_supported'
            result.joint_evidence = dict(observations=related,
                initial_decision=initial_decision, initial_reason=initial_reason,
                negative_rescued=bool(initial_decision == 'negative' and result.decision == 'present'),
                reference_update_blocked=any(pair[1] == j for pair in blocked_pairs))
            if result.joint_evidence['reference_update_blocked']:
                self.reference_policy.reject(instance, 'joint_evidence_conflict')
                # Even when no pair was assigned, a contradictory observation
                # must freeze this instance's history and geometry learning.
                if j in matched:
                    blocked_pairs.add((matched[j], j))

    def _foreign_surface_fraction(self, observation, instance, instances):
        points, _ = self.reference_policy.sample(observation.reference)
        if not len(points):
            return 0.
        foreign = np.zeros(len(points), bool)
        tolerance = self._surface_match_value('distance_m', .05)
        for other in instances:
            if other is instance or other.position_state == 'absent':
                continue
            # Cheap box rejection before bounded nearest-neighbour queries.
            candidates = other.bbox.inside(points, margin=tolerance)
            if not candidates.any():
                continue
            anchor = self.reference_policy.anchor(other)
            if anchor is None:
                continue
            old, _ = self.reference_policy.sample(anchor)
            if len(old):
                indices = np.flatnonzero(candidates)
                foreign[indices] |= np.isfinite(cKDTree(old).query(
                    points[indices], distance_upper_bound=tolerance)[0])
        return float(foreign.mean())

    def _admit_fallback_view(self, instance, frame, geometry, mask, feature, sam_score):
        """Bypass only temporal confirmation; retain normal spatial/admission rules."""
        feature = normalized(feature)
        left, top, width, height = cv2.boundingRect(np.asarray(mask, np.uint8))
        points, y, x = geometry.sample(mask, stride=int(self._value('surface_point_stride', 2)),
            minimum=.1, maximum=7., world=True, bounds=(left, top, width, height))
        depth_points = len(points)
        inside = instance.bbox.inside(points, margin=self._value('surface_bbox_margin_m', .05))
        support = float(inside.mean()) if depth_points else 0.
        points, y, x = points[inside], y[inside], x[inside]
        minimum = max(int(self._value('min_depth_points', 20)),
                      int(self._presence_value('reference', 'min_points', 20)))
        if (feature is None or len(points) < minimum
                or support < self._value('min_geometry_support', .5)):
            return self.reference_policy.reject(instance, 'insufficient_geometry_support')
        limit = self._value('max_surface_points', 512)
        if limit is not None and len(points) > limit:
            indices = np.linspace(0, len(points)-1, limit, dtype=int)
            points, y, x = points[indices], y[indices], x[indices]
        rgb = frame.rgb[y, x] if self._value('store_reference_rgb', True) else None
        truncated = bool(left <= 1 or top <= 1 or left+width >= mask.shape[1]-1
                         or top+height >= mask.shape[0]-1)
        quality = support
        box = OBB(instance.bbox.center.copy(), instance.bbox.axes.copy(), instance.bbox.extent.copy())
        reference = ReferenceView(feature, points, frame.T_map_camera[:3, 3].copy(),
            quality, True, rgb, int(frame.frame_id), int(frame.timestamp_ns), box, truncated)
        reference._finite_points_source = weakref.ref(points)
        observation = Observation(int(frame.frame_id), int(frame.timestamp_ns), -1, [],
            np.array([left, top, left+width, top+height], np.float32), box, mask, reference,
            depth_points, support, truncated, True)
        reference.metrics = dict(depth_validity=1., geometry_support=support,
                                 completeness=float(not truncated), resolution=min(1., min(width, height)/64.))
        admitted = self._add_reference(instance, observation, confirmed=True)
        if admitted:
            instance.reference_evidence.update(reason='checked_fallback_view',
                admission_reason=instance.reference_evidence.get('reason'),
                source_frame_id=int(frame.frame_id), geometry_support=support)
        return admitted

    def _sample_surface_points(self, reference):
        """Bound matching/proof samples without changing stored XYZ/RGB arrays."""
        cache, order, key = self._surface_sample_cache, self._surface_tree_lru, id(reference)
        limit = int(self._surface_match_value('max_points', 2048))
        voxel_size = self._surface_match_value('voxel_size_m', .02)
        signature = (id(reference.points_world), limit, voxel_size)
        previous = cache.get(key)
        # Source weak identity also rejects address reuse after replacement/GC.
        # Reference arrays are immutable after attachment; no content hashing
        # or strong reference owner is added to this cache.
        if previous is not None and (len(previous) != 5 or previous[4]() is not reference.points_world):
            cache.pop(key)
            order.pop(key, None)
            previous = None
        if previous is not None and previous[0]() is reference and previous[1] == signature:
            return previous[2]
        points = reference.points_world
        if not reference.has_finite_points():
            points = points[np.isfinite(points).all(axis=1)]
        # Dense masks can store unlimited points; bound the voxel sort as well.
        if len(points) > 4*limit:
            points = points[np.linspace(0, len(points)-1, 4*limit, dtype=int)]
        if len(points):
            voxels = np.ascontiguousarray(
                np.floor(points / voxel_size), dtype=np.int64)
            indices = _first_voxel_indices(voxels)
            points = points[indices]
        if len(points) > limit:
            points = points[np.linspace(0, len(points)-1, limit, dtype=int)]
        points.flags.writeable = False
        order.pop(key, None)

        def collected(dead, key=key, cache=cache, order=order):
            current = cache.get(key)
            if current is not None and current[0] is dead:
                cache.pop(key)
            if order.get(key) is dead:
                order.pop(key)

        def source_collected(dead, key=key, cache=cache, order=order):
            current = cache.get(key)
            if current is not None and len(current) == 5 and current[4] is dead:
                cache.pop(key)
                order.pop(key, None)

        # One mapping thread owns this manager. Callbacks retain only these
        # dictionaries, never the manager, ReferenceView, or source ndarray.
        cache[key] = (weakref.ref(reference, collected), signature, points, None,
                      weakref.ref(reference.points_world, source_collected))
        return points

    def _matching_surface(self, reference, cache):
        key = id(reference)
        if key in cache:
            return cache[key]
        points = self._sample_surface_points(reference)
        entry = self._surface_sample_cache[key]
        order = self._surface_tree_lru
        stored = entry[3]
        reusable = (entry[0]() is reference and stored is not None
                    and stored[0] is points)
        tree = stored[1] if reusable else None
        if tree is not None:
            order.move_to_end(key)
        else:
            if stored is not None:
                order.pop(key, None)
                self._surface_sample_cache[key] = (*entry[:3], None, entry[4])
            tree = cKDTree(points)
            if len(points) <= self._SURFACE_TREE_POINT_LIMIT and self._SURFACE_TREE_LIMIT > 0:
                while len(order) >= self._SURFACE_TREE_LIMIT:
                    victim, owner = order.popitem(last=False)
                    previous = self._surface_sample_cache.get(victim)
                    if previous is not None and previous[0] is owner:
                        self._surface_sample_cache[victim] = (*previous[:3], None, previous[4])
                self._surface_sample_cache[key] = (*entry[:3], (points, tree), entry[4])
                order[key] = entry[0]
        cache[key] = points, tree
        return cache[key]

    def _surface_score(self, observation, instance, cache, evidence=None):
        """Recover box jitter/partial views only with paired appearance and real surface overlap."""
        feature = normalized(observation.reference.feature)
        if evidence is not None:
            evidence.update(reason='disabled_or_missing_feature', references=[])
        if not self._surface_match_value('enabled', True) or feature is None:
            return None
        a, b = observation.bbox_world, instance.bbox
        # Broad phase only: overlapping object volumes may have displaced predicted centres.
        reach = self._value('match_distance_m', .12) + .5*(np.linalg.norm(a.extent)+np.linalg.norm(b.extent))
        if evidence is not None:
            evidence.update(reason='center_distance', reach_m=float(reach))
        if np.linalg.norm(a.center-b.center) > reach:
            return None
        minimum = int(self._surface_match_value('min_points', 20))
        points, tree = self._matching_surface(observation.reference, cache)
        if evidence is not None:
            evidence.update(reason='insufficient_observation_samples', sampled_points=len(points))
        if len(points) < minimum:
            return None
        tolerance = self._surface_match_value('distance_m', .05)
        best = None
        if evidence is not None:
            evidence['reason'] = 'no_supported_reference'
        for reference_index, reference in enumerate(instance.references):
            # Appearance and geometry must agree with the SAME historical view.
            similarity = appearance(feature, [reference])
            detail = None
            if evidence is not None:
                detail = dict(reference_index=reference_index, similarity=similarity, reason='appearance')
                evidence['references'].append(detail)
            if similarity is None or similarity < self._surface_match_value('min_similarity', .60):
                continue
            old_points, old_tree = self._matching_surface(reference, cache)
            if detail is not None:
                detail.update(reason='insufficient_reference_samples', sampled_points=len(old_points))
            if len(old_points) < minimum:
                continue
            forward = np.isfinite(old_tree.query(points, distance_upper_bound=tolerance)[0])
            reverse = np.isfinite(tree.query(old_points, distance_upper_bound=tolerance)[0])
            if detail is not None:
                detail.update(reason='insufficient_overlap_points', forward_matches=int(forward.sum()),
                              reverse_matches=int(reverse.sum()), forward_coverage=float(forward.mean()),
                              reverse_coverage=float(reverse.mean()))
            if min(int(forward.sum()), int(reverse.sum())) < minimum:
                continue
            low, high = sorted((float(forward.mean()), float(reverse.mean())))
            if detail is not None:
                detail['reason'] = 'coverage'
            ordinary = (high >= self._surface_match_value('min_coverage', .75)
                        and low >= self._surface_match_value('min_reverse_coverage', .20))
            # A clipped first view can cover much less than 20% of the full object.
            # Permit growth only when essentially its ENTIRE historical surface
            # and volume are contained in the new observation, with stronger RGB
            # identity. A small shared contact patch between neighbors cannot pass.
            expansion = False
            if (instance.bbox_truncated
                    and similarity >= max(.75, self._surface_match_value('min_similarity', .60))
                    and a.inside(b.corners(), margin=.05).mean() >= .75
                    and np.prod(a.extent) > np.prod(b.extent)
                    and np.max(np.sort(a.extent)/np.sort(b.extent)) > self._value('stable_size_ratio', 1.3)):
                # A present check can already have learned a larger view while
                # the OBB is still clipped. Test the historical clipped volume's
                # surface, not newly learned points outside that old volume.
                clipped_support = b.inside(old_points, margin=.05)
                clipped_count = int(clipped_support.sum())
                clipped_coverage = float(reverse[clipped_support].mean()) if clipped_count else 0.
                expansion = clipped_count >= minimum and clipped_coverage >= .95
                if detail is not None:
                    detail.update(clipped_support_points=clipped_count,
                                  clipped_support_coverage=clipped_coverage)
            if not ordinary and not expansion:
                continue
            support = float(b.inside(points, margin=.1).mean())
            score = .45*high + .20*low + .25*similarity + .10*support
            if detail is not None:
                detail.update(reason='accepted', box_support=support, score=float(score))
                evidence['reason'] = 'accepted'
                if best is None or score > best:
                    evidence['partial_expansion'] = expansion
            best = score if best is None else max(best, score)
        return best

    def _box_score(self, observation, instance, evidence=None):
        a,b = observation.bbox_world, instance.bbox
        distance = np.linalg.norm(a.center-b.center)
        radius = self._value('match_distance_m', .12)+self._value('match_size_fraction', .25)*np.linalg.norm(b.extent)
        if evidence is not None:
            evidence.update(reason='center_distance', distance_m=float(distance), radius_m=float(radius))
        if distance > radius:
            return None
        lengths_a, lengths_b = np.sort(a.extent), np.sort(b.extent)
        ratio = np.maximum(lengths_a/lengths_b, lengths_b/lengths_a)
        if evidence is not None:
            evidence.update(reason='size_ratio', size_ratios=ratio.tolist())
        if ratio.max() > self._value('max_size_ratio', 1.8):
            return None
        similarity = appearance(observation.reference.feature, instance.references)
        if evidence is not None:
            evidence.update(reason='appearance', similarity=similarity)
        if similarity is not None and similarity < self._value('match_similarity', .70):
            return None
        points = observation.reference.points_world
        support = float(b.inside(points, margin=.1).mean()) if len(points) else 0.
        if evidence is not None:
            evidence.update(reason='box_support', support=support)
        if support < .25 and distance > radius*.4:
            return None
        spatial = 1-distance/radius
        size = 1-float(np.mean(np.log(ratio)))/np.log(self._value('max_size_ratio', 1.8))
        if evidence is not None:
            evidence['reason'] = 'scored'
        return .45*spatial+.15*size+.15*support+.25*(similarity if similarity is not None else 0.)

    def _current_mask_score(self, observation, instance, allow_clearing=False):
        current = {}
        similarity = appearance(observation.reference.feature, instance.references)
        radius = self._value('match_distance_m', .12)+self._value('match_size_fraction', .25)*max(
            np.linalg.norm(observation.bbox_world.extent), np.linalg.norm(instance.bbox.extent))
        score = self.current_association.score(observation, instance, similarity,
            self.check_results.get(instance.global_id), radius, current, step=self._identity_step,
            allow_clearing=allow_clearing)
        return score, current

    def _score(self, observation, instance, surface_cache=None, evidence=None, current_result=None):
        if evidence is not None:
            evidence.update(box={}, surface={'reason': 'not_needed'})
        if isinstance(instance, GlobalInstance):
            score, current = (self._current_mask_score(observation, instance)
                              if current_result is None else current_result)
            if evidence is not None:
                evidence['current_mask'] = current
            if score is not None:
                if evidence is not None:
                    evidence.update(method='current_mask', score=score)
                return score
        score = self._box_score(observation, instance, None if evidence is None else evidence['box'])
        if evidence is not None:
            evidence['box']['score'] = score
        if score is not None and score >= self._value('match_score', .55):
            if evidence is not None:
                evidence.update(method='box', score=score)
            return score
        recovered = self._surface_score(observation, instance,
                                        {} if surface_cache is None else surface_cache,
                                        None if evidence is None else evidence['surface'])
        result = score if recovered is None else max(score if score is not None else -1., recovered)
        if evidence is not None:
            evidence.update(method=('partial_surface' if evidence['surface'].get('partial_expansion') else 'surface')
                            if recovered is not None and (score is None or recovered > score)
                            else 'box' if score is not None else 'rejected', score=result)
        return result

    def _identity_hold_score(self, observation, instance, evidence, promotion=False):
        similarity = appearance(observation.reference.feature, instance.references)
        radius = self._value('match_distance_m', .12)+self._value('match_size_fraction', .25)*np.linalg.norm(
            observation.bbox_world.extent)
        score = self.current_association.hold_score(observation, instance, similarity,
            self.check_results.get(instance.global_id), radius, self._identity_step, evidence, promotion)
        evidence.update(method='identity_hold', score=score)
        return score

    def _contained_surface(self, observation, instance, evidence, *, references=None):
        """Strong geometric evidence that an already matched view is a part."""
        evidence['reason'] = 'not_small_subset'
        a, b = observation.bbox_world, instance.bbox
        if (not self._surface_match_value('enabled', True)
                or not observation.qualified
                or np.prod(a.extent) >= .5*np.prod(b.extent)
                or b.inside(a.corners(), margin=.05).mean() < .75):
            return False
        points = self._sample_surface_points(observation.reference)
        minimum = int(self._surface_match_value('min_points', 20))
        evidence.update(reason='insufficient_surface', sampled_points=len(points), references=[])
        if len(points) < minimum:
            return False
        for index, reference in enumerate(instance.references if references is None else references):
            similarity = appearance(observation.reference.feature, [reference])
            if (not reference.qualified or similarity is None
                    or similarity < max(.80, self._surface_match_value('min_similarity', .60))):
                continue
            old_points = self._sample_surface_points(reference)
            if len(old_points) < minimum:
                continue
            coverage = float(np.isfinite(cKDTree(old_points).query(points,
                distance_upper_bound=self._surface_match_value('distance_m', .05))[0]).mean())
            detail = dict(reference_index=index, similarity=similarity, coverage=coverage)
            evidence['references'].append(detail)
            if coverage >= .95:
                # A thinner predicted box alone does not make the measured
                # surface a part. The historical surface must actually extend
                # beyond this view; otherwise keep its independent support.
                reverse_coverage = float(np.isfinite(cKDTree(points).query(old_points,
                    distance_upper_bound=self._surface_match_value('distance_m', .05))[0]).mean())
                detail['reverse_coverage'] = reverse_coverage
                if reverse_coverage <= .50:
                    evidence['reason'] = 'contained_surface'
                    return True
        return False

    def _contained_fragment(self, observation, instance, evidence):
        """Promotion-only deferral; never learns or confirms the global parent."""
        evidence['reason'] = 'not_clipped_subset'
        check = self.check_results.get(instance.global_id)
        if (not observation.truncated or instance.bbox_truncated
                or instance.position_state == 'absent'
                or (check is not None and check.decision == 'negative')):
            return False
        return self._contained_surface(observation, instance, evidence)

    def _learning_conflict(self, observation, instance, evidence):
        # Reliable current-mask disagreement blocks learning on every route,
        # including surface recovery and tiny independent objects on a surface.
        if not isinstance(instance, GlobalInstance):
            return False
        relation = evidence.get('current_mask', {}).get('relation', {})
        return bool(relation.get('conflict'))


    def _associate(self, observations, instances, stage='association', *, candidate_pair_cache=None,
                   learning_blocked_pairs=None, surface_cache=None):
        """Mutual ambiguity rejection, one-to-one assignment, explicit unmatched slots."""
        if learning_blocked_pairs is not None:
            assert stage == 'globals'
            learning_blocked_pairs.clear()
        if not observations or not instances:
            return [], set()
        scores = np.full((len(observations),len(instances)), -1., np.float64)
        # References are immutable during this assignment; release caches before updates.
        surface_cache = {} if surface_cache is None else surface_cache
        evaluations = []
        current_pairs = np.zeros(scores.shape, dtype=bool)
        partial_pairs = np.zeros(scores.shape, dtype=bool)
        learning_conflicts = (np.zeros(scores.shape, dtype=bool)
                              if learning_blocked_pairs is not None else None)
        threshold = self._value('match_score', .55)
        for i, obs in enumerate(observations):
            current_results = ([self._current_mask_score(obs, instance)
                                if isinstance(instance, GlobalInstance) else None for instance in instances]
                               if stage != 'identity_hold' else [None]*len(instances))
            has_current = any(r is not None and r[0] is not None and r[0] >= threshold
                              for r in current_results)
            for j, instance in enumerate(instances):
                # Route selection is also needed when diagnostic recording is off.
                evidence = {}
                current = current_results[j]
                if has_current and (current is None or current[0] is None):
                    # These pairs were discarded by current-mask priority anyway.
                    # Avoid building/querying surface trees that cannot be selected.
                    score = None
                    evidence.update(method='excluded', score=None,
                                    current_mask={} if current is None else current[1],
                                    excluded_by_current_mask_priority=True)
                else:
                    if candidate_pair_cache is None:
                        score = (self._identity_hold_score(obs, instance, evidence) if stage == 'identity_hold'
                                 else self._score(obs, instance, surface_cache, evidence, current_result=current))
                    else:
                        assert stage == 'candidates'
                        key = (id(obs), id(instance))
                        if key in candidate_pair_cache:
                            score, raw_evidence = candidate_pair_cache[key]
                            evidence = copy.deepcopy(raw_evidence)
                        else:
                            score = self._score(obs, instance, surface_cache, evidence, current_result=current)
                            # Only invariant pair labels are appended below in this
                            # candidate stage. A retry owns a copy of the diagnostic.
                            candidate_pair_cache[key] = (score, evidence)
                if learning_conflicts is not None:
                    learning_conflicts[i,j] = self._learning_conflict(obs, instance, evidence)
                current_pairs[i,j] = evidence.get('method') == 'current_mask'
                partial_pairs[i,j] = evidence.get('method') == 'partial_surface'
                if self.capture_diagnostics:
                    evidence.update(observation_index=obs.local_index,
                                    instance=('G'+str(instance.global_id) if isinstance(instance, GlobalInstance)
                                              else 'C'+str(instance.candidate_id)))
                    evaluations.append(evidence)
                if score is not None:
                    scores[i,j] = score
        # A unique current-image identity takes priority over a nearby box-only score.
        for i in range(len(observations)):
            if np.any(current_pairs[i] & (scores[i] >= threshold)):
                scores[i, ~current_pairs[i]] = -1.
                if self.capture_diagnostics:
                    for j in range(len(instances)):
                        if not current_pairs[i,j]:
                            evaluations[i*len(instances)+j]['excluded_by_current_mask_priority'] = True
        margin = self._value('ambiguity_margin', .06)
        blocked = set()
        for i, row in enumerate(scores):
            viable = np.sort(row[row>=threshold])
            if len(viable)>1 and viable[-1]-viable[-2]<margin:
                blocked.add(i)
        for j in range(len(instances)):
            rows = np.flatnonzero(scores[:,j]>=threshold)
            if len(rows)>1:
                ranked = rows[np.argsort(scores[rows,j])]
                if scores[ranked[-1],j]-scores[ranked[-2],j]<margin:
                    blocked.update(int(i) for i in rows)
        original = scores.copy()
        for i in blocked:
            scores[i,:] = -1
        # Competing valid observations must not create a duplicate candidate.
        unmatched_cost = np.full((len(observations),len(observations)), threshold-1e-6)
        rows,cols = linear_sum_assignment(-np.concatenate([scores,unmatched_cost],axis=1))
        matches = [(int(i),int(j)) for i,j in zip(rows,cols)
                   if j<len(instances) and scores[i,j]>=threshold]
        matched = {i for i,j in matches}
        for i,j in matches:
            observations[i].association_method = ('identity_hold' if stage == 'identity_hold' else
                                                  'current_mask' if current_pairs[i,j] else
                                                  'partial_surface' if partial_pairs[i,j] else 'geometry')
            if learning_conflicts is not None and learning_conflicts[i,j]:
                learning_blocked_pairs.add((i, j))
        blocked.update(i for i in range(len(observations))
                       if i not in matched and np.any(original[i]>=threshold))
        if self.capture_diagnostics:
            self.association_diagnostics.append(dict(stage=stage, pairs=evaluations,
                matches=[dict(observation_index=observations[i].local_index,
                              instance=('G'+str(instances[j].global_id) if isinstance(instances[j], GlobalInstance)
                                        else 'C'+str(instances[j].candidate_id))) for i,j in matches],
                blocked_observation_indices=[observations[i].local_index for i in sorted(blocked)],
                match_score=threshold, ambiguity_margin=margin))
        return matches, blocked

    def _add_reference(self, instance, observation, **options):
        return self.reference_policy.offer(instance, observation, **options)

    def restore_candidate_history(self, values):
        return CandidateHistory(values,
            history_size=int(self._value('history_size', 8)),
            span_ns=self._value('min_support_span_sec', .5) * 1e9)

    def _ensure_history(self, candidate):
        if not isinstance(candidate.history, CandidateHistory):
            candidate.history = self.restore_candidate_history(candidate.history)

    def _stable(self, candidate, evidence=None):
        if candidate.history[-1][0] != candidate.last_seen_ns:
            if evidence is not None:
                evidence['reason'] = 'current_view_is_contained_part'
            return False
        geometry = candidate.geometry_evidence
        if not geometry.get('ready', False):
            if evidence is not None:
                evidence.update(reason='temporal_geometry_pending', geometry=geometry.copy())
            return False
        return self._candidate_box_stable(candidate, evidence)

    def _candidate_box_stable(self, candidate, evidence=None):
        coverage = self.candidate_geometry.coverage_evidence(candidate)
        if evidence is not None:
            evidence.update(coverage, reason=('history_volume_coverage' if coverage['coverage_ready']
                                             else 'insufficient_history_volume_coverage'))
        return coverage['coverage_ready']

    def _stable_history(self, history, box):
        good = [entry for entry in history if entry[3]]
        if len(good)<self._value('min_support', 3):
            return False
        if (good[-1][0]-good[0][0])/1e9 < self._value('min_support_span_sec', .5):
            return False
        if not history[-1][3]:
            return False
        centers = np.stack([e[1] for e in good])
        spread = np.linalg.norm(centers[:,None]-centers[None,:],axis=-1).max()
        tolerance = self._value('stable_position_m', .08)+self._value('stable_size_fraction', .03)*np.linalg.norm(box.extent)
        sizes = np.stack([np.sort(e[2]) for e in good])
        return bool(spread<=tolerance and np.max(sizes.max(0)/sizes.min(0))<=self._value('stable_size_ratio', 1.3))

    def _refresh_confirmed_geometry(self, instance, observation):
        """Repair sustained depth/box drift only after repeated image identity.

        Keep the current presence decision independent: this correction changes
        future prompts/evidence, and does not turn occlusion into a positive check.
        """
        old, new = instance.bbox, observation.bbox_world
        expansion = observation.association_method == 'partial_surface'
        sizes = np.stack((np.sort(old.extent), np.sort(new.extent)))
        size_change = np.max(sizes.max(0)/sizes.min(0)) > self._value('stable_size_ratio', 1.3)
        if not expansion and size_change:
            if not instance.bbox_truncated or np.prod(new.extent) <= np.prod(old.extent):
                return  # A partial view must not overwrite a complete object volume.
            # Current-mask priority can establish identity before the surface route
            # is needed. Only this rare clipped-to-larger pair pays for the same
            # strict surface/containment evidence required by partial_surface.
            evidence = {}
            self._surface_score(observation, instance, {}, evidence)
            expansion = bool(evidence.get('partial_expansion'))
            if not expansion:
                return
        if not expansion and np.linalg.norm(old.center-new.center) <= self._value('stable_position_m', .08):
            return
        history = self.current_association.history[instance.global_id]['geometry']
        support = int(self._value('min_support', 3))
        if not self._stable_history(list(history)[-support:], new):
            return
        if not expansion:
            points = self._sample_surface_points(observation.reference)
            # Repeated model-box motion is not evidence of geometric drift when
            # the existing box already explains the measured object surface.
            # A genuinely displaced old box fails this check and can be repaired.
            if len(points) >= self._surface_match_value('min_points', 20):
                old_support = float(old.inside(points, margin=.02).mean())
                new_support = float(new.inside(points, margin=.02).mean())
                reason = ('already_supported' if old_support >= .95 else
                          'no_surface_improvement' if new_support <= old_support else 'improved_surface')
                if self.capture_diagnostics:
                    self.association_diagnostics.append(dict(stage='geometry_refresh',
                        global_id=instance.global_id, observation_index=observation.local_index,
                        sampled_points=len(points), margin_m=.02, old_surface_support=old_support,
                        new_surface_support=new_support, reason=reason))
                if reason != 'improved_surface':
                    return
        old_truncated = instance.bbox_truncated
        instance.bbox = new
        instance.bbox_truncated = observation.truncated
        # Repeated identity already supplies temporal confirmation. The common
        # policy admits the new view before removing incompatible old surfaces.
        if not self._add_reference(instance, observation, confirmed=True, geometry_refresh=True):
            instance.bbox = old
            instance.bbox_truncated = old_truncated
            return
        instance.geometry_version += 1

    def _associate_candidate_observations(self, frame, primary, candidates, observations, auxiliary_observations):
        if not auxiliary_observations:
            matches,blocked=self._associate(primary,candidates,stage='candidates')
            return primary,matches,blocked,set()
        by_index={o.local_index:o for o in primary}
        eligible=[];parents={};events=[]
        for item in auxiliary_observations:
            child=item.observation;parent=by_index.get(item.parent_index)
            reason=None
            if item.provenance!='remove_partial':reason='invalid_provenance'
            elif parent is None:reason='parent_already_consumed_or_missing'
            elif not parent.qualified:reason='unqualified_parent'
            elif not _valid_auxiliary_feature(parent.reference.feature):reason='invalid_parent_feature'
            elif not child.qualified or not child.reference.qualified:reason='unqualified_child'
            elif not _valid_auxiliary_feature(child.reference.feature):reason='invalid_child_feature'
            elif child.source_indices!=[child.local_index]:reason='invalid_child_sources'
            elif child.reference.source_frame_id!=frame.frame_id or child.reference.source_timestamp_ns!=frame.timestamp_ns:reason='stale_child_reference'
            elif child.frame_id!=frame.frame_id or child.timestamp_ns!=frame.timestamp_ns:reason='stale_child'
            elif parent.frame_id!=frame.frame_id or parent.timestamp_ns!=frame.timestamp_ns:reason='stale_parent'
            elif child.local_index in by_index:reason='not_suppressed_child'
            elif not candidates:reason='no_existing_candidate'
            if reason:
                events.append(dict(child_index=child.local_index,parent_index=item.parent_index,reason=reason));continue
            eligible.append(child);parents[id(child)]=item.parent_index
        if not eligible:
            matches,blocked=self._associate(primary,candidates,stage='candidates')
            self.auxiliary_admission_events.extend(events)
            return primary,matches,blocked,set()
        # Candidate geometry/references stay unchanged until this helper returns.
        # Reuse pair evidence only here; every retry still recomputes assignment.
        candidate_pair_cache = {}
        admitted=list(eligible)
        original_methods={id(o):o.association_method for o in primary+eligible}
        # Every rejection removes an auxiliary; the loop is bounded by their count.
        # Re-evaluate after removal so an ambiguous/partial auxiliary cannot block
        # a primary, and every finally accepted pair is checked against its actual ID.
        while True:
            remaining=primary+admitted
            for o in remaining:o.association_method=original_methods[id(o)]
            matches,blocked=self._associate(remaining,candidates,stage='candidates',
                                            candidate_pair_cache=candidate_pair_cache)
            matched={id(remaining[i]):j for i,j in matches}
            rejected=set()
            for child in admitted:
                if id(child) not in matched:
                    rejected.add(id(child))
                    events.append(dict(child_index=child.local_index,parent_index=parents[id(child)],reason='not_uniquely_matched_existing_candidate'))
                    continue
                instance=candidates[matched[id(child)]];evidence={}
                if self._contained_surface(child,instance,evidence):
                    rejected.add(id(child))
                    events.append(dict(child_index=child.local_index,parent_index=parents[id(child)],reason='contained_candidate_part',candidate_id=instance.candidate_id,evidence=evidence))
            if not rejected:break
            admitted=[child for child in admitted if id(child) not in rejected]
        admitted_ids={id(c) for c in admitted}
        used=[(i,j) for i,j in matches if id(remaining[i]) in admitted_ids]
        held_parents={parents[id(remaining[i])] for i,j in used}
        filtered=[]
        for i,j in matches:
            if remaining[i].local_index in held_parents and id(remaining[i]) not in admitted_ids:
                blocked.add(i)
                events.append(dict(parent_index=remaining[i].local_index,reason='family_parent_hold_despite_other_candidate',candidate_id=candidates[j].candidate_id))
            else:filtered.append((i,j))
        for i,o in enumerate(remaining):
            if o.local_index in held_parents and id(o) not in admitted_ids:
                blocked.add(i);o.association_method=None
        for i,j in used:
            events.append(dict(child_index=remaining[i].local_index,parent_index=parents[id(remaining[i])],candidate_id=candidates[j].candidate_id,reason='existing_candidate_support',parent_held=True))
        observations.extend(admitted)
        self.auxiliary_admission_events.extend(events)
        return remaining,filtered,blocked,admitted_ids

    def update(self, frame, observations, auxiliary_observations=()):
        for candidate in self.candidates.values():
            self._ensure_history(candidate)
        if self.last_update_frame == frame.frame_id:
            return
        observations = list(observations) if auxiliary_observations else observations
        self.auxiliary_admission_events = []
        self.last_update_frame = int(frame.frame_id)
        self.observations = observations
        self.association_diagnostics = []
        self._identity_step += 1
        now = int(frame.timestamp_ns)
        for instance in (*self.globals.values(), *self.candidates.values()):
            self.reference_policy.expire(instance, now)
        self.deleted_global_ids = []
        self.current_association.expire(self.globals, self._identity_step, now)
        ttl = self._value('candidate_ttl_sec', 8.)*1e9
        self.candidates = {i:c for i,c in self.candidates.items() if 0<=now-c.last_seen_ns<=ttl}
        for candidate in self.candidates.values():
            candidate.missed_count += 1
        global_list = list(self.globals.values())
        # Reject composites before assignment so a broad group cannot steal an
        # existing ID, learn into it, or supply stability evidence to a candidate.
        composite_blocked = set()
        surface_cache = {}
        guard_results = self.composite_observation_guard.check_many(
            observations, global_list, self.check_results, self._matching_surface, surface_cache,
            sample=self._sample_surface_points)
        for i, (observation, (rejected, evidence)) in enumerate(zip(observations, guard_results)):
            if self.capture_diagnostics and (rejected or len(evidence['contributors']) >= 2):
                self.association_diagnostics.append(dict(stage='composite_observation_guard',
                    observation_index=observation.local_index, blocked=rejected, evidence=evidence))
            if rejected:
                observation.association = 'suppressed:existing_surface_union'
                observation.association_method = 'composite_observation_guard'
                composite_blocked.add(i)
        eligible_indices = [i for i in range(len(observations)) if i not in composite_blocked]
        learning_blocked_pairs = set()
        matches, blocked = self._associate([observations[i] for i in eligible_indices], global_list,
            stage='globals', learning_blocked_pairs=learning_blocked_pairs, surface_cache=surface_cache)
        matches = [(eligible_indices[i], j) for i, j in matches]
        learning_blocked_pairs = {(eligible_indices[i], j) for i, j in learning_blocked_pairs}
        blocked = {eligible_indices[i] for i in blocked}
        consumed = set(blocked) | composite_blocked
        self._joint_review(frame, observations, global_list, matches, learning_blocked_pairs,
                           composite_blocked)
        self._commit_presence(frame)
        delete_after = int(self._presence_value('state', 'delete_after_absent_frames', 5))
        # Unknown depth, occlusion or leaving the image breaks the deletion streak.
        # Delete only after association and joint evidence have been reconciled.
        for gid, instance in list(self.globals.items()):
            check = self.check_results.get(gid)
            if check is not None and check.reason in BLOCKED_DEPTH_REASONS:
                continue  # Freeze the deletion streak while this frame is untrustworthy.
            instance.absent_frame_count = (instance.absent_frame_count + 1
                                           if instance.position_state == 'absent'
                                           and check is not None and check.decision == 'negative' else 0)
            if instance.absent_frame_count >= delete_after:
                del self.globals[gid]
                self.check_results.pop(gid, None)
                self._projection_references.pop(gid, None)
                self._projection_box_cache.pop(gid, None)
                self._global_cloud_cache.pop(gid, None)
                self.deleted_global_ids.append(gid)
        matches = [(i, j) for i, j in matches if global_list[j].global_id in self.globals]
        for i,j in matches:
            obs, instance = observations[i], global_list[j]
            consumed.add(i)
            obs.association = f'G{instance.global_id}'
            check = self.check_results.get(instance.global_id)
            if check is not None and (check.reason in BLOCKED_DEPTH_REASONS or check.depth_learning_blocked):
                self.reference_policy.reject(instance, 'unreliable_depth')
                continue  # Keep assignment, but never learn identity, references or geometry.
            instance.last_detection_ns = now
            if ((i, j) in learning_blocked_pairs or instance.position_state == 'absent'
                    or (check is not None and check.decision == 'negative')):
                self.reference_policy.reject(instance, 'current_mask_or_absence_conflict')
                continue
            self._update_immediate_reference(instance, obs)
            if (obs.association_method in ('current_mask', 'partial_surface')
                    and obs.reference_validation.get('new_surface_verified', False)):
                self.current_association.confirm(obs, instance.global_id, self._identity_step)
                self._refresh_confirmed_geometry(instance, obs)
            check = self.check_results.get(instance.global_id)
            if (check is not None and check.decision == 'present' and obs.qualified
                    and (i, j) not in learning_blocked_pairs):
                previous_reference = self.reference_policy.display(instance)
                admitted = self._add_reference(instance, obs)
                # Select a better complete OBB; never average unordered corners or shrink to one surface.
                if (admitted and self.reference_policy.better(obs.reference, previous_reference)
                        and np.linalg.norm(obs.bbox_world.center-instance.bbox.center) < self._value('stable_position_m', .08)
                        and np.max(np.maximum(np.sort(obs.bbox_world.extent)/np.sort(instance.bbox.extent),
                                              np.sort(instance.bbox.extent)/np.sort(obs.bbox_world.extent))) < 1.15):
                    instance.bbox = obs.bbox_world
                    instance.bbox_truncated = obs.truncated
                    instance.geometry_version += 1
            elif (check is not None and obs.qualified and instance.position_state == 'present'
                  and (check.reason == 'no_compatible_reference' or obs.association_method == 'current_mask')):
                # Identity stays anchored to trusted references; three repeated
                # observations may add a view without using it to confirm itself.
                self._add_reference(instance, obs, force_pending=True)
        pending_indices = [i for i in range(len(observations)) if i not in consumed]
        pending = [observations[i] for i in pending_indices]
        assigned_globals = {j for i,j in matches}
        available_globals = [g for j,g in enumerate(global_list)
                             if j not in assigned_globals and g.global_id in self.globals]
        holds, held_ambiguous = self._associate(pending, available_globals, stage='identity_hold')
        for i,j in holds:
            obs = pending[i]
            obs.association = f'pending:G{available_globals[j].global_id}'
            consumed.add(pending_indices[i])
        for i in held_ambiguous:
            pending[i].association = 'ambiguous'
            pending[i].association_method = 'identity_hold'
            consumed.add(pending_indices[i])
        remaining = [o for i,o in enumerate(observations) if i not in consumed]
        candidates = list(self.candidates.values())
        remaining, matches, blocked_candidates, auxiliary_ids = self._associate_candidate_observations(
            frame, remaining, candidates, observations, auxiliary_observations)
        handled = set(blocked_candidates)
        for i,j in matches:
            obs, candidate = remaining[i], candidates[j]
            handled.add(i)
            candidate.last_seen_ns = now
            candidate.last_frame_id = int(frame.frame_id)
            candidate.matched_count += 1
            partial = {}
            if self._contained_surface(obs, candidate, partial):
                # A high-quality cushion/handle view must not replace the whole
                # candidate's geometry and gallery. The larger prior view can
                # itself touch the image edge: the same strict measured-surface
                # proof still establishes that this view is only its subset.
                # It extends identity/TTL but
                # supplies no independent complete-object stability evidence.
                candidate.missed_count = 0
                obs.association = f'C{candidate.candidate_id}'
                obs.association_method = 'contained_candidate_part'
                if self.capture_diagnostics:
                    self.association_diagnostics.append(dict(stage='candidate_partial_hold',
                        candidate_id=candidate.candidate_id, observation_index=obs.local_index,
                        evidence=partial))
                continue
            self._add_reference(candidate, obs)
            if candidate.reference_evidence.get('reason') in (
                    'partial_or_conflicting_surface', 'identity_not_verified'):
                # A low-similarity part must not acquire geometry/promotion
                # rights merely because the stricter old part guard declined it.
                candidate.missed_count = 0
                obs.association = f'C{candidate.candidate_id}'
                obs.association_method = 'contained_candidate_part'
                continue
            candidate.qualified_support_count += int(obs.qualified)
            candidate.missed_count = 0
            candidate.history.append((now,obs.bbox_world.center.copy(),obs.bbox_world.extent.copy(),obs.qualified))
            self.candidate_geometry.update(candidate, obs)
            candidate.surface_history.clear()
            obs.association = f'C{candidate.candidate_id}'
        for i,obs in enumerate(remaining):
            if id(obs) in auxiliary_ids and i not in handled:
                obs.association = 'auxiliary_unmatched'
                continue
            if i in handled:
                if i in blocked_candidates:
                    obs.association = 'ambiguous'
                continue
            cid = self.next_candidate_id
            self.next_candidate_id += 1
            history = self.restore_candidate_history(
                [(now,obs.bbox_world.center.copy(),obs.bbox_world.extent.copy(),obs.qualified)])
            self.candidates[cid] = CandidateInstance(cid,now,now,obs.bbox_world,[],history,
                qualified_support_count=int(obs.qualified),last_frame_id=int(frame.frame_id),
                bbox_truncated=obs.truncated)
            self._add_reference(self.candidates[cid], obs)
            self.candidate_geometry.update(self.candidates[cid], obs)
            obs.association = f'C{cid}'
        for i in blocked:
            observations[i].association = 'ambiguous'
        for cid,candidate in list(self.candidates.items()):
            if candidate.last_frame_id != frame.frame_id:
                continue
            stability_evidence = {} if self.capture_diagnostics else None
            stable = self._stable(candidate, stability_evidence)
            if self.capture_diagnostics:
                good = [e for e in candidate.history if e[3]]
                self.association_diagnostics.append(dict(stage='stability', candidate_id=cid, stable=stable,
                    box_stability=stability_evidence,
                    temporal_geometry=candidate.geometry_evidence.copy(),
                    qualified_history_count=len(good), latest_qualified=candidate.history[-1][3],
                    span_sec=(good[-1][0]-good[0][0])/1e9 if good else 0.))
            if not stable:
                continue
            associated = next((o for o in observations if o.association==f'C{cid}'), None)
            if (associated is None or not associated.qualified
                    or id(associated) in auxiliary_ids
                    or associated.association_method == 'contained_candidate_part'):
                continue
            # Check both measured and estimated geometry: an outlier detection
            # must not hide a duplicate introduced by its temporal box.
            estimated = copy.copy(associated)
            estimated.bbox_world = candidate.bbox
            estimated.truncated = candidate.bbox_truncated
            # Recheck after each promotion so simultaneous candidates cannot both register.
            duplicate = False
            for g in self.globals.values():
                evidence = {} if self.capture_diagnostics else None
                score = self._score(associated, g, evidence=evidence)
                estimated_score = self._box_score(estimated, g)
                if estimated_score is not None:
                    score = max(score if score is not None else -1., estimated_score)
                if evidence is not None:
                    evidence['temporal_box_score'] = estimated_score
                guard = {}
                guard_score = self._identity_hold_score(associated, g, guard, promotion=True)
                fragment = {}
                fragment_duplicate = (guard_score is None
                    and (score is None or score < self._value('match_score', .55))
                    and self._contained_fragment(associated, g, fragment))
                clearing_score = None
                check = self.check_results.get(g.global_id)
                if (check is not None and check.decision == 'negative' and guard_score is None
                        and (score is None or score < self._value('match_score', .55))):
                    # The old ID remains displayed during its consecutive-clearance
                    # countdown. Same current mask + appearance + spatial evidence
                    # can defer a second ID, but cannot revive or learn this old one.
                    clearing_score, clearing_evidence = self._current_mask_score(
                        associated, g, allow_clearing=True)
                    if evidence is not None:
                        evidence['clearing_identity_guard'] = clearing_evidence
                if evidence is not None:
                    evidence['identity_guard'] = guard
                    if fragment:
                        evidence['fragment_guard'] = fragment
                if evidence is not None:
                    self.association_diagnostics.append(dict(stage='promotion_check', candidate_id=cid,
                        global_id=g.global_id, observation_index=associated.local_index, evidence=evidence))
                if ((score is not None and score>=self._value('match_score',.55))
                        or guard_score is not None
                        or fragment_duplicate
                        or (clearing_score is not None and clearing_score>=self._value('match_score',.55))):
                    duplicate = True
                    break
            if duplicate:
                continue
            gid = self.next_global_id
            self.next_global_id += 1
            # Promotion transfers the trusted gallery and its single pending
            # item; the latest observation does not bypass admission rules.
            promoted = GlobalInstance(gid,cid,now,candidate.bbox,list(candidate.references),
                last_confirmed_ns=now,last_detection_ns=now,bbox_truncated=candidate.bbox_truncated,
                pending_reference=candidate.pending_reference, display_reference=candidate.display_reference,
                reference_evidence=candidate.reference_evidence.copy(),
                anchor_reference=candidate.anchor_reference)
            self.reference_policy.normalize(promoted)
            # Stable geometry may supersede stale surface bounds, but promotion
            # must not manufacture confirmation for a pending appearance view.
            self._add_reference(promoted, associated, geometry_refresh=True)
            self.globals[gid] = promoted
            associated.association = f'G{gid}'
            del self.candidates[cid]
        limit = int(self._value('max_candidates',128))
        if len(self.candidates)>limit:
            keep = sorted(self.candidates, key=lambda i:(self.candidates[i].last_seen_ns,
                                                         self.candidates[i].qualified_support_count),reverse=True)[:limit]
            self.candidates = {i:self.candidates[i] for i in keep}

        self._joint_context = None

    def global_reference_clouds(self):
        """Best reference per global, copied for asynchronous visualization.

        Keep point arrays separate from the lightweight JSON diagnostics snapshot.
        These are historical world points, including references of absent instances.
        """
        clouds, next_cache = [], {}
        for instance in self.globals.values():
            if not instance.references:
                continue
            reference = self.reference_policy.display(instance)
            if reference is None:
                continue
            previous = self._global_cloud_cache.get(instance.global_id)
            if previous is not None and previous[0] is reference:
                cloud = previous[1]
            else:
                points = reference.points_world.copy()
                rgb = None if reference.point_rgb is None else reference.point_rgb.copy()
                points.flags.writeable = False
                if rgb is not None:
                    rgb.flags.writeable = False
                cloud = dict(global_id=instance.global_id, reference_id=id(reference), points=points, rgb=rgb)
            next_cache[instance.global_id] = (reference, cloud)
            clouds.append(cloud.copy())
        self._global_cloud_cache = next_cache
        return clouds

    def semantic_snapshot(self):
        """Owned global geometry and ALL reference vectors for semantic search.

        The displayed surface uses a stable trusted primary, independently
        of which reference will win a text query. Never expose mutable registry
        arrays to the browser/server worker.
        """
        result = []
        for gid, instance in sorted(self.globals.items()):
            best = self.reference_policy.display(instance)
            result.append(dict(
                id=gid, state=instance.position_state, visibility=instance.visibility,
                corners=instance.bbox.corners().astype(np.float32),
                points=(best.points_world.copy() if best is not None else
                        np.empty((0, 3), np.float32)),
                rgb=(best.point_rgb.copy() if best is not None and best.point_rgb is not None
                     else None),
                features=[None if ref.feature is None else ref.feature.copy()
                          for ref in instance.references],
                feature_rgb=[None if ref.point_rgb is None else ref.point_rgb[
                    np.linspace(0, len(ref.point_rgb) - 1, min(len(ref.point_rgb), 1024), dtype=int)
                ].copy() for ref in instance.references],
            ))
        return result

    @staticmethod
    def _semantic_candidate_references(candidate):
        """Qualified references with a finite, nonzero one-dimensional vector."""
        references = []
        for ref in candidate.references:
            if not ref.qualified or ref.feature is None:
                continue
            feature = np.asarray(ref.feature)
            if feature.ndim != 1 or not np.isfinite(feature).all():
                continue
            norm = np.linalg.norm(feature)
            if np.isfinite(norm) and norm > 1e-8:
                references.append(ref)
        return references

    def semantic_candidate_snapshot(self):
        """Owned, bounded evidence for current candidates, never global matches.

        A caller must retain the candidate namespace and pending status. These
        views do not register instances or extend candidate lifetime.
        """
        result = []
        for cid, candidate in sorted(self.candidates.items()):
            references = self._semantic_candidate_references(candidate)
            if not references:
                continue
            best = self.reference_policy.display(candidate)
            selected = np.linspace(0, len(best.points_world)-1,
                                   min(len(best.points_world), 1024), dtype=int)
            result.append(dict(
                candidate_id=cid, state='candidate',
                corners=candidate.bbox.corners().astype(np.float32),
                points=best.points_world[selected].copy(),
                rgb=None if best.point_rgb is None else best.point_rgb[selected].copy(),
                features=[ref.feature.copy() for ref in references],
                feature_rgb=[None if ref.point_rgb is None else ref.point_rgb[
                    np.linspace(0, len(ref.point_rgb)-1, min(len(ref.point_rgb), 1024), dtype=int)
                ].copy() for ref in references],
                qualified_support_count=candidate.qualified_support_count,
                matched_count=candidate.matched_count,
                last_seen_ns=candidate.last_seen_ns, last_frame_id=candidate.last_frame_id,
            ))
        return result

    def semantic_coverage_snapshot(self):
        """Current registry counts cannot prove absence in the physical scene.

        qualified_candidate_count means candidates with at least one qualified
        reference whose semantic vector is valid, as in the candidate snapshot.
        It excludes expired candidates and makes no claim of scene completeness.
        """
        return dict(global_count=len(self.globals), candidate_count=len(self.candidates),
                    qualified_candidate_count=sum(bool(self._semantic_candidate_references(c))
                                                  for c in self.candidates.values()),
                    scene_absence_supported=False,
                    reason='仅覆盖当前实例记录；未登记或已过期观测不能证明物理场景中不存在目标。')

    def snapshot(self, frame):
        """Owned JSON-compatible snapshot safe for the asynchronous Rerun worker."""
        return dict(frame_id=int(frame.frame_id), timestamp_ns=int(frame.timestamp_ns),
            observations=[dict(index=o.local_index, sources=o.source_indices, association=o.association,
                               association_method=o.association_method,
                               qualified=o.qualified, depth_points=o.depth_points,
                               support_ratio=o.support_ratio) for o in self.observations],
            candidates=[dict(id=c.candidate_id, corners=c.bbox.corners().tolist(),
                             matches=c.matched_count, supports=c.qualified_support_count,
                             missed=c.missed_count, reference_update=c.reference_evidence.copy())
                        for c in self.candidates.values()],
            globals=[dict(id=g.global_id,candidate_id=g.candidate_id,corners=g.bbox.corners().tolist(),
                          state=g.position_state,visibility=g.visibility,negative_count=g.negative_count,
                          absent_frames=g.absent_frame_count,
                          geometry_version=g.geometry_version, last_check_ns=g.last_check_ns,
                          last_confirmed_ns=g.last_confirmed_ns,last_detection_ns=g.last_detection_ns,
                          immediate_reference=g.immediate_reference_evidence.copy(),
                          reference_update=g.reference_evidence.copy()) for g in self.globals.values()],
            checks=[dict(vars(c), thresholds=c.thresholds.copy()) for c in self.check_results.values()],
            deleted_global_ids=self.deleted_global_ids.copy())
