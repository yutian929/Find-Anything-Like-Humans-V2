"""Instance state, per-frame association records and lazily indexed measured surfaces."""

from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from ..models import Box, Observation
from .planar_motion import FaceMotion
from .presence import ClearanceHistory, ThinReference
from .support import SupportFootprint, support_footprint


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
    confirm_deadline_s: float | None = None
    candidate_timeout_s: float = 4.0
    absence_checks: int = 3
    absence_interval_s: float = 0.18
    absence_reset_s: float = 1.8
    removal_evidence_window_s: float | None = None
    min_depth_samples: int = 10
    absence_fraction: float = 0.72
    move_max_m: float = 0.60
    move_max_gap_s: float | None = 0.90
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
    track_planar_motion: bool = False
    measured_surface_mode: str = "off"
    fast_clearance: bool = False
    verify_pose_changes: bool = False
    semantic_relocation_m: float = 0.
    silhouette_bounds: bool = False
    refresh_surfaces: bool = False
    complement_views: bool = False
    verify_new_positions: bool = False
    refine_compact: bool = False
    check_shared_motion: bool = False

    def __post_init__(self):
        if not np.isfinite(self.semantic_relocation_m) or self.semantic_relocation_m < 0:
            raise ValueError("Invalid semantic relocation limit")
        if self.measured_surface_mode not in {"off", "world", "view", "auto"}:
            raise ValueError("Measured surface mode must be off, world, view or auto")
        if self.voxel_m <= 0 or self.surface_distance_m <= 0:
            raise ValueError("Voxel size and surface distance must be positive")
        if not 8 <= self.observation_points <= self.surface_points:
            raise ValueError("Point budgets must satisfy 8 <= observation_points <= surface_points")
        if min(self.confirm_hits, self.absence_checks, self.min_depth_samples) < 1:
            raise ValueError("Tracking evidence counts must be positive")
        if self.confirm_deadline_s is not None and (not np.isfinite(self.confirm_deadline_s)
                                                    or self.confirm_deadline_s < self.confirm_span_s):
            raise ValueError("Confirmation deadline must include the minimum observation span")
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
    def measured_count(self):
        return np.count_nonzero(self.measured)

    @cached_property
    def measured_fraction(self):
        return self.measured_count / len(self.xyz)

    @cached_property
    def tree(self):
        return cKDTree(self.xyz, balanced_tree=False, compact_nodes=False)

    @cached_property
    def association_xyz(self):
        # Surface rows are already voxel sorted. Uniform strata in that order
        # represent both ends of an elongated or partly visible object.
        budget = 256
        if len(self.xyz) <= budget:
            return self.xyz
        return self.xyz[np.arange(budget) * len(self.xyz) // budget]

    @cached_property
    def median_color(self):
        return np.median(self.colors, axis=0)

    @cached_property
    def color_chroma(self):
        color = self.median_color
        brightness = color.sum()
        return color / brightness if brightness >= 135 else None

    @cached_property
    def measured_color(self):
        return np.median(self.colors[self.measured], axis=0)

    @cached_property
    def measured_chroma(self):
        color = self.measured_color
        return color / max(60.0, color.sum())

    @cached_property
    def measured_xyz(self):
        return self.xyz if self.measured_count == len(self.xyz) else self.xyz[self.measured]

    @cached_property
    def measured_tree(self):
        return self.tree if self.measured_count == len(self.xyz) else cKDTree(
            self.measured_xyz, balanced_tree=False, compact_nodes=False)


@dataclass
class _View:
    observation: Observation
    surface: _Surface
    cell_support: np.ndarray
    feature: np.ndarray | None
    observer: np.ndarray
    forward: np.ndarray | None = None
    outline_top: float | None = None
    recovered_match: bool = False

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
    articulation: FaceMotion | None = field(default=None, repr=False)
    face_checked_anchor: Box | None = field(default=None, repr=False)
    clearance_history: ClearanceHistory | None = field(default=None, repr=False)
    pending_move: tuple[_View, int] | None = field(default=None, repr=False)
    motion_origin: _View | None = field(default=None, repr=False)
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
    # Per reference slot: azimuth, elevation, camera heading, range bin, quality.
    reference_views: list[tuple] = field(default_factory=list, repr=False)

    registration_pending: bool = False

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
