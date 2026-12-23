"""Update the extent and measured geometry of an associated instance."""

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from .box_review import loses_face_support, supported_upright, upright_candidate
from .layer_trim import trim_background_layer
from .observed_geometry import (
    _box_support, _clear_view, _different_surface_color, _fit_box, _free_space, _mutual_overlap, _subset,
    _translated, _visible_outside_mask, _voxel_rows,
)
from .shape import (
    axes, covers_extent, end_on_axes, extension_region, footprint_yaw, panel_alignment,
    shortens_end_on_axis, union_extent,
)
from .support import compatible_support, measured_support_patch, support_cleared, support_footprint
from .track_state import _Surface
from .registration_consistency import coarser_repeat, inconsistent_registration
from .refresh import changed_view, extra_samples, refresh_region, replace_patch
from .view_consistency import compact_update
from .compact_evidence import hold_unreliable_depth
from .view_completion import lower_continuation


def _extends_shape(track, view, margin):
    anchor = track.anchor
    current = view.surface
    if (anchor is None or current.measured_fraction < 0.46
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
    quality = np.array([0.08 * view.surface.measured_fraction - 0.08 * view.observation.box.partial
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
    if config.complement_views and len(rows) > config.surface_points:
        rows = _balanced_rows(xyz, measured, rows, voxel, config.surface_points)
    else:
        while len(rows) > config.surface_points:
            voxel *= 1.25
            rows = _voxel_rows(xyz, measured, voxel)
    if len(rows) == len(previous.xyz) and np.all(rows < len(previous.xyz)):
        return previous
    return _Surface(xyz[rows], colors[rows], measured[rows])


def _balanced_rows(xyz, measured, rows, voxel, limit):
    """Reserve one sample per coarse cell, then spend the remaining slots on detail.

    Coarse cells are aligned to the fine grid. Subsample in the existing spatial
    order so that distant, previously visible faces keep samples too.
    """
    points, priority = xyz[rows], measured[rows]
    size = voxel * 2
    representatives = _voxel_rows(points, priority, size)
    while len(representatives) > limit:
        size *= 2
        representatives = _voxel_rows(points, priority, size)
    keep = np.zeros(len(rows), dtype=bool)
    keep[representatives] = True
    slots = limit - len(representatives)
    if slots:
        rest = np.flatnonzero(~keep)
        keep[rest[np.arange(slots) * len(rest) // slots]] = True
    return rows[keep]


def _combine_faces(first, second, config):
    """Keep verified complementary geometry within a finite object envelope."""
    low = max(first.surface.lower[2], second.surface.lower[2])
    high = min(first.surface.upper[2], second.surface.upper[2])
    extent = min(first.box.size[2], second.box.size[2])
    if (high - low < min(0.022, 0.45 * extent)
            and (extent > 0.024 or low - high > 0.023)):
        return None
    largest = max(first.box.diagonal, second.box.diagonal)
    limit = (first.combined_span if first.combined_span is not None else largest) * 1.45 + 0.050
    combined = _merge_surface(first.surface, second.surface, np.ones(len(second.xyz), dtype=bool), config)
    if combined is first.surface:
        return None
    upright = config.refresh_surfaces and supported_upright(first, combined, first.box.yaw)
    box = _fit_box(combined, first.box.yaw, first.box.partial and second.box.partial, upright=upright)
    if box.diagonal > limit:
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
            and np.all(shared >= 0.82 * original.spans) and other.measured_fraction >= 0.42):
        # Replace a clipped reference only when a clear view spans its edges
        # in both directions. A bigger area can still miss an entire side.
        surface = _subset(other, other.xyz[:, 2] <= top + 0.032)
    elif area_ratio <= 1 / 1.20 and track.surface.measured_fraction >= 0.42:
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


class SurfaceFusion:
    """Fuse accepted observations using this map’s resolution and evidence thresholds."""

    def __init__(self, config):
        self.config = config

    def seed_surface(self, track, view):
        track.registration_pending = False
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

    def complement_seed(self, track, representative, views):
        """Keep measured detail from the other confirmation views, inside a fixed envelope."""
        if track.support is not None:
            return
        for view in views:
            if (view is representative or not changed_view(representative, view)
                    or view.surface.measured_count < 30):
                continue
            current = view.surface
            inside = current.measured & _box_support(current.xyz, track.anchor, .025)
            if inside.sum() < .75 * current.measured_count:
                continue
            # Compare to the original seed. Do not let one addition justify a larger one.
            distance = representative.surface.tree.query(current.xyz[inside], distance_upper_bound=.065)[0]
            if np.mean(distance < .045) < .60:
                continue
            inside[inside] = np.isfinite(distance)
            track.surface = _merge_surface(track.surface, current, inside, self.config)

    def store_support(self, track, merged):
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

    def refit_heading(self, track, stamp, *, changed_extent=False):
        if not changed_extent and track.box_fitted_revision == track.geometry_revision:
            return False
        # A clipped first frame can lock in a diagonal yaw for a tall panel.
        # Only revisit it after many measured observations cover both ends.
        if track.box.partial and not (
                self.config.refresh_surfaces and track.hits >= 10 and track.box.size[2] >= 1.
                and min(track.box.size[:2]) >= .4 and track.surface.measured_count >= 384
                and track.surface.measured_fraction >= .8 and track.articulation is None
                and track.support is None and track.anchor is not None):
            return False
        if (not changed_extent and track.last_box_refit_ns is not None
                and stamp - track.last_box_refit_ns < self.config.box_refit_interval_s * 1e9):
            return False
        track.last_box_refit_ns = stamp
        track.box_fitted_revision = track.geometry_revision
        yaw = footprint_yaw(track.xyz, track.box, self.config.voxel_m)
        if yaw is None or not covers_extent(track.anchor, track.xyz, 0.82):
            return False
        if self.config.refresh_surfaces and upright_candidate(track) and loses_face_support(track, yaw):
            return False
        upright = self.config.refresh_surfaces and supported_upright(track, track.surface, yaw)
        fitted = _fit_box(track.surface, yaw, track.box.partial, upright=upright)
        if track.box.partial and np.prod(fitted.size[:2]) > .72 * np.prod(track.box.size[:2]):
            return False
        track.anchor = track.box = fitted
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
        if self.config.refresh_surfaces:
            update = trim_background_layer(track, view, frame, self.config)
            if update is not None:
                # A stale, unverified face may span both depth layers.
                track.articulation = track.face_checked_anchor = None
                track.free_cells.clear()
                return update
        free = _free_space(base, current, frame, measured_only=False)
        if self.config.refresh_surfaces:
            update = refresh_region(track, view, frame, free)
            if update is not None:
                return update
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
        if axis is None or track.has_established_extent or mask is None or current.measured_fraction < 0.74:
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

    def _settled_pose_supported(self, track, view, previous, frame):
        """Compare a stationary model with a translated one at a repeatable destination."""
        anchor, observed = track.anchor, view.observation.box
        offset = observed.center - anchor.center
        radius = min(self.config.surface_distance_m, 0.058)
        distance = np.linalg.norm(offset)
        if not radius <= distance <= min(self.config.move_max_m, 0.90 * anchor.diagonal):
            return False
        if (anchor.partial or not _clear_view(view) or not _clear_view(previous)
                or np.linalg.norm(observed.center - previous.observation.box.center) > 0.044):
            return False
        old, current = track.surface, view.surface
        if len(old.measured_xyz) < 8 or _different_surface_color(old, current):
            return False
        # Recovering only the visible tip of a long object would shrink its
        # model on relocation. In the proposed new pose the full extent must fit.
        if track.has_established_extent and not covers_extent(anchor, current.xyz - offset, 0.70):
            return False
        a, b = np.sort(anchor.size), np.sort(observed.size)
        if np.min((np.minimum(a, b) + self.config.voxel_m) / (np.maximum(a, b) + self.config.voxel_m)) < 0.60:
            return False
        repeat = previous.surface.measured_tree.query(current.measured_xyz, distance_upper_bound=0.048)[0]
        if np.isfinite(repeat).mean() < 0.70:
            return False
        aligned = _mutual_overlap(old, current, radius, offset, measured=True)
        if aligned < 0.65 or aligned - _mutual_overlap(old, current, radius, measured=True) < 0.13:
            return False
        # Three agreeing views after a confirmed move establish the destination
        # more strongly than two views of a previously stationary model.
        if track.settling_geometry:
            quorum = max(16, 0.12 * len(old.measured_xyz))
        else:
            quorum = max(12, 0.15 * len(old.measured_xyz))
        return len(_free_space(old, current, frame)) >= quorum

    def fuse_surface(self, track, view, frame):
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
        if config.refine_compact and config.refresh_surfaces and coarser_repeat(track, view):
            track.recent_geometry = None
            track.free_cells.clear()
            return "coarser_repeat"
        if config.refine_compact and hold_unreliable_depth(track, view):
            track.free_cells.clear()
            return "depth_stretch_held"
        previous = track.recent_geometry
        track.recent_geometry = view
        if previous is not None:
            if self._correct_panel_pose(track, view, previous):
                return "panel_pose_corrected"
            aligned = (config.semantic_relocation_m and track.settling_geometry
                       and view.feature is not None and previous.feature is not None
                       and view.feature.shape == previous.feature.shape and view.feature @ previous.feature > .90)
            if (not track.settling_geometry or aligned) and self._settled_pose_supported(track, view, previous, frame):
                # Both observations confirmed the landing. A single shallow
                # side view should not discard the agreeing measured rim.
                seed = view
                if (view.recovered_match and config.refresh_surfaces and config.refine_compact
                        and previous.surface.measured_fraction >= .80
                        and view.surface.measured_fraction >= .80
                        and min(previous.surface.measured_count, view.surface.measured_count) >= 20):
                    distance = view.surface.measured_tree.query(previous.surface.xyz,
                                                               distance_upper_bound=.035)[0]
                    keep = previous.surface.measured & np.isfinite(distance)
                    if keep.sum() >= .55 * previous.surface.measured_count:
                        combined = _merge_surface(view.surface, previous.surface, keep, config)
                        seed = replace(view, surface=combined)
                self.seed_surface(track, seed)
                track.recent_geometry = view
                track.combined_span = None
                track.geometry_views.clear()
                track.settling_geometry = False
                return "object_pose_recovered"
        if track.settling_geometry:
            settled = self._settle_surface(track, view, frame)
            if settled:
                return settled if settled == "landing_pose_corrected" else None
            landing_sample = (track.settling_geometry and track.geometry_views
                              and np.linalg.norm(observed.center - anchor.center) >= 0.055)
            if not track.has_established_extent or landing_sample:
                # Keep partially overlapping poses out of the same surface while
                # complete views establish where the object landed.
                return
        if track.support is not None and previous is not None:
            support = view.support
            if (compatible_support(track.support, support) and compatible_support(previous.support, support)
                    and np.any(support.spans > track.support.spans + 0.045)
                    and np.all(previous.support.spans >= 0.78 * support.spans)):
                merged = _combine_support_surfaces(track, view.surface, view.observation.box, support, config)
                if merged is not None:
                    self.store_support(track, merged)
                    return
        if config.refresh_surfaces and inconsistent_registration(track, view, config.voxel_m):
            # A following shifted view must not ratify this one. Keep the
            # identity and semantic evidence, but break the geometry sequence.
            track.recent_geometry = None
            track.registration_pending = True
            track.free_cells.clear()
            return "registration_conflict"
        track.registration_pending = False
        if config.refine_compact and config.prune_free_space:
            refined = compact_update(track, previous, view, frame)
            if refined is not None:
                base, admit = refined
                surface = _merge_surface(base, view.surface, admit, config)
                track.surface = surface
                track.box = _fit_box(surface, anchor.yaw, False)
                track.anchor = track.box
                track.free_cells.clear()
                track.geometry_revision += 1
                return "compact_refit"
        padding = np.minimum(0.16, config.fusion_margin_m + config.fusion_margin_fraction * anchor.size)
        current = view.surface
        growth = None
        if config.refresh_surfaces and config.complement_views and anchor.partial:
            growth = lower_continuation(track, previous, view, frame)
        if (growth is None and anchor.size.max() < 0.50 and 0.12 <= anchor.size[2] <= 0.42
                and not observed.partial and observed.size[2] >= 0.74 * anchor.size[2]
                and abs(observed.center[2] - anchor.center[2]) >= 0.060):
            return
        admit = _box_support(current.xyz, anchor, padding)

        # Two matching full views can replace a partially visible reference.
        # Require the new views to explain the old surface before releasing its envelope.
        if (growth is None and anchor.partial and previous is not None
                and not (view.observation.box.partial or previous.observation.box.partial)):
            dist = previous.surface.tree.query(current.xyz, distance_upper_bound=0.045)[0]
            if (np.mean(np.isfinite(dist)) >= 0.60 and covers_extent(anchor, current.xyz, 0.74)
                    and not shortens_end_on_axis(anchor, current.xyz, frame.T_map_camera[:3, 3])):
                old = current.tree.query(track.surface.xyz, distance_upper_bound=0.065)[0]
                if np.mean(np.isfinite(old)) >= 0.62:
                    # The most stable view may only see the front face. Check
                    # the actual replacement before discarding the other sides.
                    seed = _representative([previous, view])
                    if (not config.complement_views or seed is view
                            or covers_extent(anchor, seed.surface.xyz, 0.74)):
                        self.seed_surface(track, seed)
                        self.refit_heading(track, frame.stamp_ns, changed_extent=True)
                        return "complete_view"

        if growth is not None:
            admit |= growth
        elif previous is not None and np.count_nonzero(~admit & current.measured) >= 10:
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
        extra = extra_samples(track, view, previous, admit, frame) if config.refresh_surfaces else None
        if observed.partial and not anchor.partial:
            # On a clipped view only remove points independently seen through.
            track.free_cells.clear()
            if growth is None and extra is None:
                return
            base, cleared, admit = track.surface, None, growth if growth is not None else extra
            if extra is not None and config.prune_free_space and current.measured_fraction >= .65:
                free = _free_space(base, current, frame, measured_only=False)
                change = refresh_region(track, view, frame, free)
                if change is not None:
                    base, cleared = change
        else:
            base, cleared = self._prune_surface(track, view, frame)
            keep_radius = max(0.026, 1.40 * config.voxel_m)
            repeat = previous.surface.tree.query(current.xyz[admit], distance_upper_bound=keep_radius)[0]
            admit[admit] = np.isfinite(repeat)
            if config.refresh_surfaces and current.measured_count < len(current.xyz):
                # Repeated depth completion can reproduce its own errors. Keep
                # holes inside the model, but require measured support before
                # extending the model or filling an area just cleared by rays.
                inferred = np.flatnonzero(admit & ~current.measured)
                if len(inferred):
                    if cleared is not None:
                        supported = base.measured_tree.query(current.xyz[inferred], distance_upper_bound=keep_radius)[0]
                        admit[inferred] = np.isfinite(supported)
                    else:
                        admit[inferred] = _box_support(current.xyz[inferred], anchor, .5 * config.voxel_m)
            if growth is not None:
                admit |= growth
        if extra is not None:
            admit |= extra
        if cleared is not None and config.refresh_surfaces:
            replace_patch(track, current, frame, cleared, admit)
        surface = _merge_surface(base, current, admit, config)
        if surface is not track.surface:
            track.surface = surface
            partial = anchor.partial if growth is None else anchor.partial and observed.partial
            upright = config.refresh_surfaces and supported_upright(track, surface, anchor.yaw)
            fitted = _fit_box(surface, anchor.yaw, partial, upright=upright)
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
            turned = not observed.partial and self.refit_heading(track, frame.stamp_ns, changed_extent=growth is not None)
            if growth is not None:
                return "extent_expanded"
            if cleared is not None:
                return "surface_pruned"
            if turned:
                return "box_reoriented"
        elif not observed.partial and self.refit_heading(track, frame.stamp_ns):
            return "box_reoriented"

    def _settle_surface(self, track, view, frame):
        """Rebuild the reference once complete views agree after a movement."""
        prior = track.geometry_views
        obs = view.observation.box
        anchor = track.anchor
        anchor_span = anchor.diagonal
        span = obs.diagonal
        if (obs.partial or np.linalg.norm(obs.center - anchor.center) > max(0.13, 0.55 * anchor_span)
                or not 0.55 * anchor_span <= span <= 1.65 * anchor_span):
            prior.clear()
            return False
        if prior:
            previous = prior[-1].surface
            current = view.surface
            if _mutual_overlap(previous, current, 0.044) < 0.70:
                prior.clear()
        prior.append(view)
        if len(prior) < 3:
            return False
        anchored = (not track.has_established_extent or covers_extent(anchor, view.surface.xyz, 0.75))
        settled = "settled"
        if not anchored or shortens_end_on_axis(anchor, view.surface.xyz, frame.T_map_camera[:3, 3]):
            if (track.last_motion_ns is None or frame.stamp_ns - track.last_motion_ns > 4_000_000_000
                    or not self._settled_pose_supported(track, view, prior[-2], frame)):
                prior.clear()
                track.settling_geometry = False
                return False
            settled = "landing_pose_corrected"
        self.seed_surface(track, _representative(prior))
        self.refit_heading(track, frame.stamp_ns, changed_extent=True)
        prior.clear()
        track.settling_geometry = False
        return settled

    def transport_shape(self, track, view, frame):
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
            self.refit_heading(track, frame.stamp_ns)
        return True
