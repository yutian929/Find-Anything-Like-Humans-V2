"""Coordinate instance identity, presence, motion and publication across frames."""

from collections import Counter, deque
from dataclasses import replace
from math import sqrt

import numpy as np

from ..models import Frame
from .association import (
    ObservationMatcher, _appearance_evidence, _plausible_pairs, _replacement_evidence,
    _revisit_similarity, _support_reveals_replacement,
)
from .box_review import large_box, large_clear_volume, support_fit, upright_candidate, upright_fits, weak_box_support
from .cleared_strip import ClearedStripReview, STRIP_REASON
from .complementary_edges import complementary_edges
from .empty_region import DEPARTED_REASON, EMPTY_REASON, review_departures, review_empty_regions
from .extent_review import compact_refit, review_shared_ends
from .facade_review import FRONT_REASON, review_fronts, stationary_front_fit
from .structural_review import STRUCTURE_REASON, structural_checks, structural_refit
from .range_review import review_range_fragments
from .small_revisit import review_small_revisits
from .shared_surface import NestedViews, review_shared_surfaces
from .publication import DEPTH_REASON, FRAGMENT_REASON, PANEL_REASON, publication_checks
from .consolidation import Consolidator
from .observed_geometry import (
    _CORNERS, _EMPTY_PROJECTION, _box_support, _cells, _clear_view, _depth_layer,
    _different_surface_color, _fit_box, _free_space, _mutual_overlap, _order_depth_pixels, _project,
    _projections, _subset, _translated, _views, _visible_outside_mask, _voxel_indices, _voxel_rows,
)
from .local_revisit import join_patch, registered_fragments
from .motion_pair import confirmed_landings, paired_moves
from .outline import extend_outline
from .planar_motion import DepthReference, update_faces
from .presence import (
    appearance_clearance, body_cleared, clear_after_turn, comparable_view, exposed_support_clearance,
    remember_thin_observation, repaired_surface_clearance, repeated_background,
    surface_clearance, thin_removal_evidence, confirmed_background, decisive_clearance,
)
from .reference_features import (
    _MAX_SEMANTIC_VIEWS, _keep_reference, _merge_features, _normalized, _reference_confidences,
    _remember_feature,
)
from .registration_consistency import DisputedViews
from .relocation import relocated_surface_clearance
from .sheet_fragments import SheetFragments
from .shape import covers_extent
from .support import support_cleared, support_footprint
from .surface_fusion import (
    SurfaceFusion, _combine_faces, _combine_support_surfaces, _extends_shape, _merge_surface,
    _representative,
)
from .surface_updates import MeasuredSurfaceMap
from .track_state import Track, TrackerConfig, Update, _Pair, _Projected, _Surface, _View
from .view_completion import reobserved_volumes
from .view_surface import AdaptiveSurfaceMap, ViewSurfaceMap
from .compact_evidence import displaced_neighbours, continued_neighbours
from .view_consistency import shared_motion, recover_compact, already_supported, refit_compact


class MapTracker:
    """Integrate one capture at a time into an instance map."""

    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self._matcher = ObservationMatcher(self.config)
        self._fusion = SurfaceFusion(self.config)
        self._strip_review = ClearedStripReview()
        self._disputed = DisputedViews()
        self._sheet_fragments = SheetFragments()
        self._frame_intervals = deque(maxlen=7)
        self._distinct_masks = set()
        self._small_neighbours = {}
        self._nested = NestedViews()
        history_size = 4 if self.config.semantic_relocation_m else (2 if self.config.fast_clearance else 1)
        self._depth_history = deque(maxlen=history_size)
        self._recent_departures = set()
        self._motion_gap_s = .90 if self.config.move_max_gap_s is None else self.config.move_max_gap_s
        self.tracks: dict[int, Track] = {}
        self._next_track_id = 1
        self._next_global_id = 1
        self._previous_frame_ns = None
        self._last_stamp_ns = None
        self.aliases: dict[str, str] = {}
        self._consolidation = Consolidator(self.config.voxel_m, self.config.refresh_surfaces) if self.config.consolidate_instances else None
        self._held_candidates: set[int] = set()
        mode = self.config.measured_surface_mode
        builders = {"world": MeasuredSurfaceMap, "view": ViewSurfaceMap, "auto": AdaptiveSurfaceMap}
        self.measured_surface = builders[mode]() if mode != "off" else None
        self.measured_surface_delta = None

    def _state(self, track, state, result):
        if track.state != state:
            result.events.append(dict(type="state", track=track.key, previous=track.state, state=state))
            track.state = state
            result.changed_tracks.add(track.local_track_id)

    def review_published_boxes(self, frame, result):
        if not self.config.review_large_boxes:
            return
        if self.config.refresh_surfaces:
            current = [t for t in self.tracks.values() if t.global_id is not None
                       and t.last_seen_ns == frame.stamp_ns and t.state == "present"
                       and not self._recent_motion(t, frame.stamp_ns)]
            fits = []
            for track in current:
                if track.hits % 8 == 0:
                    fitted = support_fit(track, self.config.voxel_m)
                    if fitted is not None:
                        fits.append((track, fitted, "support_refit"))
            solids = [t for t in current if upright_candidate(t)]
            if any(t.hits % 10 == 0 or t.last_box_refit_ns == frame.stamp_ns for t in solids):
                fits.extend((t, box, "upright_refit") for t, box in upright_fits(solids))
            for track, fitted, event in fits:
                track.box = track.anchor = fitted
                track.geometry_revision += 1
                track.box_fitted_revision = track.geometry_revision
                track.last_box_refit_ns = frame.stamp_ns
                result.changed_tracks.add(track.local_track_id)
                result.events.append(dict(type=event, track=track.key))
            for track in current:
                if structural_refit(track, frame, self.config.voxel_m):
                    result.changed_tracks.add(track.local_track_id)
                    result.events.append(dict(type="detached_refit", track=track.key))
            # A partial view can verify an existing closed face even if the
            # detector does not return another whole-object mask.
            for track in self.tracks.values():
                if track.state != "out_of_view" and compact_refit(track, frame, self.config.voxel_m):
                    result.changed_tracks.add(track.local_track_id)
                    result.events.append(dict(type="compact_end_refit", track=track.key))
                hinge = track.articulation
                if (track.global_id is None or track.state in ("absent", "moving") or hinge is None
                        or hinge.pending_ns != frame.stamp_ns or track.negative_hits):
                    continue
                box = stationary_front_fit(track)
                if box is None:
                    continue
                track.box = box
                track.geometry_revision += 1
                track.box_fitted_revision = track.geometry_revision
                track.last_box_refit_ns = frame.stamp_ns
                result.changed_tracks.add(track.local_track_id)
                result.events.append(dict(type="closed_front_refit", track=track.key))
        withheld = publication_checks(
            self.tracks.values(), frame.stamp_ns, check_panels=self.config.consolidate_instances,
            motion_gap_s=max(self.config.absence_reset_s, self._motion_gap_s),
            separate=self._consolidation.distinct_views if self._consolidation else None,
        )
        if self.config.refresh_surfaces and self.config.consolidate_instances:
            withheld.update(self._strip_review.review(self.tracks.values(), frame))
            withheld.update(structural_checks(self.tracks.values(), frame.stamp_ns,
                                              self._consolidation.distinct_views))
            review_fronts(self.tracks.values(), frame.stamp_ns, self._consolidation.distinct_views,
                          self.config, withheld, result)
            if self.config.fast_clearance:
                previous = (self._depth_history[-2] if len(self._depth_history) >= 2
                            and self._depth_history[-1].stamp_ns == frame.stamp_ns else None)
                review_empty_regions(self.tracks.values(), frame, previous, withheld)
                review_departures(self.tracks.values(), frame, previous, self._nested, withheld)
            review_shared_ends(self.tracks.values(), frame.stamp_ns, self.config.voxel_m, withheld, result)
            review_shared_surfaces(self.tracks.values(), frame.stamp_ns,
                                   self._consolidation.distinct_views, withheld, self._distinct_masks,
                                   self._nested, self._consolidation.independent_views)
            self._disputed.review(self.tracks.values(), frame, self._separate, withheld)
            review_range_fragments(self.tracks.values(), frame.stamp_ns, self._consolidation.distinct_views,
                                   withheld, self._distinct_masks)
            review_small_revisits(self.tracks.values(), frame.stamp_ns, self._consolidation.distinct_views,
                                  withheld, self._distinct_masks, self._small_neighbours)
        for track in self.tracks.values():
            if track.global_id is None or track.state == "absent":
                continue
            reason = track.box_review_reason
            if (reason in (DEPTH_REASON, FRAGMENT_REASON, PANEL_REASON, STRIP_REASON,
                           STRUCTURE_REASON, FRONT_REASON, EMPTY_REASON, DEPARTED_REASON)
                    or (reason is None and track.global_id in withheld)):
                new_reason = withheld.get(track.global_id)
            elif not large_box(track.box):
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
        spans = np.array([view.observation.box.diagonal for view in views])
        masks = [view.cell_support if view.observation.mask_cells is None else view.observation.mask_cells
                 for view in views]
        blocked = set()
        for track in revisits:
            nearby = ((lower <= track.surface.upper) & (upper >= track.surface.lower)).all(axis=1)
            span = track.box.diagonal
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
                    > max(0.05, 0.25 * view.observation.box.diagonal)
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

    def _verified_return(self, view, stamp):
        config = self.config
        if (not config.fast_clearance or self._previous_frame_ns is None or config.confirm_deadline_s is None
                or (stamp - self._previous_frame_ns) * 1e-9 < config.confirm_deadline_s
                or not _clear_view(view) or view.surface.measured_fraction < .75
                or view.surface.measured_count < max(48, config.min_depth_samples)):
            return False
        box = view.observation.box
        horizon = 3 * (config.removal_evidence_window_s or config.absence_reset_s)
        for old in self.tracks.values():
            if (old.state != 'absent' or old.last_negative_ns is None or old.box.partial
                    or not 0 < stamp - old.last_negative_ns <= horizon * 1e9
                    or np.linalg.norm(box.center - old.box.center) > min(.10, .12 * old.box.diagonal)
                    or not .8 < box.diagonal / max(.01, old.box.diagonal) < 1.2
                    or _appearance_evidence(old, view) != 'agree' or _different_surface_color(old.surface, view.surface)
                    or _mutual_overlap(old.surface, view.surface, .06, measured=True) < .20):
                continue
            for prior in self.tracks.values():
                if (prior.global_id is None and prior.last_seen_ns == self._previous_frame_ns
                        and _clear_view(prior.last_view) and _appearance_evidence(prior, view) == 'agree'
                        and np.linalg.norm(prior.box.center - box.center) < min(config.move_max_m, .5 * box.diagonal)
                        and .7 * box.diagonal < prior.box.diagonal < 1.35 * box.diagonal):
                    return True
        return False

    def _promote(self, track, stamp, result):
        config = self.config
        elapsed = (stamp - track.first_seen_ns) * 1e-9
        if (track.global_id is not None or elapsed < config.confirm_span_s
                or track.local_track_id in self._held_candidates):
            return
        if track.hits < config.confirm_hits:
            if (config.confirm_deadline_s is None or elapsed < config.confirm_deadline_s
                    or track.hits != 2 or track.first_seen_ns != self._previous_frame_ns):
                return
            # With widely spaced frames, two independent measurements of the
            # same full surface can justify publication before the count quorum.
            views = track.geometry_views[-2:]
            if len(views) < 2 or any(not _clear_view(v) or v.surface.measured_count < config.min_depth_samples
                                      for v in views):
                return
            radius = min(config.surface_distance_m, 2 * config.voxel_m)
            if _mutual_overlap(views[0].surface, views[1].surface, radius, measured=True) < .75:
                return
        self._confirm(track, stamp, result)

    def _confirm(self, track, stamp, result):
        candidate = track.key
        track.global_id = self._next_global_id
        self._next_global_id += 1
        track.state = "present"
        representative = _representative(track.geometry_views)
        self._fusion.seed_surface(track, representative)
        if self.config.complement_views:
            self._fusion.complement_seed(track, representative, track.geometry_views)
        track.geometry_views.clear()
        track.last_fusion_ns = stamp
        result.changed_tracks.add(track.local_track_id)
        result.events.append(dict(type="confirmed", track=track.key, candidate=candidate))

    def _integrate(self, track, view, frame, result, *, moved=False, hold_geometry=False):
        stamp = frame.stamp_ns
        obs = view.observation
        if moved:
            track.registration_pending = False
            track.articulation = None
            track.face_checked_anchor = None
        elif track.articulation is not None and track.articulation.angle:
            hold_geometry = True
        if moved:
            distance = float(np.linalg.norm(obs.box.center - track.box.center))
            result.events.append(dict(type="moved", track=track.key, displacement_m=round(distance, 4)))
            carried = self._fusion.transport_shape(track, view, frame)
            if not carried:
                self._fusion.seed_surface(track, view)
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
            revision = track.geometry_revision
            change = self._fusion.fuse_surface(track, view, frame)
            if self.config.refine_compact and revision != track.geometry_revision:
                refit_compact(track, view, frame)
            if change is not None:
                result.events.append(dict(type=change, track=track.key, local_id=obs.local_id))
            track.last_fusion_ns = stamp
        elif hold_geometry:
            track.free_cells.clear()
        last_top = track.last_view.outline_top
        track.hits += 1
        track.labels[obs.label] += 1
        track.last_seen_ns = stamp
        track.last_view = view
        track.left_view = False
        track.resume_pending = False
        track.revisit_wait_ns = None
        track.replacement = None
        self._reset_negative_presence(track)
        track.clearance_history = None
        track.pending_move = None
        track.motion_origin = None
        track.presence = {"evidence": "matched"}
        _remember_feature(track, view, stamp)
        if track.global_id is not None:
            self._state(track, "moving" if moved else "present", result)
        self._promote(track, stamp, result)
        if (self.config.silhouette_bounds and track.global_id is not None and not moved and not hold_geometry
                and not (track.articulation and track.articulation.side)):
            bounded = extend_outline(track.box, last_top, view.outline_top)
            if bounded is not track.box:
                track.box = bounded
                track.geometry_revision += 1
                result.events.append(dict(type="outline_extended", track=track.key))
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

    def _presence(self, track, projected, frame, result, thin_evidence=None, arrivals=()):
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
            track.clearance_history = None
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
            if not clear_after_turn(track, projected, frame, far, count, config):
                verified = False
                partial_clearance = True
            elif track.support is not None:
                verified = (count >= 0.45 * track.surface.measured_count
                            and support_cleared(track.xyz, track.surface.measured, projected.rows, far, track.support))
                partial_clearance = not verified
            else:
                verified = body_cleared(track.xyz, track.surface.measured, projected.rows[far], track.box)
                partial_clearance = not verified
        footprint = max(track.box.size[:2])
        shallow = track.box.size[2] < min(0.065, 0.45 * footprint)
        if not verified and not partial_clearance and track.support is None and not shallow:
            evidence = surface_clearance(track, projected, frame, delta, valid, person, config)
            if evidence is not None:
                track.presence = evidence
                track.negative_hits = evidence["absence_checks"]
                track.clearance_history = None
                result.events.append(dict(type="removed", track=track.key, **evidence))
                self._state(track, "absent", result)
                return
        if not verified and arrivals:
            displaced = relocated_surface_clearance(track, projected, frame, arrivals, backed, far, near, delta, config)
            if displaced is not None:
                if track.presence.get("destination") != displaced["destination"]:
                    self._reset_negative_presence(track)
                state = self._negative_presence(track, frame.stamp_ns)
                track.presence = dict(displaced, absence_checks=track.negative_hits)
                if state == "absent":
                    result.events.append(dict(type="removed", track=track.key, **displaced))
                self._state(track, state, result)
                return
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
        appearance = None
        if (not partial_clearance and not shallow and not repaired_clear
                and (not verified or (config.fast_clearance and max(track.box.size) < .25 and n_far < .85 * count))):
            appearance = appearance_clearance(track, projected, frame, backed, far, delta, config)
        if (verified or repaired_clear) and appearance is None:
            state = self._negative_presence(track, stamp)
            evidence = "repaired_surface_cleared" if repaired_clear else "visible_behind"
        elif appearance is not None:
            if config.fast_clearance and self._depth_history and confirmed_background(
                    track, projected, frame, self._depth_history[-1], backed, delta, appearance, config):
                appearance['dual_background'] = True
            if (config.fast_clearance and track.presence.get('evidence') == appearance['evidence']
                    and track.negative_hits and track.last_negative_ns == self._previous_frame_ns):
                prior = next((p for p in self._depth_history if p.stamp_ns == self._previous_frame_ns), None)
                if prior is not None and repeated_background(track, projected, frame, prior, backed, delta):
                    appearance['repeated_background'] = True
            if track.presence.get('evidence') not in (appearance['evidence'], 'insufficient_depth', 'visible_behind'):
                self._reset_negative_presence(track)
            state = self._negative_presence(track, stamp)
            track.presence = dict(appearance, absence_checks=track.negative_hits)
            if state == 'absent':
                result.events.append(dict(type='removed', track=track.key, **track.presence))
            self._state(track, state, result)
            return
        elif partial_clearance:
            track.clearance_history = None
            self._reset_negative_presence(track)
            state, evidence = "unknown", "partial_clearance"
        elif occlusion >= 0.38 or np.mean(person) >= 0.45:
            track.clearance_history = None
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

    @staticmethod
    def _strong_clearance(track):
        evidence = track.presence
        count = evidence.get('valid', 0)
        if track.box.partial or (track.articulation and track.articulation.side):
            return False
        if evidence.get("evidence") == "translated_body_cleared":
            return evidence["surface_overlap"] >= .84 and evidence["face_clear"] >= 64
        if not count:
            return False
        if evidence.get('evidence') == 'visible_behind':
            return (count >= .5 * track.surface.measured_count and evidence['farther'] >= .85 * count
                    and evidence['nearer'] < .10 * count)
        return (evidence.get('evidence') == 'color_depth_clearance' and evidence['changed'] >= .50 * count
                and evidence['passed'] >= .75 * count and evidence['retained'] <= .08 * count)

    def _recent_motion(self, track, stamp):
        return (track.last_motion_ns is not None and
                (stamp - track.last_motion_ns) * 1e-9 <= self._motion_gap_s)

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
        support = _mutual_overlap(previous.surface, view.surface, radius, offset)
        return (offset, support - 0.08 * displacement) if support >= 0.70 else None

    def _compact_translation(self, previous, view, frame):
        """Check a short rigid displacement against both measured depth images."""
        old, new = previous.observation.box, view.observation.box
        span = old.diagonal
        if (not 0.026 <= np.linalg.norm(new.center - old.center) <= min(0.27, self.config.move_max_m)
                or old.size.max() > 0.55 or not _clear_view(previous) or not _clear_view(view)
                or np.linalg.norm(view.observer - previous.observer) > 0.075
                or _different_surface_color(previous.surface, view.surface)):
            return False
        a, b = np.sort(old.size), np.sort(new.size)
        if np.min((np.minimum(a, b) + 0.025) / (np.maximum(a, b) + 0.025)) < 0.61:
            return False

        reference, current = previous.surface, view.surface
        offset = np.median(current.measured_xyz, axis=0) - np.median(reference.measured_xyz, axis=0)
        if not 0.032 <= np.linalg.norm(offset) <= min(0.25, self.config.move_max_m):
            return False
        voxel_radius = 0.5 * sqrt(3.0) * self.config.voxel_m
        radius = float(np.clip(max(0.11 * span, voxel_radius), 0.018, 0.035))
        similarity = _mutual_overlap(reference, current, radius, offset, measured=True)
        if similarity < 0.70:
            return False
        stationary = reference.measured_tree.query(current.measured_xyz, distance_upper_bound=radius)[0]
        if similarity - np.isfinite(stationary).mean() < 0.14:
            return False

        projected = _project(reference, frame)
        actual = frame.raw_depth.flat[projected.pixels]
        delta = actual - projected.depth
        measured = projected.measured & np.isfinite(actual) & (actual > 0.10)
        if frame.person_mask is not None:
            measured &= ~frame.person_mask.flat[projected.pixels]
        margin = 0.020 + 0.006 * projected.depth ** 2
        changed = measured & (np.abs(delta) > margin)
        rows = np.flatnonzero(changed)
        if len(rows) < max(8, 0.17 * len(reference.measured_xyz)):
            return False
        # A nearer surface counts only if the new observation explains it.
        y, x = np.divmod(projected.pixels[rows], frame.raw_depth.shape[1])
        rays = np.column_stack((x, y, np.ones(len(rows)))) @ np.linalg.inv(frame.K).T
        pose = frame.T_map_camera
        xyz = (rays * actual[rows, None]) @ pose[:3, :3].T + pose[:3, 3]
        seen_at_destination = np.isfinite(current.measured_tree.query(xyz, distance_upper_bound=0.040)[0])
        return np.count_nonzero((delta[rows] > 0) | seen_at_destination) >= max(8, 0.17 * len(reference.measured_xyz))

    def _match_motion(self, track, view, frame, result):
        stamp = frame.stamp_ns
        moved = hold = False
        step = origin = None
        config = self.config
        gap = (stamp - track.last_seen_ns) * 1e-9
        if track.global_id is not None and config.move_max_m > 0:
            previous = track.last_view
            active = self._recent_motion(track, stamp)
            if gap <= self._motion_gap_s:
                size = previous.observation.box.diagonal
                minimum = max(0.035 if active else 0.045, min(0.18, size * 0.18))
                proposed = self._translation(previous, view, minimum)
                if proposed is not None:
                    step, support = proposed
                    # A shifted surface should agree substantially better after
                    # translation than at the previous pose.
                    unshifted = previous.surface.tree.query(view.surface.xyz, distance_upper_bound=0.035)[0]
                    if support - np.mean(np.isfinite(unshifted)) > 0.17:
                        old_step = track.motion_step
                        coherent = (old_step is not None
                                    and float(old_step @ step) > 0.2 * np.linalg.norm(old_step) * np.linalg.norm(step))
                        moved, hold = active or coherent, True
                    else:
                        step = None
                if active and not moved and np.linalg.norm(view.observation.box.center - track.box.center) > minimum:
                    hold = True
            # Spatial association already matched the object. Give the
            # two-observation depth check time for slower mapping frames.
            if (not moved and not active and track.support is None
                    and gap <= max(self._motion_gap_s, config.absence_reset_s)):
                reference = track.motion_origin or previous
                if self._compact_translation(reference, view, frame):
                    stable = np.linalg.norm(view.observation.box.center - previous.observation.box.center) <= 0.027
                    moved = track.motion_origin is not None and stable
                    hold = not moved
                    origin = reference if hold else None
                    if moved and config.check_shared_motion and already_supported(track, view, frame):
                        moved = hold = False
                        step = None
        self._integrate(track, view, frame, result, moved=moved, hold_geometry=hold)
        track.motion_step = step
        track.motion_origin = origin

    def _move_score(self, track, view, stamp):
        previous, last_stamp = track.pending_move or (track.last_view, track.last_seen_ns)
        if (stamp - last_stamp) * 1e-9 > self._motion_gap_s:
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
        unresolved = [t.articulation for t in tracks if t.articulation and t.articulation.whole
                      and t.articulation.verified and (t.articulation.angle or t.state in ("unknown", "occluded"))]
        if unresolved:
            for row, view in enumerate(views):
                target = matches.get(row)
                if target is not None and target.global_id is not None:
                    continue
                if any(part.mixed_reference_view(view, frame) for part in unresolved):
                    if target is None:
                        deferred.add(row)
                    else:
                        self._held_candidates.add(target.local_track_id)
        taken = {track.local_track_id for track in matches.values()}
        choices = []
        for row, view in enumerate(views):
            if row in matches or row in deferred:
                continue
            for track in tracks:
                if (track.local_track_id in taken or track.global_id is None or track.state == "absent" or
                        not (track.pending_move or track.motion_step is not None or
                             self._recent_motion(track, frame.stamp_ns) or
                             track.presence.get("evidence") in ("visible_behind", "exposed_support")
                             or (track.clearance_history is not None and track.clearance_history.samples
                                 and track.clearance_history.samples[-1][0] == frame.stamp_ns
                                 and views[row].observation.label in track.labels
                                 and _appearance_evidence(track, views[row]) != "conflict"))):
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
            # A single-view confirmation can catch an object still in transit.
            # Its old site has already cleared, and the candidate above has
            # passed the bidirectional translation and uniqueness checks.
            in_transit = (self.config.verify_new_positions and track.hits == 1
                          and track.presence.get("evidence") == "visible_behind"
                          and track.last_seen_ns == self._previous_frame_ns and score >= .72
                          and _clear_view(views[row]) and _appearance_evidence(track, views[row]) != "conflict")
            if (track.pending_move is not None or track.motion_step is not None
                    or self._recent_motion(track, stamp) or in_transit):
                self._integrate(track, views[row], frame, result, moved=True)
                result.assignments[views[row].observation.local_id] = track.key
                track.motion_step = None
            else:
                track.pending_move = (views[row], stamp)
                self._state(track, "moving", result)
                result.events.append(dict(type="possible_move", track=track.key,
                                          local_id=views[row].observation.local_id))
        return retained

    def _combine_tracks(self, keeper, retired, result, *, adopt_view=False, faces=False, fused=None):
        if (keeper is retired or self.tracks.get(keeper.local_track_id) is not keeper
                or self.tracks.get(retired.local_track_id) is not retired):
            return
        merged_support = None if fused is not None else _combine_support_surfaces(
            keeper, retired.surface, retired.box, retired.support, self.config)
        keep_complete_support = keeper.support is not None and not keeper.box.partial and retired.box.partial
        assembled = fused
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
            self._fusion.store_support(keeper, merged_support)
            keeper.settling_geometry = False
            keeper.last_fusion_ns = max(keeper.last_fusion_ns, retired.last_fusion_ns)
        elif assembled is not None:
            keeper.surface, keeper.box, keeper.combined_span = assembled
            keeper.anchor = keeper.box
            keeper.recent_support = None
            keeper.foreshortened_axis = None
            keeper.support = support_footprint(keeper.xyz, keeper.colors, keeper.box)
            keeper.geometry_revision += 1
            self._fusion.refit_heading(keeper, max(keeper.last_seen_ns, retired.last_seen_ns), changed_extent=True)
            keeper.free_cells.clear()
            keeper.settling_geometry = False
            keeper.last_fusion_ns = max(keeper.last_fusion_ns, retired.last_fusion_ns)
        if retired.global_id is not None:
            for alias, primary in self.aliases.items():
                if primary == retired.key:
                    self.aliases[alias] = keeper.key
            self.aliases[retired.key] = keeper.key
        if fused is not None or (retired.global_id is not None and retired.box.diagonal >= .72 * keeper.box.diagonal):
            _merge_features(keeper, retired)
            keeper.reference_revision += 1
        del self.tracks[retired.local_track_id]
        result.changed_tracks.update((keeper.local_track_id, retired.local_track_id))
        result.events.append(dict(type="consolidated", track=keeper.key, retired=retired.key,
                                  combined_faces=assembled is not None or merged_support is not None))

    def _separate(self, a, b):
        return (self._consolidation.distinct_views(a, b)
                or tuple(sorted((a.local_track_id, b.local_track_id))) in self._distinct_masks)

    def _join_revisits(self, frame, projections, result, views=()):
        """Retain the first global ID and transfer the newest observation atomically."""
        horizon = self.config.removal_evidence_window_s or self.config.candidate_timeout_s
        pairs = self._consolidation.revisited_bodies(
            self.tracks.values(), projections, frame, result.assignments, horizon)
        for keeper, other in pairs:
            # Clip incoming samples to measured neighbours inside a fixed
            # envelope, so a drifting background cannot grow the object.
            current = other.surface
            inside = current.measured & _box_support(current.xyz, keeper.box, .055)
            distance = keeper.surface.measured_tree.query(current.xyz[inside], distance_upper_bound=.070)[0]
            inside[inside] = np.isfinite(distance)
            if inside.sum() < .5 * current.measured_count:
                continue
            combined = _merge_surface(keeper.surface, current, inside, self.config)
            box = _fit_box(combined, keeper.box.yaw, False)
            if box.diagonal > 1.15 * keeper.box.diagonal + .025:
                continue

            self._consolidation._retire(keeper, other, frame.T_map_camera[:3, 3], remember_faces=False)
            keeper.last_seen_ns = other.last_seen_ns
            keeper.last_view = other.last_view
            keeper.recent_geometry = other.recent_geometry
            keeper.thin_reference = other.thin_reference
            keeper.left_view = keeper.resume_pending = False
            keeper.revisit_wait_ns = keeper.clearance_history = None
            keeper.articulation = keeper.face_checked_anchor = None
            keeper.presence = dict(other.presence)
            keeper.hits += other.hits
            keeper.labels.update(other.labels)
            self._reset_negative_presence(keeper)
            self._state(keeper, "present", result)
            self._combine_tracks(keeper, other, result, fused=(combined, box, keeper.box.diagonal))
            for local_id, key in result.assignments.items():
                if key == other.key:
                    result.assignments[local_id] = keeper.key
            for pair in result.associations:
                if pair["selected"] and pair["track"] == other.key:
                    pair["track"] = keeper.key

        # Resolve dormant pieces only after revisiting their stronger parent.
        # Keep the parent's latest view, presence counters and reference time.
        for body, piece, shift, support in registered_fragments(
                self.tracks.values(), frame.stamp_ns, self._consolidation.distinct_views):
            fused = join_patch(body, piece, shift, support, self.config)
            self._consolidation._retire(body, piece, frame.T_map_camera[:3, 3], remember_faces=False)
            self._combine_tracks(body, piece, result, fused=fused)
            result.events[-1].update(registration=shift.tolist(), support_extension=support)

        for body, piece, fused in complementary_edges(
                self.tracks.values(), frame.stamp_ns, self._consolidation.distinct_views, self.config):
            self._consolidation._retire(body, piece, frame.T_map_camera[:3, 3], remember_faces=True)
            self._combine_tracks(body, piece, result, fused=fused)

        for body, copy, admit in reobserved_volumes(
                self.tracks.values(), frame.stamp_ns, self._consolidation.distinct_views):
            merged = _merge_surface(body.surface, copy.surface, admit, self.config)
            self._consolidation._retire(body, copy, frame.T_map_camera[:3, 3], remember_faces=False)
            self._combine_tracks(body, copy, result, fused=(merged, body.box, body.combined_span))

        unassigned = [v for v in views if v.observation.local_id not in result.assignments]
        for body, piece, fused in self._sheet_fragments.joins(
                self.tracks.values(), frame.stamp_ns, self._separate, self.config, unassigned):
            self._consolidation._retire(body, piece, frame.T_map_camera[:3, 3], remember_faces=True)
            body.articulation = body.face_checked_anchor = None
            self._combine_tracks(body, piece, result, fused=fused)
            result.events[-1]["sheet_join"] = True

    def project_active(self, frame):
        """Read only the last committed surfaces and the incoming camera geometry."""
        active = [track for track in self.tracks.values() if track.state != "absent"]
        return _projections(active, frame)

    def update(self, frame: Frame, *, projections=None) -> Update:
        stamp = frame.stamp_ns
        if frame.person_mask is not None and not frame.person_mask.any():
            # Avoid projecting each observation back onto an empty exclusion mask.
            frame = replace(frame, person_mask=None)
        if self._last_stamp_ns is not None and stamp <= self._last_stamp_ns:
            raise ValueError("Map frames must have strictly increasing capture timestamps")
        if self.config.move_max_gap_s is None and self._last_stamp_ns is not None:
            interval = (stamp - self._last_stamp_ns) * 1e-9
            horizon = self.config.removal_evidence_window_s or self.config.absence_reset_s
            if interval <= horizon:
                self._frame_intervals.append(interval)
                self._motion_gap_s = min(horizon,
                                         max(.90, 1.25 * float(np.median(self._frame_intervals))))
        self._previous_frame_ns = self._last_stamp_ns
        self._last_stamp_ns = stamp
        result = Update()
        self._held_candidates.clear()
        for track_id, track in list(self.tracks.items()):
            if track.global_id is None and (stamp - track.last_seen_ns) * 1e-9 > self.config.candidate_timeout_s:
                result.events.append(dict(type="expired", track=track.key))
                del self.tracks[track_id]
            if track.motion_step is not None and (stamp - track.last_seen_ns) * 1e-9 > self._motion_gap_s:
                track.motion_step = None
            if track.pending_move and (stamp - track.pending_move[1]) * 1e-9 > self._motion_gap_s:
                track.pending_move = None
            if (track.replacement is not None
                    and (stamp - track.replacement.last_seen_ns) * 1e-9 >
                    (self.config.replacement_max_gap_s or self.config.absence_reset_s)):
                track.replacement = None
        # Confirmed departures are history. Only active tracks can keep an ID.
        tracks = [track for track in self.tracks.values() if track.state != "absent"]
        views = _views(frame, self.config)
        if projections is None:
            projections = _projections(tracks, frame)
        else:
            # Candidate expiration above can remove rows but cannot create tracks.
            projections = {t.local_track_id: projections[t.local_track_id] for t in tracks}
        measured_faces = (update_faces(tracks, projections, frame, result, self.config, _project, self._motion_gap_s)
                          if self.config.track_planar_motion else set())
        # A candidate may have appeared while the rotation was still pending. Once verified,
        # exclude composite masks before association so they cannot promote that candidate.
        open_parts = [t.articulation for t in tracks if t.local_track_id in measured_faces
                      and t.articulation.angle and not t.articulation.whole]
        if open_parts:
            views = [v for v in views if not any(p.explains_panel(v) for p in open_parts)]
        thin_evidence = {}
        if self.config.check_thin_removal:
            thin_evidence = {track.local_track_id: evidence for track in tracks if track.global_id is not None
                             and (evidence := thin_removal_evidence(track.thin_reference, frame)) is not None}
        # A weaker color change may accompany illumination or depth drift on
        # a matched instance. Only the stronger test preempts association.
        confirmed_thin_evidence = {local_id for local_id, item in thin_evidence.items()
                                   if item["evidence"] == "thin_surface_replaced"}
        assignable = [track for track in tracks if track.local_track_id not in confirmed_thin_evidence]
        matches, deferred = self._matcher.match(views, assignable, projections, result, frame)
        displaced = set()
        if self.config.refine_compact and self.config.check_replacement:
            for row, old in list(displaced_neighbours(assignable, matches, deferred, views, frame)):
                matches[row] = old
                displaced.add(old.local_track_id)
                for pair in result.associations:
                    if pair["local_id"] == views[row].observation.local_id:
                        pair["selected"] = pair["track"] == old.key
                result.events.append(dict(type="compact_neighbour", track=old.key,
                                          local_id=views[row].observation.local_id))
            for row, old in continued_neighbours(assignable, matches, deferred, views, frame, self._previous_frame_ns):
                matches[row] = old
                views[row] = replace(views[row], recovered_match=True)
                result.events.append(dict(type="compact_continued", track=old.key,
                                          local_id=views[row].observation.local_id))
            for row, old in recover_compact(assignable, matches, deferred, views, frame):
                matches[row] = old
                result.events.append(dict(type="compact_revisit", track=old.key,
                                          local_id=views[row].observation.local_id))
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
        paired = set()
        if self.config.semantic_relocation_m and self.config.move_max_m > 0:
            for row, track, proof in paired_moves(assignable, views, matches, deferred, measured_faces,
                                                   self._depth_history, frame, self.config):
                if row in matches:
                    candidate = matches[row]
                    self.tracks.pop(candidate.local_track_id)
                    redirected.discard(row)
                    for pair in result.associations:
                        if pair["track"] == candidate.key:
                            pair["selected"] = False
                    proof["candidate"] = candidate.key
                matches[row] = track
                paired.add(row)
                result.events.append(dict(type="paired_motion", track=track.key,
                                          local_id=views[row].observation.local_id, **proof))
        taken = {track.local_track_id for track in matches.values()}
        shared = (shared_motion(matches, views, self._previous_frame_ns)
                  if self.config.check_shared_motion else set())
        for row, track in matches.items():
            if row in paired:
                self._integrate(track, views[row], frame, result, moved=True)
                track.motion_step = None
            elif row in redirected:
                if row in reconciliation.stationary_reobservations:
                    track.motion_step = None
                self._integrate(track, views[row], frame, result, hold_geometry=True)
            elif track.local_track_id in measured_faces or track.local_track_id in displaced:
                self._integrate(track, views[row], frame, result, hold_geometry=True)
            elif row in shared and not self._recent_motion(track, stamp):
                track.motion_step = None
                self._integrate(track, views[row], frame, result)
            else:
                self._match_motion(track, views[row], frame, result)
            result.assignments[views[row].observation.local_id] = track.key
        horizon = int(max(self.config.candidate_timeout_s,
                          self.config.removal_evidence_window_s or self.config.absence_reset_s) * 1e9)
        observed = {other.key: other for other in matches.values() if other.global_id is not None
                    and not other.box.partial and not (self.config.review_large_boxes and other.box_review_reason)}
        arrivals = tuple(other for other in observed.values() if stamp - other.first_seen_ns <= horizon)
        early_removals = []
        for track in tracks:
            if (track.global_id is not None and track.local_track_id in self.tracks
                    and track.local_track_id not in taken):
                track.free_cells.clear()
                if track.local_track_id in measured_faces:
                    self._reset_negative_presence(track)
                    track.presence = {"evidence": "measured_face"}
                    self._state(track, "present", result)
                    result.changed_tracks.add(track.local_track_id)
                    continue
                motion = track.articulation if self.config.track_planar_motion else None
                if (motion is not None and len(projections[track.local_track_id].rows)
                        and motion.pivot_unresolved(frame)):
                    self._reset_negative_presence(track)
                    track.clearance_history = None
                    track.presence = {"evidence": "pivot_unresolved"}
                    self._state(track, "unknown", result)
                    result.changed_tracks.add(track.local_track_id)
                    continue
                presence = track.presence
                destinations = arrivals
                if track.first_negative_ns is not None and stamp - track.first_negative_ns <= horizon:
                    # Once the first independent ray check identifies a destination,
                    # use the clearance clock until its quorum. At slow capture rates
                    # publishing the landing can consume most of its arrival window.
                    landing = observed.get(track.presence.get("destination"))
                    if landing is not None:
                        destinations = (landing,)
                strong = (self.config.fast_clearance and (self._strong_clearance(track)
                          or (presence.get('evidence') == 'insufficient_depth'
                              and track.negative_hits and max(track.box.size) < .25))
                          and comparable_view(track, frame, self.config))
                self._presence(track, projections[track.local_track_id], frame, result,
                               thin_evidence.get(track.local_track_id), destinations)
                if (self.config.refresh_surfaces and self.config.fast_clearance and track.state == 'unknown'
                        and decisive_clearance(track, projections[track.local_track_id], frame, presence,
                                               observed, self.config)):
                    track.presence['decisive_clearance'] = True
                    early_removals.append(track)
                    result.changed_tracks.add(track.local_track_id)
                    continue
                corroborated = (strong and self._strong_clearance(track)) or track.presence.get('repeated_background')
                if ((track.presence.get('dual_background') or (corroborated and track.negative_hits >= 2))
                        and track.state == 'unknown'
                        and track.last_negative_ns == stamp):
                    early_removals.append(track)
                if track.presence != presence:
                    result.changed_tracks.add(track.local_track_id)
        panels = [track.articulation for track in tracks if track.articulation and track.articulation.side
                  and track.articulation.whole and track.state != 'absent']
        for row, view in enumerate(views):
            if row not in matches and any(panel.explains_panel(view) for panel in panels):
                deferred.add(row)
        moved = self._moves(views, assignable, matches, deferred, frame, result)
        for track in early_removals:
            if track.state == 'unknown' and track.pending_move is None and track.last_seen_ns != stamp:
                result.events.append(dict(type='removed', track=track.key, **track.presence))
                self._state(track, 'absent', result)
        landings = {}
        if (self.config.verify_new_positions and self._depth_history and self.config.confirm_deadline_s is not None
                and stamp-self._depth_history[-1].stamp_ns >= self.config.confirm_deadline_s*1e9):
            # A removal can be confirmed one update before the destination becomes visible.
            removed = {e["track"] for e in result.events if e["type"] == "removed"}
            eligible = removed | self._recent_departures
            departed = [t for t in self.tracks.values() if t.global_id is not None and t.state == "absent"
                        and t.key in eligible
                        and t.presence.get("evidence") in ("repeated_surface_clearance",
                                                         "color_depth_clearance", "visible_behind")]
            candidates = ((row, view) for row, view in enumerate(views)
                          if row not in matches and row not in deferred and row not in moved)
            landings = confirmed_landings(departed, candidates, self._depth_history, frame, self.config)
            self._recent_departures = removed.difference(old.key for old, _ in landings.values())
        else:
            self._recent_departures.clear()
        for row, view in enumerate(views):
            if row not in matches and row not in deferred and row not in moved:
                track = self._new_track(view, stamp, result)
                if row in landings:
                    old, proof = landings[row]
                    # Give one independent vote to a reliable prior when the detection is weak.
                    item = view.observation
                    if (item.confidence < .65 and item.label != old.label and old.labels[old.label] >= 3
                            and old.labels[old.label] >= .65 * sum(old.labels.values())):
                        track.labels = Counter([old.label, item.label])
                        proof["prior_label_vote"] = True
                    self._confirm(track, stamp, result)
                    result.events.append(dict(type='verified_landing', track=track.key, **proof))
                elif self._verified_return(view, stamp):
                    self._confirm(track, stamp, result)
                    result.events.append(dict(type='verified_return', track=track.key))
                else:
                    self._promote(track, stamp, result)
                self._remember_presence(track, view.observation, frame)
                result.assignments[view.observation.local_id] = track.key
        if self._consolidation is not None and self.config.refresh_surfaces and result.assignments:
            self._join_revisits(frame, projections, result, views)
        if self.measured_surface is not None:
            self.measured_surface_delta = self.measured_surface.update(frame)
        if self.config.semantic_relocation_m or self.config.fast_clearance:
            self._depth_history.append(DepthReference(frame.raw_depth.copy(), frame.K.copy(),
                                                      frame.T_map_camera.copy(), stamp,
                                                      None if frame.person_mask is None else frame.person_mask.copy()))
        return result
