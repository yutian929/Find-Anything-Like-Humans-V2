"""Match observations and verify whether an apparent match replaced an earlier instance."""

from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .observed_geometry import _box_support, _clear_view, _different_surface_color
from .presence import observed_support_plane
from .registration_consistency import local_reference
from .shape import panel_alignment, panel_normal
from .surface_fusion import _extends_shape
from .track_state import _Pair


def _plausible_pairs(views, tracks, radius):
    boxes_a = [view.observation.box for view in views]
    boxes_b = [track.box for track in tracks]
    centers_a = np.stack([box.center for box in boxes_a])
    centers_b = np.stack([box.center for box in boxes_b])
    scales_a = np.array([box.diagonal for box in boxes_a])
    scales_b = np.array([box.diagonal for box in boxes_b])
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
    # With disjoint envelopes even a single nearest neighbour is impossible.
    # Retain the original allowance for planar alignment and extent growth.
    gap_limit = np.where(plane_pair, max(radius * 1.65, 0.18), min(radius * 1.65, max(radius, .055)))
    # A broad observation may extend much farther than the visible fragment
    # used to register the instance. Surface and mask evidence still decide the match.
    center_limit = np.maximum(np.maximum(0.30, scale * 0.85 + 0.16), 0.54 * largest + 0.08)
    plausible = (gap <= gap_limit[..., None]).all(axis=2) & (delta <= center_limit)
    # Evaluate the lower, thinner member of each pair against the body above
    # it. A cropped view needs stronger evidence of being confined to the foot.
    height_a = np.asarray([box.size[2] for box in boxes_a])[:, None]
    height_b = np.asarray([box.size[2] for box in boxes_b])[None, :]
    a_is_lower = centers_a[:, None, 2] <= centers_b[None, :, 2]
    lower = np.where(a_is_lower, height_a, height_b)
    upper = np.where(a_is_lower, height_b, height_a)
    cropped = np.where(a_is_lower, np.array([box.partial for box in boxes_a])[:, None],
                       np.array([box.partial for box in boxes_b])[None, :])
    dz = np.abs(centers_a[:, None, 2] - centers_b[None, :, 2])
    shallow = np.where(upper >= 0.30, np.minimum(0.11, 0.057 + 0.09 * upper), 0.045)
    foot = ((~cropped & (upper > 0.14) & (dz >= 0.30 * upper))
            | ((upper >= 0.30) & (dz >= 0.44 * upper)))
    plausible &= ~(foot & (lower < shallow))
    return np.argwhere(plausible), delta, scale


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
    span = track.box.diagonal
    if (box.partial or view.surface.measured_count < 8
            or not 0.60 * span <= box.diagonal <= 1.60 * span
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


class ObservationMatcher:
    """Compare the current observations to plausible tracks and solve a single assignment."""

    def __init__(self, config):
        self.config = config

    def _pair(self, view, track, projected, delta, scale):
        current, previous = view.surface, track.surface
        cells = projected.cells
        mask_support = np.count_nonzero(view.cell_support[cells]) / len(cells) if len(cells) else 0.0
        anchor = track.anchor
        box = view.observation.box
        if self.config.guard_part_identity and anchor is not None and not box.partial:
            # A clipped cabinet is still much larger than its knobs, outlets,
            # or an item resting on top. These must not take over its ID.
            if not anchor.partial:
                if mask_support < .32 and box.diagonal < .48 * anchor.diagonal:
                    return None
            elif (track.global_id is not None and anchor.diagonal >= .45 and mask_support < .24
                  and box.diagonal < .40 * anchor.diagonal and view.observation.label != track.label):
                return None
        radius = self.config.surface_distance_m
        distance = previous.tree.query(current.association_xyz, distance_upper_bound=radius)[0]
        cover = np.count_nonzero(np.isfinite(distance)) / len(distance)
        panel_offset = None
        if anchor is not None and mask_support >= 0.17:
            panel = panel_alignment(previous, anchor, current, box)
            if panel is not None:
                panel_offset, aligned = panel
                if np.mean(aligned <= 0.045) >= np.mean(distance <= 0.045):
                    distance = aligned
                    cover = float(np.mean(np.isfinite(distance)))
        near_cover = np.count_nonzero(distance <= 0.038) / len(distance)
        # The low-overlap branch below rejects these before assignment.
        # Expansion needs mask_support >= .44, so no extension can override it.
        if mask_support < .40 and cover < self.config.min_surface_overlap:
            return None
        enclosing = False
        expanding = False
        if anchor is not None and (anchor.partial or anchor.size.max() >= 0.34 or anchor.size.min() >= 0.085):
            # Lifting the enclosing-mask veto needs actual observed extension,
            # not just a larger detection box.
            if (mask_support >= 0.44 and (cover < self.config.min_surface_overlap or near_cover < 0.56)
                    and box.diagonal >= 1.18 * anchor.diagonal):
                margin = np.minimum(0.080, 0.032 + 0.025 * anchor.size)
                expanding = _extends_shape(track, view, margin) is not None
        if self.config.guard_part_identity and anchor is not None and not anchor.partial:
            anchor_span = anchor.diagonal
            observation_span = box.diagonal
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
                    and recent.observation.box.diagonal < 0.72 * anchor.diagonal)
        reference = previous if fragment else recent.surface
        reverse_radius = min(radius, 0.050) if fragment else radius
        points = reference.association_xyz if panel_offset is None else reference.association_xyz + panel_offset
        reverse = current.tree.query(points, distance_upper_bound=reverse_radius)[0]
        reverse_cover = np.count_nonzero(np.isfinite(reverse)) / len(reverse)
        if (self.config.protect_distinct_views and not expanding and panel_offset is None and track.global_id is not None and
                not view.observation.box.partial and len(current.xyz) >= 22 and
                view.observation.box.diagonal >= 0.14 and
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
            if reference.mask_support - pair.mask_support < 0.30 or pair.cost < reference.cost - 0.10:
                continue
            small, large = views[row].cell_support, views[other].cell_support
            small_area = np.count_nonzero(small)
            intersection = np.count_nonzero(small & large)
            if 2.2 * small_area > np.count_nonzero(large):
                continue
            close_cost = pair.cost <= reference.cost + self.config.ambiguity_margin
            if close_cost and intersection < 0.48 * small_area:
                yield row, col
            elif (reference.mask_support >= 0.85 and pair.mask_support <= 0.16
                  and self._measured_above_surface(views[row], views[other])):
                yield row, col

    @staticmethod
    def _measured_above_surface(item, support):
        # A strongly matched horizontal surface does not explain a separate
        # compact observation above it, even when the two clouds are close.
        if not _clear_view(item):
            return False
        surface_height = support.surface.measured_xyz[:, 2]
        if len(surface_height) < 48:
            return False
        level = np.median(surface_height)
        if np.count_nonzero(np.abs(surface_height - level) <= 0.025) < 0.65 * len(surface_height):
            return False
        height = item.surface.measured_xyz[:, 2]
        top = np.quantile(surface_height, 0.90)
        return np.count_nonzero(height > top + 0.018) >= max(6, 0.36 * len(height))

    def match(self, views, tracks, projections, result, frame=None):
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
            if track.registration_pending:
                projected = local_reference(track, view, frame, config.surface_distance_m)
                if projected is not None:
                    local = self._pair(view, replace(track, surface=track.last_view.surface), projected,
                                       float(delta[row, col]), float(scale[row, col]))
                    if local is not None and not local.enclosing and (pair is None or local.cost < pair.cost):
                        pair = local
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
