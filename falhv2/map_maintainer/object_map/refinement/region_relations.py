"""Mask relationship reconciliation using overlap and RGB region features.

Thresholds are configurable hypotheses, not calibrated object classifiers.
Filtered depth is used only to shrink one original box face after a residual split.
All decisions use the original masks; changed nodes cannot trigger chains.
"""
from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass
class RegionRelationResult:
    indices: np.ndarray
    masks: np.ndarray  # Full detection-indexed array, including changed regions.
    corners: np.ndarray
    sources: dict
    records: list
    elapsed_ms: float
    removed_count: int
    changed_indices: list

    @property
    def rejected_count(self):
        return len({int(i) for record in self.records if record['action']=='reject_both' for i in record['pair']})

    @property
    def merged_count(self):
        return self.removed_count - self.rejected_count


def mask_iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def interior_seeds(mask, count=3):
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1),
                                   cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    if not mask.any():
        return []
    ys, xs = np.nonzero(distance >= max(1., float(distance.max()) * .5))
    if not len(xs):
        ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys))
    y, x = np.unravel_index(distance.argmax(), mask.shape)
    chosen = [np.array([x, y])]
    while len(chosen) < min(count, len(points)):
        nearest = np.min(np.stack([((points - p) ** 2).sum(1) for p in chosen]), axis=0)
        if nearest.max() == 0:
            break
        chosen.append(points[int(nearest.argmax())])
    return np.asarray(chosen).tolist()


def shared_border_horizontal(masks, boxes, i, j, *, min_run=10, axis_ratio=1.5,
                             min_center_shift=.05):
    """Reject related unequal boxes sharing an image edge only horizontally.

    Direction uses original 2D prompt box centers, normalized by the larger
    box dimensions. Vertical/ambiguous layouts are exempt from this guard.
    """
    i,j=int(i),int(j)
    boxes=np.asarray(boxes)
    if boxes.shape!=(len(masks),4) or not np.isfinite(boxes[[i,j]]).all():
        return dict(reject_both=False,reason='invalid_image_boxes')
    areas=np.maximum(boxes[:,2]-boxes[:,0],0)*np.maximum(boxes[:,3]-boxes[:,1],0)
    if min(areas[i],areas[j])<=0 or min(areas[i],areas[j])/max(areas[i],areas[j])>=.95:
        return dict(reject_both=False,reason='no_clear_large_small_box')
    li,si=(i,j) if areas[i]>=areas[j] else (j,i)
    a,b=boxes[li],boxes[si]
    delta=np.abs((a[:2]+a[2:])*.5-(b[:2]+b[2:])*.5)/np.maximum(a[2:]-a[:2],1)
    direction=('horizontal' if delta[0]>min_center_shift and delta[0]>=axis_ratio*delta[1]
               else 'vertical' if delta[1]>min_center_shift and delta[1]>=axis_ratio*delta[0] else 'uncertain')
    def runs(mask):
        result=[]
        for edge in (mask[0],mask[-1],mask[:,0],mask[:,-1]):
            d=np.diff(np.pad(edge.astype(np.int8),1));starts=np.flatnonzero(d==1);ends=np.flatnonzero(d==-1)
            result.append(int((ends-starts).max()) if len(starts) else 0)
        return result
    ra,rb=runs(masks[li]),runs(masks[si])
    shared=[name for name,x,y in zip(('top','bottom','left','right'),ra,rb) if x>=min_run and y>=min_run]
    return dict(reject_both=direction=='horizontal' and bool(shared),direction=direction,
                normalized_center_delta=delta.tolist(),shared_edges=shared,edge_runs=[ra,rb])


class RegionReconciler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.enabled = bool(cfg.get('enabled', False))
        self.min_depth = float(cfg.get('min_depth_m', .1))
        self.max_depth = float(cfg.get('max_depth_m', 7.))
        if (not np.isfinite([self.min_depth, self.max_depth]).all()
                or not 0 < self.min_depth <= self.max_depth):
            raise ValueError('region_relations has invalid depth limits')
        defaults = dict(duplicate_iou=.8, duplicate_area_ratio=.95, containment=.9,
                        near_containment=.8, feature_same=.85, feature_different=.75)
        for name, default in defaults.items():
            value = float(cfg.get(name, default))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'region_relations.{name} must be finite and positive')
            if not name.endswith('_m') and value > 1:
                raise ValueError(f'region_relations.{name} must be <= 1')
            setattr(self, name, value)
        if self.near_containment >= self.containment:
            raise ValueError('region_relations.near_containment must be < containment')
        if self.feature_different >= self.feature_same:
            raise ValueError('region_relations requires different thresholds < same thresholds')
        for name, default in dict(min_pixels=80, min_points=20, min_patch_support=4,
                                  point_stride=3).items():
            value = int(cfg.get(name, default))
            if value < 1:
                raise ValueError(f'region_relations.{name} has invalid value')
            setattr(self, name, value)
        fallback = cfg.get('containment_duplicate_fallback', {})
        self.containment_duplicate_fallback = bool(fallback.get('enabled', True))
        for name, default in (('min_iou', .85), ('min_similarity', .95)):
            value = float(fallback.get(name, default))
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'region_relations.containment_duplicate_fallback.{name} must be in (0, 1]')
            setattr(self, 'fallback_' + name, value)
        shrink_cfg = cfg.get('bbox_shrink', {})
        for name, default in dict(retain_percentile=95., min_removed_side_support=.6, min_extent_m=.01,
                                  edge_fraction=.15, max_view_alignment=.7,
                                  ambiguity_ratio=1.5).items():
            value = float(shrink_cfg.get(name, default))
            if (not np.isfinite(value) or value < 0
                    or (name == 'min_extent_m' and value <= 0)
                    or (name == 'retain_percentile' and not 50 < value <= 100)
                    or (name == 'min_removed_side_support' and not .5 < value <= 1)
                    or (name in ('edge_fraction', 'max_view_alignment') and not 0 < value < 1)
                    or (name == 'ambiguity_ratio' and value <= 1)):
                raise ValueError(f'region_relations.bbox_shrink.{name} is invalid')
            setattr(self, 'shrink_' + name, value)

    def points(self, mask, depth, K, frame_geometry=None):
        if frame_geometry is not None:
            return frame_geometry.sample(mask, self.point_stride, self.min_depth, self.max_depth)
        ys, xs = np.nonzero(mask[::self.point_stride, ::self.point_stride])
        ys, xs = ys * self.point_stride, xs * self.point_stride
        z = depth[ys, xs]
        valid = np.isfinite(z) & (z > 0) & (z >= self.min_depth) & (z <= self.max_depth)
        ys, xs, z = ys[valid], xs[valid], z[valid]
        return np.column_stack(((xs - K[0, 2]) * z / K[0, 0],
                                (ys - K[1, 2]) * z / K[1, 1], z)), ys, xs

    def appearance(self, a, b, pool, support):
        counts = [float(support(m)) if support else float(m.sum()) for m in (a, b)]
        result = {'patch_support': counts, 'vote': 'uncertain'}
        if min(int(a.sum()), int(b.sum())) < self.min_pixels or min(counts) < self.min_patch_support:
            result['reason'] = 'insufficient_region_support'
            return result
        vectors, valid = pool(np.stack((a, b)))
        if not np.asarray(valid).all() or not np.isfinite(vectors).all():
            result['reason'] = 'invalid_features'
            return result
        norms = np.linalg.norm(vectors, axis=1)
        if (norms <= 1e-8).any():
            result['reason'] = 'invalid_features'
            return result
        similarity = float(np.clip((vectors[0] @ vectors[1]) / np.prod(norms), -1, 1))
        result.update(cosine=similarity, vote=('same' if similarity >= self.feature_same else
                                             'different' if similarity <= self.feature_different else 'uncertain'))
        return result

    def fit_box(self, mask, original, depth, K, frame_geometry=None):
        """Legacy fitting utility for offline diagnostics; not used by reconcile."""
        points, _, _ = self.points(mask, depth, K, frame_geometry)
        if len(points) < self.min_points:
            return None
        axes = np.stack((original[1]-original[0], original[3]-original[0], original[4]-original[0]))
        lengths = np.linalg.norm(axes, axis=1)
        if np.isfinite(axes).all() and (lengths > 1e-5).all():
            axes = axes / lengths[:, None]
            if not np.allclose(axes @ axes.T, np.eye(3), atol=.05):
                axes = np.eye(3)
        else:
            axes = np.eye(3)
        local = points @ axes.T
        low, high = local.min(0), local.max(0)
        center = (low+high)*.5
        extent = np.maximum(high-low, .01)*.5
        signs = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                          [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
        return ((center + signs*extent) @ axes).astype(np.float32)

    def shrink_box(self, mask, removed_mask, original, depth, K, frame_geometry=None):
        """Move at most one OBB face; preserve unseen extent and ambiguous boxes.

        A majority of removed points must support an original edge direction.
        The residual percentile sets that face's boundary with no padding.
        Axes near the viewing ray are protected.
        None retains the existing no-depth/no-split behavior; otherwise mask
        splitting may proceed even when the original box must be preserved.
        """
        points, _, _ = self.points(mask, depth, K, frame_geometry)
        if len(points) < self.min_points:
            return None, dict(mode='preserved', reason='insufficient_residual_depth')
        original = np.asarray(original)
        result = original.copy()

        def preserve(reason):
            return result, dict(mode='preserved', reason=reason)

        if original.shape != (8, 3) or not np.isfinite(original).all():
            return preserve('invalid_original_box')
        edges = original[[1, 3, 4]] - original[0]
        lengths = np.linalg.norm(edges, axis=1)
        if (lengths <= 1e-5).any():
            return preserve('invalid_original_box')
        axes = edges / lengths[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=.05):
            return preserve('invalid_original_box')
        # Invert the original basis rather than refitting its orientation.
        inverse = np.linalg.inv(axes)
        local = (points - original[0]) @ inverse
        inside = ((local >= -1e-6) & (local <= lengths + 1e-6)).all(axis=1)
        local = local[inside]
        if len(local) < self.min_points:
            return preserve('insufficient_residual_points_inside_box')
        removed, _, _ = self.points(removed_mask, depth, K, frame_geometry)
        removed = (removed - original[0]) @ inverse
        removed = removed[((removed >= -1e-6) & (removed <= lengths + 1e-6)).all(axis=1)]
        if len(removed) < self.min_points:
            return preserve('insufficient_removed_points_inside_box')
        view = original.mean(axis=0)
        view_length = np.linalg.norm(view)
        if view_length <= 1e-5:
            return preserve('invalid_view_direction')
        alignment = np.abs(axes @ (view / view_length))
        removed_lower, removed_upper = removed.min(axis=0), removed.max(axis=0)
        candidates = []
        for axis in range(3):
            if alignment[axis] >= self.shrink_max_view_alignment:
                continue
            length = lengths[axis]
            if length <= self.shrink_min_extent_m:
                continue
            low, high = np.percentile(local[:, axis],
                                      [100 - self.shrink_retain_percentile, self.shrink_retain_percentile])
            low_support = float((removed[:, axis] < low).mean())
            high_support = float((removed[:, axis] > high).mean())
            for side, boundary, support, reaches_edge in (
                    ('low', max(0., min(low, length - self.shrink_min_extent_m)), low_support,
                     removed_lower[axis] <= self.shrink_edge_fraction * length),
                    ('high', min(length, max(high, self.shrink_min_extent_m)), high_support,
                     removed_upper[axis] >= (1 - self.shrink_edge_fraction) * length)):
                distance = boundary if side == 'low' else length - boundary
                if (support >= self.shrink_min_removed_side_support
                        and reaches_edge and distance > 1e-6):
                    candidates.append((distance / length * support, axis, side, distance, support))
        if not candidates:
            return preserve('no_supported_edge_direction')
        candidates.sort(reverse=True)
        if (len(candidates) > 1
                and candidates[0][0] < self.shrink_ambiguity_ratio * candidates[1][0]):
            return preserve('ambiguous_edge_direction')
        _, axis, side, distance, support = candidates[0]
        # Moving just four vertices keeps the opposite face exactly unchanged.
        high_vertices = ((1, 2, 5, 6), (2, 3, 6, 7), (4, 5, 6, 7))
        selected = np.zeros(8, dtype=bool)
        selected[list(high_vertices[axis])] = True
        if side == 'low':
            selected = ~selected
        result[selected] += (1 if side == 'low' else -1) * distance * axes[axis]
        return result, dict(mode='single_face', axis=int(axis), side=side,
                            distance_m=float(distance), retain_percentile=self.shrink_retain_percentile,
                            removed_side_support=support)

    def reconcile(self, masks, indices, mask_scores, box_scores, corners, depth, K,
                  *, pool, patch_support=None, image_boxes=None,
                  frame_geometry=None):
        started = time.perf_counter()
        indices = np.asarray(indices, np.int32)
        output, boxes = np.asarray(masks, bool).copy(), np.asarray(corners).copy()
        sources = {int(i): [int(i)] for i in indices}
        records, changed, removed = [], set(), set()
        changed_output = set()
        if not self.enabled or len(indices) < 2:
            return RegionRelationResult(indices.copy(), output, boxes, sources, records,
                                        (time.perf_counter()-started)*1000, 0, [])
        duplicate_edges = set()
        actions = []
        masks = np.asarray(masks, dtype=bool)
        candidates = []
        # Count once and intersect only overlapping rectangles, rather than
        # scanning every full-resolution mask once per pair.
        areas = {int(i): int(np.count_nonzero(masks[i])) for i in indices}
        bounds = {int(i): cv2.boundingRect(masks[i].view(np.uint8)) for i in indices}
        for pos, i in enumerate(indices):
            for j in indices[pos+1:]:
                aa, ba = areas[i], areas[j]
                if not aa or not ba:
                    continue
                ax, ay, aw, ah = bounds[i]
                bx, by, bw, bh = bounds[j]
                left, top, right, bottom = max(ax,bx), max(ay,by), min(ax+aw,bx+bw), min(ay+ah,by+bh)
                if left >= right or top >= bottom:
                    continue
                intersection = int(np.count_nonzero(masks[i,top:bottom,left:right] & masks[j,top:bottom,left:right]))
                overlap = intersection / (aa+ba-intersection)
                containment = intersection / min(aa,ba)
                is_containment = containment >= self.near_containment and min(aa,ba)/max(aa,ba) < self.duplicate_area_ratio
                if not is_containment and overlap < self.duplicate_iou and containment < self.containment:
                    continue
                priority = 1 if is_containment else 0 if overlap >= self.duplicate_iou else 1
                candidates.append((priority,-min(aa,ba),int(i),int(j),intersection))
        # Process duplicates first, then containment pairs by region size.
        for _, _, i, j, intersection in sorted(candidates):
            i, j = int(i), int(j)
            a, b = masks[i], masks[j]
            aa, ba = areas[i], areas[j]
            if not aa or not ba:
                continue
            overlap = intersection / (aa+ba-intersection)
            containment = intersection / min(aa, ba)
            if i in removed or j in removed:
                continue
            is_containment = containment >= self.near_containment and min(aa,ba)/max(aa,ba) < self.duplicate_area_ratio
            approximate = (self.near_containment <= containment < self.containment
                           and min(aa,ba)/max(aa,ba) < self.duplicate_area_ratio)
            if overlap >= self.duplicate_iou and not is_containment:
                kind = 'duplicate'
                ea, eb = a, b
            elif containment >= self.containment or approximate:
                kind = 'containment'
                large, small = (i, j) if aa >= ba else (j, i)
                ea, eb = masks[small] & masks[large], masks[large] & ~masks[small]
            else:
                continue
            record = dict(pair=[i,j], kind=kind, mask_iou=overlap,
                          containment_rates=[intersection/aa, intersection/ba], action='keep', reason='uncertain')
            if kind == 'containment':
                record['containment_mode'] = 'approximate' if approximate else 'strict'
            appearance = self.appearance(ea, eb, pool, patch_support)
            record['appearance'] = appearance
            vote = appearance['vote']
            # Only an unsupported residual may fall back to whole-mask identity.
            # Supported ambiguity/conflict and invalid features keep their path.
            if (kind == 'containment' and self.containment_duplicate_fallback
                    and appearance.get('reason') == 'insufficient_region_support'
                    and overlap >= max(self.duplicate_iou, self.fallback_min_iou)
                    and (int(eb.sum()) < self.min_pixels
                         or appearance['patch_support'][1] < self.min_patch_support)):
                full = self.appearance(a, b, pool, patch_support)
                threshold = max(self.feature_same, self.fallback_min_similarity)
                accepted = full['vote'] == 'same' and full.get('cosine', -1.) >= threshold
                record['duplicate_fallback'] = dict(
                    residual_pixels=int(eb.sum()), full_appearance=full,
                    min_iou=max(self.duplicate_iou, self.fallback_min_iou),
                    min_similarity=threshold, accepted=accepted)
                if accepted:
                    kind, vote = 'duplicate', 'same'
                    record.update(kind=kind, original_kind='containment')
            # Strong overlap establishes a duplicate unless RGB features
            # contradict identity. Containment requires a supported RGB vote.
            if kind == 'duplicate':
                vote = 'same' if vote != 'different' else 'uncertain'
            record['relation'] = vote
            if vote == 'different':
                record['reason'] = 'distinct_regions'
            if kind == 'duplicate' and vote == 'same':
                duplicate_edges.add(frozenset((i,j)))
                record.update(reason=('weak_residual_full_mask_duplicate'
                                      if record.get('original_kind') == 'containment'
                                      else 'duplicate_overlap_without_conflict'))
            elif kind == 'containment' and vote == 'same':
                actions.append(('part', large, small, None, record))
            elif kind == 'containment' and vote == 'different':
                shrunk, shrink_info = self.shrink_box(
                    eb, ea, boxes[large], depth, K, frame_geometry)
                if shrunk is not None:
                    actions.append(('split', large, small, (eb, shrunk, shrink_info), record))
                else:
                    record['reason'] = 'insufficient_depth_for_new_box'
                    record['bbox_shrink'] = shrink_info
            records.append(record)
        # Apply the most explicit relations first. One mutation per node keeps
        # original-mask evidence valid and avoids chained speculative splits.
        actions.sort(key=lambda a: ({'split':0,'part':1}[a[0]], a[1], a[2]))
        for action, target, other, payload, record in actions:
            if {target,other} & (changed | removed):
                record['reason'] = 'conflicting_action_deferred'
                continue
            if action == 'part':
                removed.add(other)
                sources[target] = sorted(set(sources[target]+sources[other]))
                record.update(action='remove_partial', reason='same_object_small_and_residual')
            else:
                residual, shrunk, shrink_info = payload
                output[target], boxes[target] = residual, shrunk
                record['bbox_shrink'] = shrink_info
                changed_output.add(target)
                sources[target] = sorted(set(sources[target]+sources[other]))
                record.update(action='split_residual', reason='different_appearance_small_and_residual')
            changed.update((target,other))
        # Complete-link grouping, never plain connected components of identity
        # edges. A-B and B-C do not imply A-C identity.
        groups = []
        for i in indices:
            i = int(i)
            if i in changed or i in removed:
                continue
            for group in groups:
                if all(frozenset((i,j)) in duplicate_edges for j in group):
                    group.append(i)
                    break
            else:
                groups.append([i])
        for group in groups:
            if len(group) < 2:
                continue
            def rank(index):
                confidence = [float(v) if np.isfinite(v) else -np.inf for v in (mask_scores[index],box_scores[index])]
                return (*confidence,-index)
            rep = max(group,key=rank)
            removed.update(set(group)-{rep})
            sources[rep] = sorted({s for i in group for s in sources[i]})
            for record in records:
                if record['kind'] == 'duplicate' and set(record['pair']).issubset(group):
                    record.update(action='select_representative', representative=rep)
        survivors = np.asarray([i for i in indices if int(i) not in removed], np.int32)
        return RegionRelationResult(survivors, output, boxes,
            {int(i):sources[int(i)] for i in survivors}, records,
            (time.perf_counter()-started)*1000, len(removed), sorted(changed_output-removed))
