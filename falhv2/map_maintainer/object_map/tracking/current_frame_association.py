"""Associate current masks and briefly retain identity without changing map geometry."""
from __future__ import annotations

from collections import deque
import cv2
import numpy as np


class CurrentFrameAssociation:
    DEFAULTS = dict(enabled=True, min_iou=.75, min_similarity=.70, min_sam_score=.5,
                    min_pixels=80, min_depth_points=20, hold_min_iou=.25,
                    history_similarity_floor=.60,
                    history_frames=3, history_sec=2.,
                    promotion_history_frames=8, promotion_history_sec=4.)

    def __init__(self, settings):
        if not isinstance(settings, dict):
            raise ValueError('instance_tracking.current_mask_match must be a mapping')
        self.cfg = dict(self.DEFAULTS, **settings)
        for name, default in self.DEFAULTS.items():
            value = self.cfg[name]
            if isinstance(default, bool):
                valid = isinstance(value, bool)
            elif isinstance(default, int):
                valid = not isinstance(value, bool) and isinstance(value, (int, np.integer)) and value > 0
            else:
                valid = (not isinstance(value, bool) and isinstance(value, (int, float, np.number))
                         and np.isfinite(value) and value > 0)
                if name.startswith('min_') or name in ('hold_min_iou', 'history_similarity_floor'):
                    valid = valid and value <= 1
            if not valid:
                raise ValueError(f'instance_tracking.current_mask_match.{name} has an invalid value')
        if self.cfg['hold_min_iou'] > self.cfg['min_iou']:
            raise ValueError('current_mask_match.hold_min_iou must be <= min_iou')
        if self.cfg['history_similarity_floor'] > self.cfg['min_similarity']:
            raise ValueError('current_mask_match.history_similarity_floor must be <= min_similarity')
        for suffix in ('frames', 'sec'):
            if self.cfg[f'promotion_history_{suffix}'] < self.cfg[f'history_{suffix}']:
                raise ValueError('current_mask_match promotion history must cover identity history')
        self.frame_key = None
        self.masks = {}
        self.history = {}
        self._observations = {}

    def clear_frame(self, frame):
        # Geometry-only projection callers need not provide stream identity.
        fid, timestamp = getattr(frame, 'frame_id', None), getattr(frame, 'timestamp_ns', None)
        self.frame_key = None if fid is None or timestamp is None else (int(fid), int(timestamp))
        self.masks = {}
        self._observations = {}

    @staticmethod
    def _mask_info(mask):
        x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
        box = (x, y, x+width, y+height) if width and height else None
        return dict(mask=mask, area=int(np.count_nonzero(mask)), box=box)

    def cache(self, frame, geometry, ids, masks, scores):
        self.clear_frame(frame)
        if not self.cfg['enabled']:
            return
        valid = geometry.valid_depth(minimum=.1, maximum=7.)
        for gid, mask, score in zip(ids, masks, scores):
            mask = np.asarray(mask, dtype=bool).copy()
            if mask.shape != valid.shape:
                raise ValueError('current global mask does not match frame geometry')
            item = self._mask_info(mask)
            item.update(sam_score=float(score), depth_points=int(np.count_nonzero(mask & valid)))
            self.masks[int(gid)] = item

    def _iou(self, observation, item):
        key = id(observation)
        if key not in self._observations:
            self._observations[key] = self._mask_info(observation.mask)
        current = self._observations[key]
        if current['box'] is None or item['box'] is None or current['mask'].shape != item['mask'].shape:
            return 0., current['area']
        a, b = current['box'], item['box']
        left, top = max(a[0], b[0]), max(a[1], b[1])
        right, bottom = min(a[2], b[2]), min(a[3], b[3])
        if left >= right or top >= bottom:
            return 0., current['area']
        intersection = int(np.count_nonzero(current['mask'][top:bottom,left:right]
                                           & item['mask'][top:bottom,left:right]))
        return intersection / (current['area']+item['area']-intersection), current['area']

    def relation(self, observation, instance, radius):
        """Geometry conflict evidence is independent of appearance eligibility."""
        if self.frame_key != (observation.frame_id, observation.timestamp_ns):
            return {}
        if np.linalg.norm(observation.bbox_world.center-instance.bbox.center) > radius:
            return {}
        item = self.masks.get(instance.global_id)
        if item is None:
            return {}
        iou, area = self._iou(observation, item)
        intersection = iou*(area+item['area'])/(1.+iou)
        cfg = self.cfg
        reliable = (observation.qualified and area >= cfg['min_pixels']
                    and item['area'] >= cfg['min_pixels']
                    and item['depth_points'] >= cfg['min_depth_points']
                    and len(observation.reference.points_world) >= cfg['min_depth_points']
                    and np.isfinite(item['sam_score']) and item['sam_score'] >= cfg['min_sam_score'])
        return dict(iou=iou, observation_coverage=intersection/max(area, 1),
                    global_coverage=intersection/max(item['area'], 1),
                    reliable=bool(reliable), conflict=bool(reliable and iou < cfg['hold_min_iou']),
                    global_pixels=item['area'], observation_pixels=area)

    def _eligible(self, observation, instance, similarity, check, evidence, step, allow_clearing=False):
        evidence['reason'] = 'disabled_or_stale'
        if (not self.cfg['enabled'] or self.frame_key != (observation.frame_id, observation.timestamp_ns)):
            return False
        evidence['reason'] = 'absence_evidence'
        if (not allow_clearing and
                (instance.position_state == 'absent' or (check is not None and check.decision == 'negative'))):
            return False
        evidence.update(reason='observation_quality', similarity=similarity)
        if not observation.qualified or len(observation.reference.points_world) < self.cfg['min_depth_points']:
            return False
        if similarity is None or similarity < self.cfg['min_similarity']:
            evidence['reason'] = 'appearance'
            # Near/far appearance may differ while adjacent confirmed views remain consistent.
            # Only strong mask confirmations seed this memory; holds never refresh it.
            history = self.history.get(instance.global_id)
            if similarity is None or similarity < self.cfg['history_similarity_floor'] or history is None:
                return False
            age_frames = step-history['step']
            age_sec = (observation.timestamp_ns-history['timestamp_ns'])/1e9
            feature = observation.reference.feature
            recent = float(feature @ history['feature']) if feature is not None else -1.
            evidence.update(recent_similarity=recent, identity_age_frames=age_frames, identity_age_sec=age_sec)
            if (not 0 <= age_frames <= self.cfg['history_frames']
                    or not 0 <= age_sec <= self.cfg['history_sec'] or recent < self.cfg['min_similarity']):
                return False
            evidence['appearance_from_recent_identity'] = True
        return True

    def score(self, observation, instance, similarity, check, radius, evidence, step=0, allow_clearing=False):
        evidence['relation'] = self.relation(observation, instance, radius)
        if not self._eligible(observation, instance, similarity, check, evidence, step, allow_clearing):
            return None
        distance = float(np.linalg.norm(observation.bbox_world.center-instance.bbox.center))
        evidence.update(reason='center_distance', distance_m=distance, radius_m=float(radius))
        if distance > radius:
            return None
        item = self.masks.get(instance.global_id)
        evidence['reason'] = 'no_current_mask'
        if item is None:
            return None
        evidence.update(reason='global_mask_quality', global_pixels=item['area'],
                        global_depth_points=item['depth_points'], global_sam_score=item['sam_score'])
        if (not np.isfinite(item['sam_score']) or item['sam_score'] < self.cfg['min_sam_score']
                or item['area'] < self.cfg['min_pixels'] or item['depth_points'] < self.cfg['min_depth_points']):
            return None
        iou, area = self._iou(observation, item)
        evidence.update(reason='mask_iou', iou=iou, observation_pixels=area)
        if area < self.cfg['min_pixels'] or iou < self.cfg['min_iou']:
            return None
        # This is a dedicated route. Assignment prioritizes these pairs within each row.
        score = .75+.25*iou
        evidence.update(reason='accepted', score=score)
        return score

    def confirm(self, observation, gid, step):
        old = self.history.get(gid)
        continuous = (old is not None and 0 < step-old['step'] <= self.cfg['history_frames']
                      and 0 <= (observation.timestamp_ns-old['timestamp_ns'])/1e9 <= self.cfg['history_sec'])
        geometry = old['geometry'] if continuous else deque(maxlen=self.cfg['promotion_history_frames'])
        geometry.append((observation.timestamp_ns, observation.bbox_world.center.copy(),
                         observation.bbox_world.extent.copy(), observation.qualified))
        self.history[gid] = dict(step=step, timestamp_ns=observation.timestamp_ns,
                                center=observation.bbox_world.center.copy(),
                                extent=observation.bbox_world.extent.copy(),
                                feature=observation.reference.feature.copy(), geometry=geometry)

    def expire(self, live_ids, step, timestamp_ns):
        self.history = {gid: h for gid,h in self.history.items()
                        if gid in live_ids and 0 <= step-h['step'] <= self.cfg['promotion_history_frames']
                        and 0 <= (timestamp_ns-h['timestamp_ns'])/1e9 <= self.cfg['promotion_history_sec']}

    def hold_score(self, observation, instance, similarity, check, radius, step, evidence, promotion=False):
        if not self._eligible(observation, instance, similarity, check, evidence, step):
            return None
        history = self.history.get(instance.global_id)
        evidence['reason'] = 'no_recent_identity'
        if history is None:
            return None
        prefix = 'promotion_history' if promotion else 'history'
        age_frames = step-history['step']
        age_sec = (observation.timestamp_ns-history['timestamp_ns'])/1e9
        evidence.update(reason='identity_expired', age_frames=age_frames, age_sec=age_sec)
        if not (0 < age_frames <= self.cfg[prefix+'_frames'] and 0 <= age_sec <= self.cfg[prefix+'_sec']):
            return None
        feature = observation.reference.feature
        recent_similarity = float(feature @ history['feature']) if feature is not None else -1.
        distance = float(np.linalg.norm(observation.bbox_world.center-history['center']))
        evidence.update(reason='identity_motion_or_appearance', recent_similarity=recent_similarity,
                        distance_m=distance, radius_m=float(radius))
        if distance > radius or recent_similarity < self.cfg['min_similarity']:
            return None
        item = self.masks.get(instance.global_id)
        if item is not None and item['area'] >= self.cfg['min_pixels'] and item['sam_score'] >= self.cfg['min_sam_score']:
            iou, area = self._iou(observation, item)
            # A tiny fragment from a stale 3D prompt is insufficient to contradict
            # a recent full-object identity. A comparable disjoint mask still is.
            comparable = min(item['area'], area) / max(item['area'], area, 1) >= self.cfg['hold_min_iou']
            evidence.update(reason='identity_mask_conflict', iou=iou, comparable_mask=comparable)
            if comparable and iou < self.cfg['hold_min_iou']:
                return None
        score = .6+.2*recent_similarity+.2*(1-distance/max(radius, 1e-8))
        evidence.update(reason='defer_identity', score=score)
        return score
