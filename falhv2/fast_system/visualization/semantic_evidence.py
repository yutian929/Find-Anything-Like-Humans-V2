"""Empirical, open-vocabulary evidence over cached region references.

The fixed generic text inventory is a competing explanation, not a whitelist.
Chinese query evidence remains half of the aligned vector. No image inference
runs here, and the inventory products are cached per changed reference/query.
The bundled operating point is development-calibrated; it is not a probability.
"""
from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .semantic_query import normalize_query

_COLOR = re.compile(r'(纯)?(红色|橙色|黄色|绿色|蓝色|紫色|粉色|棕色)(?:的)?')
# This is a conservative syntactic boundary, not an object vocabulary. A color
# on another entity, a part, or an embedded clause must not become an RGB
# requirement on the retrieved object. Unsupported composition stays intact.
_COLOR_COMPOSITION = re.compile(
    r'[的色不未无非没别除或和及与且但而又也带有含装盛上下左右前后内外里旁侧近远]'
    r'|位于|靠近|邻接|相间|相邻|之间|周围|包着|包裹'
    r'|标签|标志|标记|图案|图样|花纹|条纹|格纹|印花|印字|印着|logo'
    r'|[，,、;；:：/\\&|+()]', re.IGNORECASE)
_RANGES = {'红色': ((0, 12), (168, 180)), '橙色': ((12, 23),),
           '黄色': ((23, 38),), '绿色': ((38, 85),), '蓝色': ((85, 133),),
           '紫色': ((133, 160),), '粉色': ((160, 175),), '棕色': ((5, 25),)}
_NEUTRAL_COLORS = ('黑色', '白色', '灰色')


def category_query(text):
    """Separate only a simple leading hue directly modifying the target.

    This does not parse arbitrary language. Declining a split preserves the
    full description and avoids asserting an incorrectly bound RGB predicate.
    """
    text = normalize_query(text)
    match = _COLOR.match(text)
    if match is None:
        return text, None, False
    base = text[match.end():].strip()
    if not base or _COLOR_COMPOSITION.search(base):
        return text, None, False
    return base, match[2], bool(match[1])


def neutral_color_queries(text):
    """Same full description, changing only a supported direct leading hue."""
    text = normalize_query(text)
    _, color, pure = category_query(text)
    if color is None or pure:
        return ()
    return tuple(neutral + text[len(color):] for neutral in _NEUTRAL_COLORS)


def _color_evidence(rgb, min_visible_fraction=.06):
    """Hue and visible-achromatic support from one identical bounded sample."""
    if rgb is None:
        return None, None
    rgb = np.asarray(rgb)
    if (rgb.ndim != 2 or rgb.shape[1] != 3 or not len(rgb) or
            not np.issubdtype(rgb.dtype, np.number) or not np.isfinite(rgb).all() or
            (rgb < 0).any() or (rgb > 255).any()):
        return None, None
    rgb = rgb[np.linspace(0, len(rgb) - 1, min(len(rgb), 1024), dtype=int)]
    hsv = cv2.cvtColor(rgb.astype(np.uint8)[:, None, :], cv2.COLOR_RGB2HSV)[:, 0]
    h, s, v = hsv.T
    # With fewer observable pixels than the minimum color support, absence of a
    # hue is not evidence of a different color. Reuse the calibrated support
    # requirement; do not introduce a separately tuned low-light threshold.
    if float((v > 45).mean()) < min_visible_fraction:
        return None, None
    chromatic = (s > 80) & (v > 45)
    result = {}
    for color, ranges in _RANGES.items():
        mask = chromatic & np.logical_or.reduce([(h >= low) & (h < high) for low, high in ranges])
        if color == '棕色':
            mask &= v < 180
        result[color] = float(mask.mean())
    return result, float(((s <= 80) & (v > 45)).mean())


def color_fractions(rgb, min_visible_fraction=.06):
    """Bounded real-RGB summary; missing samples are unknown, not black."""
    return _color_evidence(rgb, min_visible_fraction)[0]


def _unit(vector):
    vector = np.asarray(vector, np.float32)
    norm = np.linalg.norm(vector)
    if (vector.ndim != 1 or not np.isfinite(vector).all() or
            not np.isfinite(norm) or norm < 1e-8):
        raise ValueError('Invalid semantic vector')
    return vector / norm


@lru_cache(maxsize=2)
def _assets(directory):
    directory = Path(directory)
    rule = json.loads((directory / 'calibration.json').read_text())
    path = directory / rule['bank']
    if hashlib.sha256(path.read_bytes()).hexdigest() != rule['bank_sha256']:
        raise ValueError('Semantic text inventory checksum mismatch')
    with np.load(path, allow_pickle=False) as data:
        bank, labels = data['vectors'].astype(np.float32), data['labels'].copy()
    center = bank.mean(0)
    bank -= center
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    return rule, bank, labels, center


class SemanticEvidence:
    """Return all accepted IDs, explicit uncertain candidates, and diagnostics."""
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else Path(__file__).resolve().parents[1] / 'assets/semantic_search'
        self.rule, self.bank, self.labels, self.center = _assets(str(self.directory))
        self._references = OrderedDict()
        self._queries = OrderedDict()

    def _query(self, vector):
        vector = _unit(vector)
        key = vector.tobytes()
        if key not in self._queries:
            centered = _unit(vector - self.center)
            similarities = self.bank @ centered
            index = int(similarities.argmax())
            weight = self.rule['alignment_weight']
            aligned = _unit((1 - weight) * centered + weight * self.bank[index])
            self._queries[key] = (aligned, index, float(similarities[index]))
            if len(self._queries) > 32:
                self._queries.popitem(last=False)
        self._queries.move_to_end(key)
        return self._queries[key]

    def _reference(self, feature, rgb):
        feature = _unit(feature)
        sample = None if rgb is None else np.asarray(rgb)
        rgb_key = None if sample is None else (sample.shape, sample.dtype.str,
            hashlib.blake2b(sample.tobytes(), digest_size=8).digest())
        key = (feature.tobytes(), rgb_key)
        if key not in self._references:
            similarities = self.bank @ feature
            index = int(similarities.argmax())
            colors, achromatic = _color_evidence(rgb, self.rule['color_min_fraction'])
            self._references[key] = (feature, index, float(similarities[index]),
                                     colors, achromatic)
            if len(self._references) > 512:
                self._references.popitem(last=False)
        self._references.move_to_end(key)
        return self._references[key]

    def evaluate(self, instances, vector, text, calibrated=True, original_vector=None,
                 neutral_vectors=None, neutral_error=None):
        vector = _unit(vector)
        original = vector if original_vector is None else _unit(original_vector)
        if vector.shape != self.center.shape or not calibrated:
            return dict(status='uncertain', accepted_ids=[], uncertain_ids=[i['id'] for i in instances],
                        rows=[], reason='当前编码器或模板未经过这套规则校准', query=text)
        aligned, concept, support = self._query(vector)
        base, color, pure = category_query(text)
        neutral_texts = neutral_color_queries(text) if self.rule.get('joint_color_acceptance', False) else ()
        requested_neutral = False
        rows = []
        for item in instances:
            evidence = []
            colors = item.get('feature_rgb', [])
            for index, feature in enumerate(item.get('features', [])):
                if feature is None:
                    continue
                try:
                    f, competitor, background, rgb, achromatic = self._reference(feature, colors[index] if index < len(colors) else None)
                    if f.shape != vector.shape:
                        continue
                except (ValueError, TypeError):
                    continue
                aligned_cosine = float(f @ aligned)
                score = aligned_cosine - self.rule['competition_weight'] * background
                evidence.append(dict(ref=index, score=score, raw_cosine=float(f @ original),
                                     aligned_cosine=aligned_cosine,
                                     category_cosine=float(f @ vector),
                                     competitor=str(self.labels[competitor]), competitor_cosine=background,
                                     color_fraction=None if rgb is None or color is None else rgb[color],
                                     achromatic_fraction=achromatic))
            if not evidence:
                rows.append(dict(id=item['id'], score=None, raw_cosine=None, ref=None, decision='uncertain', reason='无有效参考语义特征'))
                continue
            best = max(evidence, key=lambda row: row['score'])
            row = dict(id=item['id'], **best)
            # A weak partial view must not bypass stronger competing evidence
            # elsewhere on this same object. This is an acceptance constraint,
            # not proof of a different category: the inventory includes synonyms
            # and broader classes. Never use it to strengthen an absence claim.
            # Recompute over the current reference list, not historical caches.
            cross_query = max(evidence, key=lambda r: r['aligned_cosine'])
            cross_competitor = max(evidence, key=lambda r: r['competitor_cosine'])
            row.update(cross_reference_score=cross_query['aligned_cosine'] -
                       self.rule['competition_weight'] * cross_competitor['competitor_cosine'],
                       cross_query_ref=cross_query['ref'],
                       cross_competitor_ref=cross_competitor['ref'],
                       cross_competitor=cross_competitor['competitor'])
            fractions = [r['color_fraction'] for r in evidence if r['color_fraction'] is not None]
            color_unknown = color is not None and not fractions
            color_conflict = bool(fractions) and max(fractions) < (.5 if pure else self.rule['color_min_fraction'])
            if self.rule.get('observable_color_rejection', False) and color is not None:
                all_observable = (len(evidence) == len(item.get('features', [])) and
                                  len(fractions) == len(evidence))
                # Any sufficiently colored observation still supports presence.
                # Absence of that hue needs all current references to be usable;
                # a missing/dark view cannot silently support a universal claim.
                color_supported = bool(fractions) and not color_conflict
                color_unknown = not color_supported and not all_observable
                color_conflict = color_conflict and all_observable
                row['color_all_references_observable'] = all_observable
            row['color_fraction'] = max(fractions) if fractions else None
            row['category_score'] = row['score']
            if color_conflict:
                row['score'] = -1.
            if color_unknown:
                row.update(decision='uncertain', reason='颜色采样缺失')
            elif row['score'] >= self.rule['accept_cosine']:
                if (self.rule.get('cross_view_acceptance', False) and
                        row['cross_reference_score'] < self.rule['accept_cosine']):
                    row.update(decision='uncertain', cross_view_limited=True,
                               reason='多个参考的语义证据不一致，暂不能确认匹配')
                else:
                    row.update(decision='accepted', reason='语义证据达到校准接受点')
            elif row['score'] < self.rule['reject_cosine']:
                row.update(decision='rejected', reason='颜色不符' if color_conflict else '竞争语义证据不足')
            else:
                row.update(decision='uncertain', reason='语义证据位于校准灰区')
            if row['decision'] == 'accepted' and neutral_texts:
                # Require EVERY current reference, including those skipped by
                # ordinary semantic ranking. Missing data cannot satisfy all().
                complete_refs = len(evidence) == len(item.get('features', []))
                rgb_conflict = complete_refs and all(
                    r['color_fraction'] is not None and r['achromatic_fraction'] is not None and
                    r['achromatic_fraction'] > r['color_fraction'] for r in evidence)
                if rgb_conflict:
                    error = neutral_error
                    matrix = None
                    if not error and neutral_vectors is not None:
                        try:
                            matrix = np.stack([_unit(neutral_vectors[q]) for q in neutral_texts])
                            if matrix.shape != (3, len(vector)):
                                raise ValueError('neutral vector dimension mismatch')
                        except (KeyError, ValueError, TypeError) as exc:
                            error = f'{type(exc).__name__}: {exc}'
                    if error:
                        row.update(decision='uncertain', color_joint_error=str(error),
                                   reason='颜色核验未完成，暂不能确认匹配')
                    elif matrix is None:
                        requested_neutral = True
                        row.update(decision='uncertain', color_joint_pending=True,
                                   reason='正在核验颜色，暂不能确认匹配')
                    else:
                        checks = []
                        for r in evidence:
                            f = _unit(item['features'][r['ref']])
                            scores = matrix @ f
                            winner = int(scores.argmax())
                            original_cosine = float(f @ original)
                            checks.append(dict(ref=r['ref'], color_fraction=r['color_fraction'],
                                achromatic_fraction=r['achromatic_fraction'], query_cosine=original_cosine,
                                neutral_cosines=scores.tolist(), neutral_color=_NEUTRAL_COLORS[winner],
                                neutral_cosine=float(scores[winner]),
                                joint_conflict=float(scores[winner]) > original_cosine + 1e-6))
                        row['color_joint_references'] = checks
                        if checks and all(r['joint_conflict'] for r in checks):
                            row.update(decision='uncertain', color_joint_limited=True,
                                       reason='可见颜色与描述存在冲突，暂不能确认匹配')
            # Skipped views cannot complete a rejection of the reference gallery.
            # Valid positive evidence still follows the existing acceptance rules.
            if row['decision'] == 'rejected' and len(evidence) != len(item.get('features', [])):
                row.update(decision='uncertain', reason='部分参考语义特征未完成评估，不能可靠判无')
            rows.append(row)
        rows.sort(key=lambda r: (r['score'] is None, -(r['score'] if r['score'] is not None else 0), r['id']))
        accepted = [r['id'] for r in rows if r['decision'] == 'accepted']
        uncertain = [r['id'] for r in rows if r['decision'] == 'uncertain']
        supported = support + 1e-6 >= self.rule['query_support_min']
        status = 'accepted' if accepted else ('not_found' if rows and not uncertain and supported else 'uncertain')
        reason = '当前地图未检索到可信目标；不代表物理场景不存在' if status == 'not_found' else (
            '描述与通用语义参考对齐不足，不能可靠判无' if not supported and not accepted else '请核对候选或补充描述')
        return dict(status=status, accepted_ids=accepted, uncertain_ids=uncertain, rows=rows,
                    query=text, category_query=base, color=color, concept=str(self.labels[concept]),
                    concept_cosine=support, concept_supported=supported, reason=reason,
                    scope='registered_instances_only', calibration_version=self.rule['version'],
                    neutral_query_texts=list(neutral_texts) if requested_neutral else [],
                    pending_ids=[r['id'] for r in rows if r.get('color_joint_pending')],
                    complete=not requested_neutral)
