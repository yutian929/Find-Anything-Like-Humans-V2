"""TextRegion retrieval over a saved instance map."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import cached_property
import json
from pathlib import Path
import re
from threading import Lock
from weakref import ref

import numpy as np

from . import bilingual, consistency, evidence, general, predefined, verify
from ..config import SearchOptions
from ..storage.snapshot import REFERENCE_SAMPLING
from ..mapping.planar_motion import published_cloud

TEXT_THRESHOLD = 0.12
IMAGE_THRESHOLD = 0.70
TOP_TWO_COSINE = "top_two_view_cosine_mean"
CONFIDENCE_ADJUSTED_TOP_TWO = "confidence_adjusted_top_two_view_cosine_mean"
DUAL_MODEL_TOP_TWO = "dual_model_top_two_view_score"
DETAIL_WEIGHT = 0.125
RAW_COSINE = "raw_cosine"
_RESULT_FIELDS = ("key", "id", "state", "label", "box", "presence")
_ENGLISH_ARTICLE = re.compile(r"^(?:a|an|the)\s+(?=[^\W_])", re.IGNORECASE)


def _template_subject(text):
    """Use the same object description with or without a single leading determiner."""
    subject = text.strip()
    article = _ENGLISH_ARTICLE.match(subject)
    if article:
        return subject[article.end():]
    if len(subject) > 2 and subject[0] == "一" and subject[1] in "把个台张只件块架条辆本根盏":
        noun = subject[2:].lstrip()
        # Preserve reduplication and common words that resemble count phrases.
        if (noun and noun[0].isalnum() and noun[0] not in ("一", subject[1])
                and subject not in ("一把手", "一根筋", "一条龙", "一本正经", "一本万利")):
            return noun
    return text


def validate_query_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide a nonempty text query")


def validate_threshold(threshold):
    if type(threshold) not in (int, float) or not -1 <= threshold <= 1:
        raise ValueError("threshold must be a number between -1 and 1")
    return float(threshold)


def matched_ids(rows, threshold):
    return [row["id"] for row in rows if row["score"] is not None and row["score"] > threshold]


def text_result_method(primary_method, rows):
    if any("prior_score" in row for row in rows):
        return consistency.METHOD
    if any("supported_score" in row for row in rows):
        return general.METHOD
    if any("adjustments" in row for row in rows):
        return verify.METHOD
    return DUAL_MODEL_TOP_TWO if any(row.get("detail_score") is not None for row in rows) else primary_method


@dataclass(frozen=True)
class SearchIndex:
    instances: tuple
    features: dict
    geometry: dict
    feature_confidences: dict
    detail_features: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)

    @cached_property
    def weak_views(self):
        """Compute on the query thread once per index. Each reservoir has at most 64 views."""
        result = {}
        for gid, conf in self.feature_confidences.items():
            if len(conf) >= 8:
                ordered = np.sort(conf)
                mid = len(conf) // 2
                median = (ordered[mid] + ordered[(len(conf)-1)//2]) * np.float32(.5)
                result[gid] = conf < median
        return result


def _view_score(values, best, *, robust=False):
    """Discount a pair of isolated peaks only in well-sampled histories."""
    if best == 1:
        value = float(values.max())
    elif robust and len(values) >= 8:
        top = np.partition(values, -4)[-4:]
        top.sort()
        value = float(top.mean()) if top[-2] - top[-3] > .020 else float(top[-1] + top[-2]) * .5
    else:
        top = values if len(values) == 2 else np.partition(values, -2)
        value = float(top[-1] + top[-2]) * .5
    return min(1., max(-1., value))


def _normalized_views(features, key, confidences=None):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"Expected embeddings with shape [views, dimension] at {key}")
    norm = np.linalg.norm(features, axis=1)
    valid = np.isfinite(norm) & (norm > 1e-6)
    if not valid.any():
        return None, None
    aligned = None
    if confidences is not None:
        values = np.asarray(confidences, dtype=np.float32)
        if values.shape == norm.shape:
            values = values[valid]
            if np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
                aligned = values
    return features[valid] / norm[valid, None], aligned


def _detail_views(features, key):
    if len(features) < 2:
        return None
    views, _ = _normalized_views(features, key)
    return views if views is not None and len(views) >= 2 else None


class RankedSearch:
    def __init__(self, *, use_label_vectors=True):
        if type(use_label_vectors) is not bool:
            raise ValueError("use_label_vectors must be boolean")
        self.use_label_vectors = use_label_vectors
        self._encode_lock = Lock()
        self._text_cache = OrderedDict()
        self.verification = False
        self.text_method = CONFIDENCE_ADJUSTED_TOP_TWO
        self.index = SearchIndex((), {}, {}, {})
        self.crop_check = None
        self.reference_options = None

    def resolve_settings(self, settings):
        """Apply the defaults calibrated for this map's stored references."""
        sampled = self.text_method != RAW_COSINE
        if self.verification and (settings.general_search or settings.complete_search) and settings.verify_matches:
            sampled = False
        threshold = TEXT_THRESHOLD if sampled else 0.10
        return replace(settings,
                       text_threshold=threshold if settings.text_threshold is None else settings.text_threshold,
                       use_templates=sampled if settings.use_templates is None else settings.use_templates)

    def _encode_text(self, text, use_templates, *, detail=False):
        encode = self._encode_detail_prompts if detail else self._encode_prompts
        if use_templates:
            if self.text_method == CONFIDENCE_ADJUSTED_TOP_TWO:
                text = _template_subject(text)
            if any("\u3400" <= char <= "\u9fff" for char in text):
                prompts = [text, f"一张{text}的照片。", f"这是{text}。"]
            else:
                prompts = [text, f"a photo of a {text}.", f"This is a {text}."]
            vector = encode(prompts).mean(axis=0)
        else:
            vector = encode(text)[0]
        norm = np.linalg.norm(vector)
        if vector.ndim != 1 or not np.isfinite(norm) or norm <= 1e-6:
            raise ValueError("Text encoder returned an invalid vector")
        return (vector / norm)[None, :]

    @staticmethod
    def _eligible(index, include_absent):
        return [row for row in index.instances if include_absent or row["state"] != "absent"]

    def _text_vector(self, text, use_templates, *, detail=False):
        subject = _template_subject(text) if use_templates and self.text_method == CONFIDENCE_ADJUSTED_TOP_TWO else text
        key = (subject, use_templates, detail)
        with self._encode_lock:
            if key not in self._text_cache:
                self._text_cache[key] = (self._encode_text(text, use_templates, detail=True) if detail
                                         else self._encode_text(text, use_templates))
                if len(self._text_cache) > 32:
                    self._text_cache.popitem(last=False)
            self._text_cache.move_to_end(key)
            return self._text_cache[key]

    def rank_reference(self, ref, *, include_absent=False):
        # Pin one published index throughout a query, even if mapping advances.
        index = self.index
        instances = self._eligible(index, include_absent)
        rows = []
        for instance in instances:
            views = index.features.get(instance["id"])
            if views is None or not len(views):
                continue
            if views.shape[1] != ref.features.shape[1]:
                raise ValueError("Visual reference dimension differs from the map")
            best = (views @ ref.features.T).max(axis=1)
            score = _view_score(best, min(2, len(best)))
            row = {key: instance[key] for key in _RESULT_FIELDS}
            if "articulation" in instance:
                row["articulation"] = instance["articulation"]
            row["score"] = score
            if ref.negatives is not None:
                # Apply the same support rule to both banks. One accidental peak
                # should not decide a close match against a known distractor.
                other = (views @ ref.negatives.T).max(axis=1)
                negative = _view_score(other, min(2, len(other)))
                row["negative_score"] = negative
                row["reference_margin"] = .5 * ((score - negative) + float(best.mean() - other.mean()))
            rows.append(row)
        rows.sort(key=lambda row: (-row["score"], row["id"]))
        return rows, len(instances)

    @staticmethod
    def reference_matches(rows, cutoff):
        return [row for row in rows if row["score"] > cutoff
                and ("reference_margin" not in row or row["reference_margin"] > 0)]

    def _rank(self, instances, index, query, include_unscored, *, detail_query=None, collect_mean=False):
        matches = []
        adjusted = self.text_method == CONFIDENCE_ADJUSTED_TOP_TWO
        weak_views = index.weak_views if adjusted and query is not None else {}
        for instance in instances:
            gid = instance["id"]
            views = index.features.get(gid)
            score = raw_score = None
            primary_score = detail_score = None
            if views is not None and query is not None:
                if views.shape[1] != query.shape[1]:
                    raise ValueError("Saved map embedding dimension differs from the query model")
                similarities = np.einsum("vd,d->v", views, query[0])
                # A second supporting view reduces single-mask outliers.
                # One-view instances can still participate immediately.
                best = 1 if self.text_method == RAW_COSINE else min(2, len(similarities))
                value = _view_score(similarities, best, robust=collect_mean)
                if collect_mean:
                    view_mean = float(similarities.sum()) / len(similarities)
                if adjusted:
                    raw_score = value
                    weak = weak_views.get(gid)
                    if weak is not None:
                        similarities[weak] -= 0.005
                        value = _view_score(similarities, best, robust=collect_mean)
                if detail_query is not None:
                    primary_score = value
                    detail = index.detail_features.get(gid)
                    if detail is not None:
                        if detail.shape[1] != detail_query.shape[1]:
                            raise ValueError("Saved detail embeddings differ in dimension from the detail query model")
                        similarities = np.einsum("vd,d->v", detail, detail_query[0])
                        detail_score = _view_score(similarities, 2)
                        value = (1 - DETAIL_WEIGHT) * primary_score + DETAIL_WEIGHT * detail_score
                        if raw_score is not None:
                            raw_score = (1 - DETAIL_WEIGHT) * raw_score + DETAIL_WEIGHT * detail_score
                score = value
            if score is not None or include_unscored:
                row = {key: instance[key] for key in _RESULT_FIELDS}
                if "articulation" in instance:
                    row["articulation"] = instance["articulation"]
                if collect_mean and score is not None:
                    row["view_mean"] = view_mean
                if adjusted:
                    row["raw_score"] = raw_score
                if detail_query is not None:
                    row.update(primary_score=primary_score, detail_score=detail_score)
                matches.append({**row, "score": score})
        matches.sort(key=lambda row: (row["score"] is None, -(row["score"] or 0.0), row["id"]))
        return matches

    def rank_text(self, text, *, include_absent=False, include_unscored=False, use_templates=None,
                  index=None, verify_matches=True, use_label_vectors=True, general_search=False,
                  complete_search=False, evidence_check=False, bilingual_check=False):
        """Use two-view support on sampled histories, best-view cosine on legacy snapshots."""
        validate_query_text(text)
        if type(use_label_vectors) is not bool:
            raise ValueError("use_label_vectors must be boolean")
        if type(general_search) is not bool:
            raise ValueError("general_search must be boolean")
        if type(complete_search) is not bool:
            raise ValueError("complete_search must be boolean")
        if type(bilingual_check) is not bool:
            raise ValueError("bilingual_check must be boolean")
        if type(evidence_check) is not bool:
            raise ValueError("evidence_check must be boolean")
        index = self.index if index is None else index
        instances = self._eligible(index, include_absent)
        query = None
        enabled = self.verification and verify_matches and not index.detail_features
        generic = enabled and (general_search or complete_search)
        if use_templates is None:
            use_templates = not generic and self.text_method != RAW_COSINE
        intent = verify.parse(text) if enabled and not generic else None
        if any(row["id"] in index.features for row in instances):
            query = self._text_vector(intent.subject if intent else text, use_templates)
        detail_query = None
        if any(row["id"] in index.detail_features for row in instances):
            detail_query = self._text_vector(text, use_templates, detail=True)
        keep_context = intent is not None and intent.on_table
        generic = generic and query is not None and query.shape[1] == 768
        if generic:
            labels = self.use_label_vectors and use_label_vectors
            use_evidence = complete_search and (evidence_check or bilingual_check) and labels and not use_templates

            def score_form(form):
                vector = query if form == text else self._text_vector(form, False)
                ranked = self._rank(instances, index, vector, include_unscored, collect_mean=True)
                ranked = general.rerank(ranked, vector[0], index.features, labels=labels)
                if complete_search:
                    ranked = consistency.check(ranked, index, labels=labels)
                if use_evidence:
                    ranked = evidence.adjust(ranked, index)
                    if bilingual_check:
                        ranked = bilingual.adjust(ranked, index, form, vector[0])
                return ranked

            rows = score_form(text)
            if use_evidence and bilingual_check and self.crop_check is not None and not include_absent:
                return self.crop_check.rerank(rows, text, query[0], index, score_form)
            return rows
        rows = self._rank(instances, index, query, include_unscored or keep_context, detail_query=detail_query)
        if intent is not None and query is not None and query.shape[1] == 768:
            verify.rerank(rows, query[0], index.samples, intent, views=index.features,
                          labels=self.use_label_vectors and use_label_vectors)
        if keep_context and not include_unscored:
            return [row for row in rows if row["score"] is not None]
        return rows


class SnapshotSearch(RankedSearch):
    """Search the normalized reference views in one saved map."""

    def __init__(self, map_dir, *, device="cuda", load_geometry=False, verify_matches=True, use_label_vectors=True):
        super().__init__(use_label_vectors=use_label_vectors)
        self.directory = Path(map_dir).expanduser().resolve()
        self.device = device
        self._encoder = None
        self._detail_encoder = None
        snapshot = json.loads((self.directory / "map.json").read_text(encoding="utf-8"))
        if snapshot["schema_version"] != 1:
            raise ValueError(f"Unsupported instance map version {snapshot['schema_version']}")
        sampled = snapshot.get("semantic_reference_sampling") == REFERENCE_SAMPLING

        summary = self.directory / "summary.json"
        if summary.is_file():
            setup = json.loads(summary.read_text(encoding="utf-8"))
            primary = setup.get("textregion") or {}
            detail = setup.get("textregion_detail") or {}
            dual = detail.get("enabled", bool(detail.get("model"))) or primary.get("detail_model")
            self.reference_options = primary
            self.verification = (verify_matches and sampled and not dual
                                 and Path(primary.get("model") or "").name == verify.MODEL)
        samples = {}
        instances = tuple(snapshot["instances"])
        features = {}
        geometry = {}
        feature_confidences = {}
        detail_features = {}
        with np.load(self.directory / snapshot["arrays"], allow_pickle=False) as arrays:
            for instance in instances:
                gid = instance["id"]
                if load_geometry or (self.verification and instance.get("rgb") and instance.get("xyz")):
                    xyz, rgb = arrays[instance["xyz"]], arrays[instance["rgb"]]
                    if load_geometry:
                        geometry[gid] = (xyz, rgb)
                    if self.verification:
                        samples[gid] = verify.sample(xyz, rgb)
                feature_key = instance.get("features")
                if feature_key:
                    confidence_key = instance.get("feature_confidences")
                    confidence = arrays[confidence_key] if confidence_key in arrays.files else None
                    views, confidence = _normalized_views(arrays[feature_key], feature_key, confidence)
                    if views is not None:
                        features[gid] = views
                        detail_key = instance.get("detail_features")
                        if detail_key in arrays.files:
                            detail = _detail_views(arrays[detail_key], detail_key)
                            if detail is not None:
                                detail_features[gid] = detail
                        if confidence is not None:
                            feature_confidences[gid] = confidence
        self.text_method = CONFIDENCE_ADJUSTED_TOP_TWO if feature_confidences else TOP_TWO_COSINE
        if not sampled:
            self.text_method = RAW_COSINE
        self.index = SearchIndex(instances, features, geometry, feature_confidences, detail_features, samples)

    def prepare_text(self):
        """Load the snapshot encoder and tokenizer before accepting time-limited API requests."""
        if self.verification and self.index.features:
            with self._encode_lock:
                if self._encoder is None:
                    self._encoder = self._load_text_encoder("textregion")
                self._encoder.prepare_tokenizer()

    def _load_text_encoder(self, section):
        from .encoder import SemanticEncoder

        report = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        config = report.get(section) or {}
        if section == "textregion_detail" and section not in report:
            primary = report.get("textregion") or {}
            config = {"model": primary.get("detail_model"), "dtype": primary.get("dtype", "bf16")}
        if not config.get("model"):
            raise ValueError(f"summary.json lacks {section}.model used to build these embeddings")
        model_path = self.directory / Path(config["model"]).expanduser()
        return SemanticEncoder(model_path, device=self.device, dtype=config.get("dtype", "bf16"), text_only=True)

    def _encode_prompts(self, texts):
        if self._encoder is None:
            self._encoder = self._load_text_encoder("textregion")
        return self._encoder.encode_text(texts)

    def _encode_detail_prompts(self, texts):
        if self._detail_encoder is None:
            self._detail_encoder = self._load_text_encoder("textregion_detail")
        return self._detail_encoder.encode_text(texts)


class LiveSearch(RankedSearch):
    """Publish owned copies so the browser and HTTP threads never access the tracker."""

    def __init__(self, encoder, *, verify_matches=True, use_label_vectors=True):
        super().__init__(use_label_vectors=use_label_vectors)
        self.encoder = encoder
        self.reference_options = getattr(encoder, "options", None)
        self._published_directions = {}
        model = getattr(getattr(encoder, "options", None), "model", None)
        detail = getattr(encoder, "detail_options", None)
        self.verification = (verify_matches and not getattr(detail, "enabled", False)
                             and isinstance(model, (Path, str)) and Path(model).name == verify.MODEL)

    def _encode_prompts(self, texts):
        return self.encoder.encode_text(texts)

    def _encode_detail_prompts(self, texts):
        return self.encoder.encode_detail_text(texts)

    def publish(self, tracker, *, load_geometry=True):
        instances, features, geometry, feature_confidences = [], {}, {}, {}
        detail_features = {}
        samples = {}
        directions = {}
        previous = self.index
        tracks = sorted((track for track in tracker.tracks.values() if track.global_id is not None),
                        key=lambda track: track.global_id)
        for track in tracks:
            if getattr(track, "box_review_reason", None) and tracker.config.review_large_boxes:
                continue
            gid = track.global_id
            box = track.box
            record = {
                "key": track.key, "id": gid, "state": track.state, "label": track.label,
                "box": {"center": box.center.tolist(), "size": box.size.tolist(),
                        "yaw": float(box.yaw), "partial": bool(box.partial)},
                "presence": track.presence.copy(),
            }
            if getattr(track, "articulation", None) is not None and track.articulation.verified:
                record["articulation"] = track.articulation.as_dict()
            instances.append(record)
            if load_geometry or self.verification:
                xyz, colors = published_cloud(track)
                if load_geometry:
                    geometry[gid] = (xyz.copy(), colors.copy())
                if self.verification:
                    samples[gid] = verify.sample(xyz, colors)
            if track.features:
                # R2 replaces the aggregate direction whenever it updates or merges
                # its reservoir. Reuse only owned arrays, never live track buffers.
                direction = getattr(track, "semantic_feature", None)
                if isinstance(direction, np.ndarray) and self.verification:
                    directions[gid] = ref(direction)
                    old = self._published_directions.get(gid)
                    if old is not None and old() is direction and gid in previous.features:
                        features[gid] = previous.features[gid]
                        if gid in previous.feature_confidences:
                            feature_confidences[gid] = previous.feature_confidences[gid]
                        if gid in previous.detail_features:
                            detail_features[gid] = previous.detail_features[gid]
                        continue
                views, confidence = _normalized_views(track.features, track.key, getattr(track, "feature_confidences", None))
                if views is not None:
                    features[gid] = views
                    if confidence is not None:
                        feature_confidences[gid] = confidence
                    details = getattr(track, "detail_features", {})
                    if details:
                        detail = _detail_views([details[i] for i in sorted(details)], track.key)
                        if detail is not None:
                            detail_features[gid] = detail
        self._published_directions = directions
        self.index = SearchIndex(tuple(instances), features, geometry, feature_confidences, detail_features, samples)


def query_snapshot(map_dir, text, *, top=None, include_absent=False, device="cuda", use_templates=None,
                   verify_matches=True, use_label_vectors=True, general_search=False,
                   complete_search=False, evidence_check=False, bilingual_check=False, threshold=None,
                   predefined_threshold=SearchOptions.predefined_threshold, text_threshold=None):
    """Rank instances by their best supported text matches."""
    validate_query_text(text)
    if top is None and not complete_search:
        top = 10
    if top is not None and (type(top) is not int or top < 1):
        raise ValueError("top must be a positive integer")
    search = SnapshotSearch(map_dir, device=device, verify_matches=verify_matches, use_label_vectors=use_label_vectors)
    ref = predefined.lookup(text, search.reference_options)
    if ref is not None:
        cutoff, _ = ref.cutoff(predefined_threshold, threshold)
        rows, _ = search.rank_reference(ref, include_absent=include_absent)
        return search.reference_matches(rows, cutoff)[:top]
    rows = search.rank_text(text, include_absent=include_absent, use_templates=use_templates,
                            general_search=general_search, complete_search=complete_search,
                            evidence_check=evidence_check, bilingual_check=bilingual_check)
    if complete_search or threshold is not None:
        if threshold is None:
            threshold = text_threshold
        cutoff = validate_threshold(.10 if threshold is None else threshold)
        rows = [r for r in rows if r["score"] is not None and r["score"] > cutoff]
    return rows[:top]
