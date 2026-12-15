"""TextRegion retrieval over a saved instance map."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
from threading import Lock

import numpy as np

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
    return DUAL_MODEL_TOP_TWO if any(row.get("detail_score") is not None for row in rows) else primary_method


@dataclass(frozen=True)
class SearchIndex:
    instances: tuple
    features: dict
    geometry: dict
    feature_confidences: dict
    detail_features: dict = field(default_factory=dict)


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
    def __init__(self):
        self._encode_lock = Lock()
        self._text_cache = OrderedDict()
        self.text_method = CONFIDENCE_ADJUSTED_TOP_TWO
        self.index = SearchIndex((), {}, {}, {})

    def resolve_settings(self, settings):
        """Apply the defaults calibrated for this map's stored references."""
        sampled = self.text_method != RAW_COSINE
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
        key = (text, use_templates, detail)
        with self._encode_lock:
            if key not in self._text_cache:
                self._text_cache[key] = (self._encode_text(text, use_templates, detail=True) if detail
                                         else self._encode_text(text, use_templates))
                if len(self._text_cache) > 32:
                    self._text_cache.popitem(last=False)
            self._text_cache.move_to_end(key)
            return self._text_cache[key]

    def _rank(self, instances, index, query, include_unscored, *, detail_query=None):
        matches = []
        adjusted = self.text_method == CONFIDENCE_ADJUSTED_TOP_TWO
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
                value = np.partition(similarities, -best)[-best:].mean()
                if adjusted:
                    raw_score = float(np.clip(value, -1.0, 1.0))
                    confidences = index.feature_confidences.get(gid)
                    if confidences is not None and len(confidences) >= 8:
                        # Compare views of this instance only. The detector's
                        # category name does not affect the query score.
                        weak = confidences < np.median(confidences)
                        similarities[weak] -= 0.005
                        value = np.partition(similarities, -best)[-best:].mean()
                if detail_query is not None:
                    primary_score = float(np.clip(value, -1.0, 1.0))
                    detail = index.detail_features.get(gid)
                    if detail is not None:
                        if detail.shape[1] != detail_query.shape[1]:
                            raise ValueError("Saved detail embeddings differ in dimension from the detail query model")
                        similarities = np.einsum("vd,d->v", detail, detail_query[0])
                        detail_score = float(np.clip(np.partition(similarities, -2)[-2:].mean(), -1.0, 1.0))
                        value = (1 - DETAIL_WEIGHT) * primary_score + DETAIL_WEIGHT * detail_score
                        if raw_score is not None:
                            raw_score = (1 - DETAIL_WEIGHT) * raw_score + DETAIL_WEIGHT * detail_score
                score = float(np.clip(value, -1.0, 1.0))
            if score is not None or include_unscored:
                row = {key: instance[key] for key in _RESULT_FIELDS}
                if "articulation" in instance:
                    row["articulation"] = instance["articulation"]
                if adjusted:
                    row["raw_score"] = raw_score
                if detail_query is not None:
                    row.update(primary_score=primary_score, detail_score=detail_score)
                matches.append({**row, "score": score})
        matches.sort(key=lambda row: (row["score"] is None, -(row["score"] or 0.0), row["id"]))
        return matches

    def rank_text(self, text, *, include_absent=False, include_unscored=False, use_templates=None, index=None):
        """Use two-view support on sampled histories, best-view cosine on legacy snapshots."""
        validate_query_text(text)
        if use_templates is None:
            use_templates = self.text_method != RAW_COSINE
        index = self.index if index is None else index
        instances = self._eligible(index, include_absent)
        query = None
        if any(row["id"] in index.features for row in instances):
            query = self._text_vector(text, use_templates)
        detail_query = None
        if any(row["id"] in index.detail_features for row in instances):
            detail_query = self._text_vector(text, use_templates, detail=True)
        return self._rank(instances, index, query, include_unscored, detail_query=detail_query)


class SnapshotSearch(RankedSearch):
    """Search the normalized reference views in one saved map."""

    def __init__(self, map_dir, *, device="cuda", load_geometry=False):
        super().__init__()
        self.directory = Path(map_dir).expanduser().resolve()
        self.device = device
        self._encoder = None
        self._detail_encoder = None
        snapshot = json.loads((self.directory / "map.json").read_text(encoding="utf-8"))
        if snapshot["schema_version"] != 1:
            raise ValueError(f"Unsupported instance map version {snapshot['schema_version']}")
        sampled = snapshot.get("semantic_reference_sampling") == REFERENCE_SAMPLING

        instances = tuple(snapshot["instances"])
        features = {}
        geometry = {}
        feature_confidences = {}
        detail_features = {}
        with np.load(self.directory / snapshot["arrays"], allow_pickle=False) as arrays:
            for instance in instances:
                gid = instance["id"]
                if load_geometry:
                    geometry[gid] = (arrays[instance["xyz"]], arrays[instance["rgb"]])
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
        self.index = SearchIndex(instances, features, geometry, feature_confidences, detail_features)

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

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def _encode_prompts(self, texts):
        return self.encoder.encode_text(texts)

    def _encode_detail_prompts(self, texts):
        return self.encoder.encode_detail_text(texts)

    def publish(self, tracker, *, load_geometry=True):
        instances, features, geometry, feature_confidences = [], {}, {}, {}
        detail_features = {}
        tracks = sorted((track for track in tracker.tracks.values() if track.global_id is not None),
                        key=lambda track: track.global_id)
        for track in tracks:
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
            if load_geometry:
                xyz, colors = published_cloud(track)
                geometry[gid] = (xyz.copy(), colors.copy())
            if track.features:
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
        self.index = SearchIndex(tuple(instances), features, geometry, feature_confidences, detail_features)


def query_snapshot(map_dir, text, *, top=10, include_absent=False, device="cuda", use_templates=None):
    """Rank instances by their best supported text matches."""
    validate_query_text(text)
    if not isinstance(top, int) or top < 1:
        raise ValueError("top must be a positive integer")
    search = SnapshotSearch(map_dir, device=device)
    return search.rank_text(text, include_absent=include_absent, use_templates=use_templates)[:top]
