"""Opt-in verification for one explicit spatial relation on a published map."""
from dataclasses import dataclass
import math
import re

import numpy as np

from . import verify
from .search import validate_query_text


METHOD = "spatial_verified_top_two"


@dataclass(frozen=True)
class Relation:
    kind: str
    subject: str
    anchor: str


_CN = (
    ("nearest", re.compile(r"^离(.+?)最近的(.+)$")),
    ("near", re.compile(r"^(.+?)(?:旁边|边上|附近|旁)的(.+)$")),
    ("on", re.compile(r"^(?:(?:平放|放|摆|摆放)?在)?(.+?)(?:上面|上)(?:的|放着的|摆着的|带有|(?=带))(.+)$")),
)
_EN = (
    ("nearest", re.compile(r"^(.+?) (?:closest|nearest) to (.+)$", re.I)),
    ("near", re.compile(r"^(.+?) (?:beside|next to|near|by) (.+)$", re.I)),
    ("on", re.compile(r"^(.+?) (?:on top of|on) (.+)$", re.I)),
)
_AMBIGUOUS = re.compile(
    r"不要|不是|除了|以外|或|上[面的]|旁边|附近|最近的|之间|，|。|"
    r"\b(not|or|beside|near|next to|on|between|in front of)\b", re.I)
_SKIP = re.compile(
    r"^(?:墙|地|墙面|地面|天花板|天花|桌面|桌子|桌|(?:the |a )?(?:floor|wall|ground|ceiling))$", re.I)


def split(text):
    text = text.strip()
    for patterns in (_CN, _EN):
        for kind, rx in patterns:
            hit = rx.fullmatch(text)
            if not hit:
                continue
            a, b = (part.strip() for part in hit.groups())
            anchor, subject = (a, b) if patterns is _CN else (b, a)
            if (_AMBIGUOUS.search(anchor) or _AMBIGUOUS.search(subject) or _SKIP.fullmatch(anchor)
                    or not anchor or not subject or anchor == subject):
                return None
            return Relation(kind, subject, anchor)
    return None


def _vectors(engine, text, parts):
    """One model call. The three-vector key is distinct from all single-vector keys."""
    prompts = (verify.parse(text).subject, parts.subject, parts.anchor)
    key = ("spatial", prompts)
    with engine._encode_lock:
        cache = engine._text_cache
        if key not in cache:
            batch = engine._encode_prompts(list(prompts))
            if batch.shape != (3, 768):
                raise ValueError("Unexpected spatial embedding shape")
            norm = np.linalg.norm(batch, axis=1, keepdims=True)
            if not np.all(np.isfinite(norm) & (norm > 1e-6)):
                raise ValueError("Invalid spatial text embeddings")
            cache[key] = batch / norm
            if len(cache) > 32:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]


def _relative_box(obj, ref):
    """Horizontal distance outside an oriented footprint, vertical gap and center delta."""
    x, y, z = obj["center"]
    a, b, c = ref["center"]
    rot = ref.get("yaw", 0.)
    co, si = math.cos(rot), math.sin(rot)
    dx = abs((x-a)*co + (y-b)*si)
    dy = abs((y-b)*co - (x-a)*si)
    w, d, h = ref["size"]
    outside = math.hypot(max(0., dx-w/2), max(0., dy-d/2))
    return outside, z-c-h/2-obj["size"][2]/2, z-c


def _on_surface(obj, ref):
    outside, gap, rel = _relative_box(obj, ref)
    if outside > .09:
        return False
    # "On a door" can also denote attachment to a vertical face.
    w, d, h = ref["size"]
    if h > max(w, d) and abs(rel) <= h/2 + .08:
        return True
    return rel > 0 and abs(gap) <= .16


def _references(rows, phrase):
    anchors = []
    table = bool(re.search(r"桌|茶几|\b(table|desk)\b", phrase, re.I))
    circular = table and bool(re.search(r"圆|\bround\b", phrase, re.I))
    for row in rows:
        if row["score"] is None or "size" not in row["box"]:
            continue
        if table and row["label"].casefold() not in verify._TABLES:
            continue
        changes = row.get("adjustments", {})
        if any(changes.get(k, 0) < 0 for k in ("color", "shape", "brightness")):
            continue
        # An appliance or cabinet may be mislabeled. Keep a plausible visual match.
        confidence = max(row.get("visual_score", row["score"]), row["score"])
        if circular:
            w, d, _ = row["box"]["size"]
            if max(w, d) > 1.30 * min(w, d):
                continue
            confidence += .02
        if confidence >= .095:
            anchors.append((confidence, row))
    anchors.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [row for value, row in anchors[:5] if value >= anchors[0][0] - .030]


def _distance(row, anchors, kind):
    others = [a for a in anchors if row["id"] != a["id"]]
    if not others:
        return math.inf
    box = row["box"]
    if kind == "nearest":
        return min(math.dist(box["center"], a["box"]["center"]) for a in others)
    radius = min(box["size"][:2]) / 2
    return max(0., min(_relative_box(box, a["box"])[0] for a in others) - radius)


def _combine(targets, sentence, anchors, kind):
    ids = {r["id"] for r in anchors}
    context = {r["id"]: r["score"] for r in sentence}
    candidates = [r for r in targets if r["score"] is not None and r["score"] >= .065 and "size" in r["box"]]
    if kind != "on":
        distances = {r["id"]: _distance(r, anchors, kind) for r in candidates}
        closest = min((distances[r["id"]] for r in candidates if r["score"] >= .095), default=math.inf)
    for row in candidates:
        gid, old = row["id"], row["score"]
        if kind == "on":
            match = gid not in ids and any(_on_surface(row["box"], a["box"]) for a in anchors)
        else:
            dist = distances[gid]
            match = math.isfinite(dist) and dist <= closest + (.08 if kind == "nearest" else .45)
            if kind == "near" and dist > 1.:
                match = False
        # Limit the full description's influence, since it also names another object.
        blend = .75 * old + .25 * min(context[gid], old + .05)
        value = min(1., blend + .014) if match else .45 * blend
        row.setdefault("adjustments", {})["relation"] = value - old
        row.update(score=value, relation=kind, anchor_ids=sorted(ids))
    return sorted(targets, key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))


def _rank_three(engine, eligible, index, queries):
    """Compute three two-view scores per instance without copying its feature bank."""
    from .search import CONFIDENCE_ADJUSTED_TOP_TWO, _RESULT_FIELDS

    adjusted = engine.text_method == CONFIDENCE_ADJUSTED_TOP_TWO
    weak = index.weak_views if adjusted else {}
    width = max((len(v) for v in index.features.values()), default=0)
    if width > 64:
        return [engine._rank(eligible, index, q[None], True) for q in queries]
    # Keep temporary storage proportional to the number of similarity values,
    # never to the number of float32 elements in all 768-dimensional embeddings.
    sims = np.full((len(eligible), 3, max(2, width)), -np.inf, dtype=np.float32)
    present = []
    for i, row in enumerate(eligible):
        views = index.features.get(row["id"])
        if views is None:
            continue
        if views.shape[1] != queries.shape[1]:
            raise ValueError("Saved map embedding dimension differs from the query model")
        present.append(i)
        sims[i, :, :len(views)] = np.einsum("vd,qd->qv", views, queries)
        if len(views) == 1:
            sims[i, :, 1] = sims[i, :, 0]

    def best_two():
        best = np.partition(sims, -2, axis=-1)
        return np.clip((best[:, :, -2] + best[:, :, -1]) * .5, -1., 1.).tolist()

    raw = best_two()
    if weak:
        for i in present:
            mask = weak.get(eligible[i]["id"])
            if mask is not None:
                sims[i, :, :len(mask)] -= mask[None, :] * np.float32(.005)
        scores = best_two()
    else:
        scores = raw
    out = [[], [], []]
    for i, obj in enumerate(eligible):
        record = {key: obj[key] for key in _RESULT_FIELDS}
        if "articulation" in obj:
            record["articulation"] = obj["articulation"]
        available = obj["id"] in index.features
        for j, rows in enumerate(out):
            item = record.copy()
            item["score"] = scores[i][j] if available else None
            if adjusted:
                item["raw_score"] = raw[i][j] if available else None
            rows.append(item)
    for rows in out:
        rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))
    return out


def rank_spatial(engine, text, *, use_label_vectors=True):
    """Rank raw text for present objects, holding one immutable index across all three queries."""
    validate_query_text(text)
    index = engine.index
    parts = split(text)
    if not parts or not engine.verification or index.detail_features or not index.features:
        return engine.rank_text(text, index=index, use_templates=False, include_unscored=True,
                                use_label_vectors=use_label_vectors)
    queries = _vectors(engine, text, parts)
    eligible = engine._eligible(index, False)

    batch = _rank_three(engine, eligible, index, queries)

    def rank(phrase, position):
        rows, vector = batch[position], queries[position]
        return verify.rerank(rows, vector, index.samples, verify.parse(phrase), views=index.features,
                             labels=engine.use_label_vectors and use_label_vectors)

    anchors = _references(rank(parts.anchor, 2), parts.anchor)
    sentence = rank(text, 0)
    if not anchors:
        return sentence
    return _combine(rank(parts.subject, 1), sentence, anchors, parts.kind)
