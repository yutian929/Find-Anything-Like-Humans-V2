"""Query-side verification with the stored map. No inference or tracker access here."""
from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path
import re
from zipfile import BadZipFile

import cv2
import numpy as np


METHOD = "attribute_verified_top_two"
MODEL = "ViT-B-16-SigLIP2-256"
_TABLES = {"table", "desk", "writing desk", "coffee table", "cocktail table", "dining table",
           "round table", "side table", "end table", "dinning table", "table top"}


def sample(xyz, colors):
    """Copy at most 256 RGB and height observations. Never retain tracker-owned arrays."""
    stride = max(1, (len(colors) + 255) // 256)
    return colors[::stride].copy(), xyz[::stride, 2].astype(np.float32, copy=True)


@lru_cache(maxsize=1)
def _bank():
    # Only the query thread loads this file. The detector vocabulary is independent
    # of the rooms under test. No category whitelist or translated query table.
    try:
        with np.load(Path(__file__).with_name("labels_b256.npz"), allow_pickle=False) as data:
            names = data["labels"].tolist()
            directions = data["directions"]
            scale, mean = data["scale"], data["mean"]
            if (directions.shape != (len(names), 768) or scale.shape != (len(names),)
                    or mean.shape != (768,) or not np.isfinite(mean).all() or not np.isfinite(scale).all()):
                raise ValueError("Invalid label embeddings")
            return {n: i for i, n in enumerate(names)}, directions, scale, mean
    except (OSError, KeyError, ValueError, BadZipFile):
        logging.getLogger(__name__).warning("Label bank unavailable, skipping label adjustment", exc_info=True)
        return None


def affinities(labels, query):
    bank = _bank()
    if bank is None:
        return {}
    ids, directions, scale, mean = bank
    names = sorted(set(labels).intersection(ids))
    if not names:
        return {}
    keys = [ids[n] for n in names]
    q = query - mean
    values = np.einsum("ij,j->i", directions[keys], q) * scale[keys] / max(float(np.linalg.norm(q)), 1e-6)
    return dict(zip(names, values.tolist()))


# HSV hue angles in OpenCV units. Restrict single-character Chinese color prefixes
# to unambiguous patterns so that e.g. 篮球, 红外线 and 白板 aren't parsed as colors.
_HUES = {"red": (0, 11), "orange": (15, 6), "yellow": (26, 9), "green": (62, 27),
         "blue": (111, 18), "purple": (143, 15), "pink": (167, 10)}
_COLORS = dict(zip("红橙黄绿蓝紫粉黑白灰银", (*_HUES, "black", "white", "gray", "silver")))
_EN = re.compile(r"\b(red|orange|yellow|green|blue|purple|pink|black|white|gray|grey|silver)\b", re.I)
_ZH = re.compile(r"(银灰|[红橙黄绿蓝紫粉黑白灰银])(?:色|(?=(?:瓶|杯|壶)?盖|桌|椅|沙发))")
_TABLE_ZH = re.compile(r"^(?:在)?([红橙黄绿蓝紫粉黑白灰银])?色?(?:的)?(?:书|餐|茶|圆)?桌(?:子|面)?上的\s*(.+)$")
_TABLE_EN = re.compile(r"^(.+?)\s+on (?:a |the )?(?:(\w+) )?(?:table|desk)$", re.I)


@dataclass(frozen=True)
class Intent:
    subject: str
    color: str | None = None
    cap: bool = False
    on_table: bool = False
    table_color: str | None = None
    dark_body: bool = False


def parse(text):
    subject = text.strip()
    surface = None
    table = _TABLE_ZH.fullmatch(subject)
    if table:
        surface, subject = _COLORS.get(table[1]), table[2].strip()
    else:
        table = _TABLE_EN.fullmatch(subject)
        if table and (table[2] is None or _EN.fullmatch(table[2])):
            subject = table[1].strip()
            surface = (table[2] or "").lower().replace("grey", "gray") or None
        else:
            table = None
    # Avoid turning the color of an unrelated reference into a target attribute.
    if not subject or re.search(r"不是|不要|除了|或|旁边|附近|上[面的]|下[面的]|左边|右边|\b(?:not|or|beside|near|next to)\b", subject, re.I):
        return Intent(text)
    cap = False
    color = None
    z = _ZH.search(subject)
    e = _EN.search(subject)
    if z:
        color = _COLORS.get(z[1], "silver")
        suffix = subject[z.end():]
        cap = bool(re.match(r"(?:的)?(?:瓶|杯|壶)?盖(?:的)?[^的].*", suffix))
        if not cap and _ZH.search(suffix):
            color = None
    elif e:
        color = e[1].lower().replace("grey", "gray")
        cap = bool(re.search(r"\bwith (?:a )?\w+ (?:cap|lid)\b", subject, re.I)
                   or re.match(r"[- ](?:capped|lidded)\b", subject[e.end():], re.I))
        if _EN.search(subject, e.end()):
            color = None
            cap = False
    return Intent(subject, color, cap, bool(table), surface, bool(re.search(r"深色|\bdark\b", subject, re.I)))


def color_vote(points, color, *, top=False, tabletop=False):
    """Three outcomes: visible support, inconclusive, or strong conflict."""
    if points is None or not color:
        return 0
    rgb, z = points
    if len(rgb) < 12:
        return 0
    if top:
        # A quantile by point count can miss caps on densely sampled bottle bodies.
        low, high = float(z.min()), float(z.max())
        if high <= low:
            return 0
        rgb = rgb[z >= high - .32 * (high - low)]
    if len(rgb) < 5:
        return 0
    h, s, v = cv2.cvtColor(rgb[None], cv2.COLOR_RGB2HSV)[0].T
    if color == "dark":
        return -1 if np.mean(v >= 150) > .60 else 0
    if color in _HUES:
        center, radius = _HUES[color]
        d = np.abs(h.astype(np.int16) - center)
        visible = v > 35
        count = np.count_nonzero(visible)
        if count < max(5, .45 * len(h)):
            return 0
        chromatic = (np.minimum(d, 180-d) <= radius) & visible
        ratio = np.count_nonzero(chromatic & (s >= 54)) / count
        if ratio >= (.08 if top else .13):
            return 1
        # A mild color cast in an otherwise neutral surface is poor evidence.
        strong = np.count_nonzero(chromatic & (s >= 75)) / count
        if (ratio < .035 or (not top and strong < .035 and ratio < .10)) and count >= (7 if top else 22):
            return -1
        return 0
    if color in ("gray", "silver"):
        ratio = np.mean((s < 56) & (v > 42))
        return 1 if ratio > .40 else -1 if ratio < .10 and np.mean(s > 85) > .7 else 0
    if color == "white":
        ratio = np.mean((s < 55) & (v >= 160))
        # Keep the brighter cutoff for upward-facing tabletops. For objects
        # with shaded sides, middling neutral shades remain inconclusive.
        conflict = np.mean((v < (140 if tabletop else 100)) | (s > 90)) > .70
        return 1 if ratio >= .32 else -1 if ratio < .07 and conflict else 0
    if color == "black":
        ratio = np.mean(v <= 80)
        return 1 if ratio > .32 else -1 if ratio < .05 and np.mean(v > 140) > .7 else 0
    return 0


def table_vote(row, tables):
    """Use the nearest supporting surface. Missing or ambiguous geometry is unknown."""
    box = row["box"]
    if not tables or "center" not in box or "size" not in box:
        return 0
    x, y, z = box["center"]
    bottom = z - box["size"][2] / 2
    evidence = []
    for surface, vote in tables:
        if surface is row:
            continue
        b = surface["box"]
        if "center" not in b or "size" not in b:
            continue
        (tx, ty, tz), (w, d, h) = b["center"], b["size"]
        gap = abs(bottom - (tz + h/2))
        if gap > .13 or z <= tz:
            continue
        yaw = b.get("yaw", 0)
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = x-tx, y-ty
        if abs(dx*c+dy*s) <= w/2+.035 and abs(dy*c-dx*s) <= d/2+.035:
            evidence.append((gap, vote))
    if not evidence:
        return 0
    nearest = min(p[0] for p in evidence)
    votes = {v for gap, v in evidence if gap < nearest+.04}
    return votes.pop() if len(votes) == 1 else 0


def shape_vote(row, subject, strongest):
    """Only check explicit shape words against full, measured boxes."""
    box = row["box"]
    if box.get("partial") or "size" not in box:
        return 0.
    length, width, thickness = sorted(box["size"], reverse=True)
    if re.search(r"长方形|长条|横向|\b(rectangular|oblong)\b", subject, re.I):
        if length < 1.30 * width:
            return -.075
        if length > 1.9 * width and thickness < .4 * width:
            return .008
    if re.search(r"圆形|圆桌|\b(round|circular)\b", subject, re.I):
        # A circular face can be upright. Only assume horizontal orientation
        # for support surfaces, otherwise allow any pair of similar axes.
        w, d, h = box["size"]
        axes = [(w, d)] if row["label"].casefold() in _TABLES else [(w, d), (w, h), (d, h)]
        if all(max(a, b) > 1.4 * min(a, b) for a, b in axes):
            return -.055
    if strongest and re.search(r"小|\bsmall\b", subject, re.I):
        ref = strongest["box"]
        if "size" in ref and not ref.get("partial") and max(box["size"][:2]) > 1.65 * max(ref["size"][:2]):
            return -.055
    return 0.


def _consensus(rows, views, query):
    """A repeatable match sets a soft reference for weaker, less specific hits."""
    if not rows or not views:
        return
    first = rows[0]
    history = views.get(first["id"])
    if (history is None or len(history) < 8 or first["state"] == "absent"
            or first["score"] is None or first["score"] <= 0.):
        return
    average = float(np.einsum("ij,j->i", history, query).mean())
    reference = min(average, first["score"])
    if reference <= .075:
        return
    # This function is strictly increasing below the reference. Preserve order
    # even for small positive scores, unscored rows and exact ties.
    for row in rows[1:]:
        score = row["score"]
        if score is not None and 0. < score < reference:
            updated = score * (score / reference)
            row.setdefault("adjustments", {})["consensus"] = updated - score
            row.setdefault("visual_score", score)
            row["score"] = updated


def rerank(rows, query, samples, intent, *, labels=True, attributes=True, views=None):
    """Use the unmodified ranking for all comparisons, before applying any bonuses."""
    candidates = [r for r in rows if r["score"] is not None and r["score"] >= .060]
    scores = affinities((r["label"].casefold() for r in candidates), query) if labels else {}
    tables = []
    if attributes and intent.on_table:
        tables = [(r, color_vote(samples.get(r["id"]), intent.table_color, top=True, tabletop=True)
                   if intent.table_color else 1) for r in rows
                  if r["state"] != "absent" and r["label"].casefold() in _TABLES]
    best_by_label = {}
    for r in candidates:
        if r["state"] != "absent":
            best_by_label.setdefault(r["label"].casefold(), r)
    rivals = []
    leader = max((scores.get(name, 0.) for name in best_by_label), default=0.)
    for row in candidates:
        raw = row["score"]
        label = row["label"].casefold()
        affinity = scores.get(label)
        changes = {}
        strongest = best_by_label.get(label)
        vote = 0
        if attributes:
            if intent.cap and label.split(" ")[-1] in ("lid", "cap"):
                changes["part_only"] = -.65 * raw
            vote = color_vote(samples.get(row["id"]), intent.color, top=intent.cap)
            if vote:
                changes["color"] = .006 if vote > 0 else -.075
            if intent.dark_body and color_vote(samples.get(row["id"]), "dark") < 0:
                changes["brightness"] = -.045
            if (shape := shape_vote(row, intent.subject, strongest)):
                changes["shape"] = shape
            support = table_vote(row, tables)
            if support:
                changes["support"] = .008 if support > 0 else -.070
        if affinity is not None:
            history = views.get(row["id"]) if views else None
            repeated = history is not None and len(history) >= 8
            # Permit an unusually close label to rescue the best instance.
            # Extra instances need independent visual evidence across views.
            eligible = raw >= .095 or (strongest is row and affinity >= .40)
            if repeated and not eligible and affinity >= .40 and raw >= .075:
                eligible = float(np.einsum("ij,j->i", history, query).mean()) >= .075
            compatible = not any(x < 0 for x in changes.values())
            if intent.color in _HUES and vote <= 0:
                compatible = False
            if compatible and eligible and affinity > .27:
                bonus = min(.013, .12 * (affinity - .27))
                if repeated and strongest is row and affinity == leader:
                    bonus = max(bonus, min(.045, .22 * (affinity - .35)))
                changes["agreement"] = bonus
            # A visible object can provide category evidence even if its color
            # does not match. A weaker view needs strong independent agreement.
            support = raw + (changes.get("agreement", 0.) if repeated and affinity >= .40 else 0.)
            if row["state"] != "absent" and support >= .095:
                rivals.append((support, affinity))
        row.update(visual_score=raw, label_similarity=affinity, adjustments=changes)
    rivals.sort(reverse=True)
    cursor = 0
    reference = 0.
    for row in candidates:
        raw = row["score"]
        affinity = row["label_similarity"]
        changes = row["adjustments"]
        while cursor < len(rivals) and rivals[cursor][0] >= raw-.035:
            reference = max(reference, rivals[cursor][1])
            cursor += 1
        if affinity is not None:
            if reference > .30 and reference - affinity > .13:
                changes["competition"] = -min(.060, .36 * (reference-affinity-.09))
            elif affinity < .085:
                changes["weak_label"] = -.009
        row["score"] = max(-1., min(1., raw + sum(changes.values())))
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))
    _consensus(rows, views, query)
    return rows
