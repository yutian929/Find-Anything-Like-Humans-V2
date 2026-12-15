"""Review ambiguous vector matches against historical RGB evidence on demand."""

from collections import OrderedDict
from functools import lru_cache
import logging
import sqlite3
from threading import Lock

import cv2
import numpy as np

from . import bilingual


_CROP_FLOOR = .10  # Internal confidence of an individual crop, not the API threshold.
_UNAVAILABLE = (RuntimeError, OSError, ValueError, KeyError, cv2.error, sqlite3.Error)


def _supported(scores):
    """Do not promote a foreground match that depends on added background."""
    return np.count_nonzero(scores >= _CROP_FLOOR) >= 2 and np.ptp(scores) <= .05


@lru_cache(maxsize=1)
def _translations():
    bank = bilingual._bank()
    if bank is None:
        return {}
    names = {}
    for english, (_, aliases) in bank[0].items():
        for alias in aliases:
            names.setdefault(alias, set()).add(english)
    return {key: next(iter(values)) for key, values in names.items() if len(values) == 1}


def _bottle_forms(text):
    if text.startswith("瓶装"):
        contents = text[2:]
    elif text.endswith("瓶"):
        contents = text[:-1]
    else:
        return None
    names = _translations()
    noun = names.get(contents)
    # Preserve established container words such as thermos and baby bottle.
    if len(contents) < 2 or not noun or "bottle" in noun or contents + "瓶" in names:
        return None
    return "瓶装" + contents, contents + "瓶"


def _agree(first, second, index):
    """An ambiguous thumbnail may corroborate, but never create, this match."""
    if not first or not second or first["id"] != second["id"] or first["label"] != "bottle":
        return False
    gid = first["id"]
    return (len(index.features[gid]) >= 8 and min(first["score"], second["score"]) > .10
            and min(first["view_mean"], second["view_mean"]) >= .075)


def _contents_conflict(peers, index, features, prompts, winner, best):
    """Check the unqualified noun before allowing packaging to create a hit."""
    direct = {gid: float((v @ prompts[4]).mean()) for gid, v in features.items()}
    local = direct[winner]
    rival = max(score for gid, score in direct.items() if gid != winner)
    if best < .105:
        # Marginal crop scores are often generic bottle matches. Require
        # independent support for the contents and for the translated query.
        translated = features[winner] @ prompts[1:4].mean(axis=0)
        # A high average from padding alone can describe the neighbouring item.
        if local < .080 or local - rival < .010 or translated[0] < .09 or translated.mean() < .10:
            return True
    if index is None or local >= rival:
        return False
    scene = {r["id"]: float((index.features[r["id"]] @ prompts[4]).mean())
             for r in peers if r["id"] in features}
    return any(direct[gid] > local + .005 and value > scene[winner] + .005
               for gid, value in scene.items())


def _intent(text, ranked):
    """Resolve a contents noun, distinct from the detected container class."""
    if not ranked or ranked[0]["score"] >= .16:
        return None
    unit, sep, contents = text.strip().partition("装")
    explicit = bool(sep)
    if not explicit:
        if ranked[0]["score"] >= .10 or ranked[0]["label"] != "bottle":
            return None
        contents, unit = unit, "瓶"
    if unit != "瓶" or len(contents) < 2:
        return None
    noun = _translations().get(contents)
    if not noun or "bottle" in noun:
        return None
    # A missing or very weak prior is not enough to infer packaging.
    peers = [r for r in ranked if r["label"] == "bottle" and r["score"] >= .025
             and max(r["box"]["size"]) <= .55]
    if len(peers) < 2 or not any(r["label"] == "bottle" for r in ranked[:3]):
        return None
    return contents, noun, explicit, peers[:8]


def _views(jpg, bounds):
    rgb = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if rgb is None:
        return []
    x, y, u, v = bounds
    h, w = rgb.shape[:2]
    if not (0 <= x < u <= w and 0 <= y < v <= h) or min(u-x, v-y) < 10:
        return []
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    images = [rgb[y:v, x:u]]
    cx, cy = (x+u)/2, (y+v)/2
    for pad in (.15, .40):
        radius = (.5 + pad) * max(u-x, v-y)
        images.append(rgb[max(0, int(cy-radius)):int(cy+radius), max(0, int(cx-radius)):int(cx+radius)])
    return images


class CropCheck:
    """Cache only feature vectors, by observation, within a single mapper session."""

    def __init__(self, encoder, read_evidence, *, verify_bottles=True, verify_objects=False):
        self.encoder = encoder
        self.read_evidence = read_evidence
        self.verify_bottles = verify_bottles
        self.verify_objects = verify_objects
        self.cache = OrderedDict()
        self.prompts = OrderedDict()
        self.lock = Lock()

    def _embeddings(self, peers):
        saved = self.read_evidence([r["id"] for r in peers])
        result, missing, images = {}, [], []
        for gid, (jpg, info) in saved.items():
            box = tuple(info["bbox_xyxy_px"])
            key = (gid, info["timestamp_ns"], box)
            if key in self.cache:
                self.cache.move_to_end(key)
                result[gid] = self.cache[key]
                continue
            views = _views(jpg, box)
            if views:
                missing.append(key)
                images.extend(views)
        if images:
            # Bound peak memory and lock time on the shared vision tower.
            vectors = np.concatenate([self.encoder.encode_crops(images[i:i+6])
                                      for i in range(0, len(images), 6)])
            for key, vec in zip(missing, vectors.reshape(len(missing), 3, -1)):
                result[key[0]] = self.cache[key] = vec
            while len(self.cache) > 64:
                self.cache.popitem(last=False)
        return result

    def rerank(self, rows, text, query, index, score_form):
        text = text.strip()
        if not rows or rows[0]["score"] is None:
            return rows
        if self.verify_bottles:
            forms = _bottle_forms(text)
            if forms and sum(r["label"] == "bottle" for r in rows) >= 2:
                canonical, alias = forms
                try:
                    other = score_form(alias if text == canonical else canonical)
                except _UNAVAILABLE:
                    logging.getLogger(__name__).warning("Bottle alias unavailable", exc_info=True)
                    return rows
                primary, secondary = (rows, other) if text == canonical else (other, rows)
                agree = _agree(primary[0], secondary[0], index)
                if self.adjust(primary, canonical, agree=agree, index=index):
                    # Preserve a visually strong container match when the
                    # contents formulation has no match and no decisive crop.
                    first = secondary[0]
                    if (primary[0]["score"] <= .10 < first["score"] and first["label"] == "bottle"
                            and first["visual_score"] >= .10 and first["view_mean"] >= .075
                            and not first["adjustments"].get("name_support")
                            and not any(r["adjustments"].get("crop_evidence", 0.) < 0
                                        for r in primary if r["score"] is not None)):
                        return secondary
                    return primary
                return rows
            if self.adjust(rows, text, index=index):
                return rows
        if self.verify_objects:
            self._objects(rows, text, query, index)
        return rows

    def _objects(self, rows, text, query, index):
        noun = _translations().get(text)
        if not noun:
            return
        candidates = []
        for row in rows:
            history = index.feature_confidences.get(row["id"])
            if row["state"] == "absent" or row["score"] is None or history is None or len(history) < 3:
                continue
            label = row["label"].casefold()
            if not label:
                continue
            # Seek local confirmation for e.g. a paper cup detected as a cup.
            subtype = (noun.endswith(" " + label) and max(row["box"]["size"]) <= .55
                       and .045 <= row["supported_score"] and row["score"] <= .10)
            weak = ((label == noun or label.endswith(" " + noun))
                    and row["score"] > .10 and row["supported_score"] < .11)
            if (subtype and np.median(history) >= .55) or (weak and np.median(history) < .50):
                candidates.append((row, subtype))
                if len(candidates) >= 8:
                    break
        if not candidates:
            return
        try:
            with self.lock:
                features = self._embeddings([r for r, _ in candidates])
            scales = {gid: vec @ query for gid, vec in features.items()}
        except _UNAVAILABLE:
            logging.getLogger(__name__).warning("Object crops unavailable, keeping vector scores", exc_info=True)
            return
        for row, subtype in candidates:
            scores = scales.get(row["id"])
            if scores is None:
                continue
            vote = float(scores.mean())
            row.update(crop_score=vote, crop_views=scores.tolist())
            if subtype and _supported(scores) and scores[0] >= .095 and vote > .110:
                adjusted = vote
            elif not subtype and vote < .080 and max(scores) < .095:
                # Detector agreement, peers and translated names all depend on
                # the same weak label. Revert to independently supported vision.
                adjusted = min(row["score"], row["supported_score"] - .010)
            else:
                continue
            row["adjustments"]["crop_evidence"] = adjusted - row["score"]
            row["score"] = adjusted
        rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))

    def adjust(self, rows, text, *, agree=False, index=None):
        ranked = [r for r in rows if r["score"] is not None and r["state"] != "absent"]
        intent = _intent(text, ranked)
        if intent is None:
            return
        contents, noun, explicit, peers = intent
        try:
            with self.lock:
                features = self._embeddings(peers)
                if len(features) < 2:
                    return
                if contents not in self.prompts:
                    self.prompts[contents] = self.encoder.encode_text([
                        f"瓶装{contents}", f"a bottle of {noun}", f"a photo of a bottle of {noun}",
                        f"{noun} in a bottle", contents])
                    if len(self.prompts) > 32:
                        self.prompts.popitem(last=False)
                self.prompts.move_to_end(contents)
                prompts = self.prompts[contents]
            query = .5 * (prompts[0] + prompts[1:4].mean(axis=0))
            scales = {gid: vec @ query for gid, vec in features.items()}
            votes = {gid: float(scores.mean()) for gid, scores in scales.items()}
        except _UNAVAILABLE:
            logging.getLogger(__name__).warning("Crop check unavailable, keeping vector scores", exc_info=True)
            return
        best, second = sorted(votes.values(), reverse=True)[:2]
        if not explicit:
            # Inferring a container must not change the subject: require the
            # original, unqualified query to independently favour the same crop.
            direct = sorted(((float((vec @ prompts[4]).mean()), gid) for gid, vec in features.items()), reverse=True)
            if (votes[direct[0][1]] != best or direct[0][0] - direct[1][0] < .01
                    or not _supported(scales[direct[0][1]]) or best < .095 or best - second < .01):
                return
        winner = max(votes, key=votes.get)
        decisive = best >= .095 and best - second >= .006 and _supported(scales[winner])
        if explicit and decisive and _contents_conflict(peers, index, features, prompts, winner, best):
            decisive = False
        for row in ranked:
            vote = votes.get(row["id"])
            if vote is None:
                if not explicit or row["label"] == "bottle":
                    continue
                # A different container should not win on a generic name bonus.
                delta = -row["adjustments"].get("name_support", 0.)
                if not delta:
                    continue
            else:
                row["crop_score"] = vote
                support = _supported(scales[row["id"]])
                row["crop_views"] = scales[row["id"]].tolist()
                rival = second if vote == best else best
                adjusted = vote + float(np.clip(vote-rival, -.025, .01))
                if not decisive or not support:
                    if not decisive and agree and row is ranked[0] and vote >= .080 and best - vote <= .006:
                        continue
                    # Uncertain crops can veto a marginal false hit, never
                    # introduce a match or impose a single-result policy.
                    if vote >= (_CROP_FLOOR if not support else .09) or row["score"] < .10:
                        continue
                    adjusted = min(row["score"], vote)
                if not explicit and vote != best:
                    continue
                delta = adjusted - row["score"]
            row["adjustments"]["crop_evidence"] = delta
            row["score"] += delta
        rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))
        return True
