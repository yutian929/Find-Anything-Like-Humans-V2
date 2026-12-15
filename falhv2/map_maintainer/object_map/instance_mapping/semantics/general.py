"""Object-independent retrieval using only the query, labels and published image features."""
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import numpy as np

from . import verify

METHOD = "multiview_label_agreement"


@lru_cache(maxsize=1)
def _image_bank():
    """Approximate uncentred cosine ordering from V2's quantized text directions."""
    bank = verify._bank()
    if bank is None:
        return None
    ids, directions, scale, mean = bank
    unit = directions.astype(np.float32) * scale[:, None]
    lengths = np.linalg.norm(unit, axis=1)
    if np.any(lengths < 1e-6) or float(mean @ mean) >= 1:
        return None
    unit /= lengths[:, None]
    # Each original text embedding t had unit length. Solve |mean + r*u| = 1.
    # The mean contributes the same dot product to every word, so it can be omitted.
    offset = unit @ mean
    unit *= (np.sqrt(offset**2 + (1. - float(mean @ mean))) - offset)[:, None]
    unit.flags.writeable = False
    return unit, tuple(ids)


_words = OrderedDict()
_word_lock = Lock()


def _lookup(matrix, names, keys):
    """Batch cold lookups to read the same 13 MiB matrix fewer times on L2."""
    vectors = [np.frombuffer(key, dtype=np.float32) for key in keys]
    if len(keys) < 4:
        return {key: names[int(np.argmax(matrix @ v))] for key, v in zip(keys, vectors)}
    scores = np.stack(vectors) @ matrix.T
    result = {}
    for key, vector, row in zip(keys, vectors, scores):
        idx = int(np.argmax(row))
        # Resolve near ties with the same reduction as a single-item cache miss.
        if np.count_nonzero(row >= row[idx] - 1e-5 * max(1., abs(float(row[idx])))) > 1:
            idx = int(np.argmax(matrix @ vector))
        result[key] = names[idx]
    return result


def _nearest_words(keys):
    # Key by feature contents, never by a mutable tracker or a reusable map ID.
    with _word_lock:
        found = {k: _words[k] for k in keys.values() if k in _words}
        for key in found:
            _words.move_to_end(key)
    missing = list(dict.fromkeys(k for k in keys.values() if k not in found))
    if missing:
        # Keep inference and matrix operations outside the cache lock.
        new = _lookup(*_image_bank(), missing)
        with _word_lock:
            _words.update(new)
            while len(_words) > 384:
                _words.popitem(last=False)
        found.update(new)
    return {gid: found[key] for gid, key in keys.items()}


def _fallback_words(present, views, similarities):
    """Check a bounded shortlist only if detector labels provide little evidence."""
    if not present or not similarities:
        return {}
    best = max(similarities.get(r["label"].casefold(), 0.) *
               min(1., max(0., (r["supported_score"] - .05) / .05)) for r in present)
    if best >= .55:
        return {}
    shortlist = sorted(present, key=lambda r: (-r["supported_score"], r["id"]))[:8]
    if shortlist[0]["supported_score"] <= .07 or _image_bank() is None:
        return {}
    keys = {}
    for row in shortlist:
        # Even the largest bonus cannot lift a score under .05 over .10.
        if row["supported_score"] < .05:
            break
        gid = row["id"]
        pooled = views[gid].mean(axis=0, dtype=np.float32)
        keys[gid] = pooled.tobytes()
    return _nearest_words(keys)


def _ramp(value, low, high):
    return min(1., max(0., (value - low) / (high - low)))


def rerank(rows, query, views, *, labels=True, fallback=True):
    """Keep absolute visual evidence, even on maps with very few candidates."""
    scored = [row for row in rows if row["score"] is not None]
    if not scored:
        return rows
    present = [r for r in scored if r["state"] != "absent"]
    for row in scored:
        top = row["score"]
        row["visual_score"] = top
        row["supported_score"] = .60 * top + .40 * row["view_mean"]
    similarities = verify.affinities((r["label"].casefold() for r in scored), query) if labels else {}
    words = _fallback_words(present, views, similarities) if fallback else {}
    extra = verify.affinities(words.values(), query) if words else {}
    strengths = []
    leader = 0.
    for row in scored:
        similarity = similarities.get(row["label"].casefold())
        row["label_similarity"] = similarity
        detector = _ramp(similarity or 0., .30, .60)
        inferred = 0.
        word = words.get(row["id"])
        if word in extra:
            row.update(visual_word=word, word_similarity=extra[word])
            inferred = _ramp(extra[word] - .05, .30, .60)
        strength = max(detector, inferred)
        strengths.append((strength, min(detector, inferred)))
        if row["state"] != "absent":
            support = _ramp(row["supported_score"], .06, .10)
            leader = max(leader, strength * support)
    for row, (strength, overlap) in zip(scored, strengths):
        value = row["supported_score"]
        # A word alone should not rescue a weak image. Agreement between
        # detector and pooled image words can support a moderate visual hit.
        bonus = .060 * strength**2 * _ramp(value, .06, .11) + .025 * overlap
        changes = {
            "views": value - row["visual_score"],
            "offset": -.010,
            "agreement": min(.060, bonus),
            "competition": -.050 * max(0., leader - strength - .10),
        }
        row["adjustments"] = changes
        row["score"] = min(1., max(-1., row["visual_score"] + sum(changes.values())))
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))
    return rows
