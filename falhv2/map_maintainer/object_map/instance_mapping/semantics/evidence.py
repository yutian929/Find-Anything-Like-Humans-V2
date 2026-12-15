"""Optional query-time checks on the single-scale B256 index. No model calls."""

from collections import Counter

from . import verify
from .consistency import ramp, word_lookup


def _label(row):
    return row["label"].strip().casefold()


def _pair(row):
    return _label(row), row.get("visual_word")


def adjust(rows, index):
    """Rescore against the same frozen set of proposals, then sort once."""
    active = [a for a in rows if a["score"] is not None and a["state"] != "absent"]
    if not active or not any(a.get("label_similarity") is not None for a in active):
        return rows
    bank = verify._bank()
    if bank is None:
        return rows
    word = word_lookup()
    best = active[0]["score"]
    first = _label(active[0])
    leader = max((a.get("label_similarity") or 0.) * ramp(a["supported_score"], .065, .10) for a in active)
    counts = Counter(_pair(a) for a in active if a["score"] > .09)
    # Limit any positive correction to near ties in otherwise weak result sets.
    close = ramp(.13 - best, 0., .030)
    pending = []
    for a in active:
        gid, score = a["id"], a["score"]
        history = index.feature_confidences.get(gid)
        # Two bonuses combined are bounded by .055. Never discard any rows here.
        if score <= .045 or history is None or not len(history) or a.get("label_similarity") is None:
            continue
        quality = float(history.mean())
        name, inferred = _pair(a)
        label = a["label_similarity"]
        visual = a.get("word_similarity") or 0.
        delta = a["adjustments"]
        # Context and neighbour penalties already account for shared pixels.
        available = 1. - ramp(-delta.get("context", 0.) - delta.get("neighbor", 0.), 0., .010)
        related = name == first or name.endswith(" " + first) or first.endswith(" " + name)
        conflict = 0.
        if not related and available:
            conflict = (ramp(leader - label, .08, .20) * (1. - ramp(label, .22, .45))
                        * ramp(leader, .32, .51) * ramp(best, .105, .16) * available)

        # A weak nearest word can coincide with the query by chance. Check it
        # against all stored views and discount the penalty for repeated support.
        isolated = (ramp(visual - label, .05, .27) * ramp(visual, .41, .57)
                    * (1. - ramp(counts[_pair(a)], 1., 3.)) * available * (1. - close))
        if isolated:
            direction = word(inferred)
            if direction is None:
                isolated = 0.
            else:
                cosine = float(index.features[gid].mean(axis=0) @ (direction + bank[3]))
                isolated *= ramp(.120 - cosine, 0., .022)

        # A strong name with both weak detections and weak visual support.
        doubtful = ramp(label, .40, .57) * ramp(.58 - quality, 0., .24) * (1. - ramp(visual, .20, .48))
        if doubtful:
            direction = word(name)
            if direction is None:
                doubtful = 0.
            else:
                margin = float(index.features[gid].mean(axis=0) @ direction)
                doubtful *= ramp(.055 - margin, 0., .025)

        near = close * (1. - ramp(best - score, .005, .032)) * ramp(a["supported_score"], .055, .085)
        direct = near * ramp(label, .50, .62) * ramp(quality, .40, .65)
        indirect = near * ramp(visual, .48, .58) * ramp(label, .19, .34) * ramp(quality, .35, .46)
        changes = dict(class_gap=-.10 * conflict, weak_word=-.05 * isolated, weak_label=-.07 * doubtful,
                       direct_support=.025 * direct, joint_support=.030 * indirect)
        if any(changes.values()):
            pending.append((a, changes))
    for a, changes in pending:
        a["pre_check_score"] = a["score"]
        a["adjustments"].update(changes)
        a["score"] = min(1., max(-1., a["score"] + sum(changes.values())))
    if pending:
        rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))
    return rows
