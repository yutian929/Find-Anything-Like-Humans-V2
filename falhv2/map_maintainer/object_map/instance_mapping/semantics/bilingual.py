"""Bounded checks using Chinese and English label evidence on the same published index."""

from functools import lru_cache
import logging
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from .consistency import ramp


@lru_cache(maxsize=1)
def _bank():
    """Optional quantized text tower outputs. Never encode class names on the robot."""
    try:
        with np.load(Path(__file__).with_name("labels_zh_b256.npz"), allow_pickle=False) as data:
            labels = data["labels"].tolist()
            aliases = data["aliases"].tolist()
            directions, scale, mean = data["directions"], data["scale"], data["mean"]
            n = len(labels)
            if (not n or len(aliases) != n or directions.shape != (n, 768) or directions.dtype != np.int8
                    or mean.shape != (768,) or scale.shape != (n,) or not np.isfinite(mean).all()
                    or not np.isfinite(scale).all() or (scale <= 0.).any()):
                raise ValueError("Invalid Chinese label bank")
            table = {name: (i, tuple(filter(None, names.split("|"))))
                     for i, (name, names) in enumerate(zip(labels, aliases))}
        return table, directions, scale, mean
    except (OSError, KeyError, TypeError, ValueError, BadZipFile, EOFError):
        logging.getLogger(__name__).warning("Chinese label bank unavailable, using previous scores", exc_info=True)
        return None


def _coverage(text, aliases):
    """Best normalized common subsequence, requiring the final character to agree."""
    best = 0.
    for alias in aliases:
        if len(alias) < 2 or alias[-1] != text[-1]:
            continue
        if alias == text:
            return 1.
        # A common subsequence cannot be longer than the shorter string.
        length = len(alias) + len(text)
        if 2 * min(len(alias), len(text)) < .54 * length:
            continue
        prev = [0] * (len(alias) + 1)
        for char in text:
            row = [0]
            for j, other in enumerate(alias):
                row.append(prev[j] + 1 if char == other else max(prev[j + 1], row[-1]))
            prev = row
        best = max(best, 2. * prev[-1] / length)
    return best


def _compare(text, query, names, bank):
    """Read only labels present in this snapshot."""
    table, directions, scale, mean = bank
    keys = sorted(names.intersection(table))
    if not keys:
        return {}
    indices = [table[name][0] for name in keys]
    q = query - mean
    cosine = np.einsum("ij,j->i", directions[indices], q) * scale[indices] / max(float(np.linalg.norm(q)), 1e-6)
    return {name: (score, _coverage(text, table[name][1])) for name, score in zip(keys, cosine.tolist())}


def _corrections(row, zh, coverage, quality, rival, en_peak, best, second):
    english = row["label_similarity"]
    visual = row["supported_score"]
    inferred = row.get("word_similarity") or 0.
    prior = row["adjustments"]
    # Resolve near ties in English only when the Chinese query favours a
    # well-supported alternative. Keep subtypes of the leading class eligible.
    conflict = 0.
    if rival is not None:
        conflict = (ramp(rival, .55, .70) * ramp(rival - zh, .075, .18)
                    * ramp(english - zh, -.26, -.075) * ramp(en_peak - english, .14, .08))

    # Compensate for a weak cross-language match. Do not override a previous
    # rejection of an unreliable word, an unreliable label, or a nested fragment.
    rejected = sum(prior.get(k, 0.) for k in ("weak_label", "weak_word", "fragment"))
    alias = (ramp(visual, .040, .066) * ramp(rejected, -.012, 0.) * ramp(coverage, .54, .82)
             * max(ramp(english, .66, .54), ramp(zh, .85, .98))
             * max(ramp(zh, .45, .64), ramp(coverage, .64, .79)))

    # A unique leader with strong detections can be under-scored when image
    # nearest-word inference has little to contribute. Equal scores get no boost.
    lead = (ramp(row["score"] - second, 0., .014) * ramp(best, .15, .10)
            * ramp(visual, .048, .077) * ramp(quality, .40, .72) * ramp(zh, .20, .40)
            * ramp(english, .245, .35) * ramp(english, .60, .49) * ramp(inferred, .21, .145))
    # Discount marginal hits with little support from either source.
    weak = (ramp(row["score"], .075, .10) * ramp(coverage, .73, .45) * ramp(best, .14, .108)
            * ramp(english, .32, .16) * ramp(inferred, .32, .24))
    return dict(bilingual_conflict=-.08 * conflict, weak_match=-.035 * weak,
                name_support=max(.08 * alias, .05 * lead))


def adjust(rows, index, text, query):
    """Only inspect scored, non-absent rows from the prior single-scale pass."""
    text = text.strip()
    if not re.search(r"[\u3400-\u9fff]", text) or len(text) > 64:
        return rows
    active = [a for a in rows if a["score"] is not None and a["state"] != "absent"]
    if not active or active[0]["score"] <= .02:
        return rows
    labels = {a["label"].strip().casefold() for a in active if a.get("label_similarity") is not None}
    bank = _bank() if labels else None
    if bank is None:
        return rows
    names = _compare(text, query, labels, bank)
    if not names:
        return rows
    best = active[0]["score"]
    second = active[1]["score"] if len(active) > 1 else -1.
    en_peak = max(a.get("label_similarity") or 0. for a in active)
    head, leader = -1., ""
    pending = []
    for a in active:
        name = a["label"].strip().casefold()
        if name not in names or a.get("label_similarity") is None:
            continue
        zh, coverage = names[name]
        vote = zh * ramp(a["supported_score"], .058, .09)
        if vote > head:
            head, leader = vote, name
        history = index.feature_confidences.get(a["id"])
        # At most .08 can be added. Keep every row in the output, including
        # those too weak to reach the calibrated .10 cutoff.
        if a["score"] > .02 and history is not None and len(history):
            pending.append((a, name, zh, coverage, float(history.mean())))
    changed = False
    for a, name, zh, coverage, quality in pending:
        rival = None if name.endswith(" " + leader) else head
        delta = _corrections(a, zh, coverage, quality, rival, en_peak, best, second)
        if any(delta.values()):
            changed = True
            a.update(before_bilingual=a["score"], chinese_similarity=zh, alias_coverage=coverage)
            a["adjustments"].update(delta)
            a["score"] = min(1., max(-1., a["score"] + sum(delta.values())))
    if changed:
        rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.), r["id"]))
    return rows
