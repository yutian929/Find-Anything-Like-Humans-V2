"""Cross-check a set of proposed matches using only the published search index."""

from math import degrees
import cv2
import numpy as np

from . import verify

METHOD = "multiview_set_consistency"


def ramp(value, low, high):
    return min(1.0, max(0.0, (value - low) / (high - low)))


def containment(inner, outer):
    """Fraction of a yaw-aligned inner box inside another, including height."""
    a, b = inner["size"], outer["size"]
    if min(*a, *b) <= 0.0:
        return 0.0
    height = min(a[2], b[2], (a[2] + b[2]) * 0.5 - abs(inner["center"][2] - outer["center"][2]))
    if height <= 0:
        return 0.0

    def planar(box):
        return (tuple(box["center"][:2]), tuple(box["size"][:2]), degrees(box["yaw"]))

    _, points = cv2.rotatedRectangleIntersection(planar(inner), planar(outer))
    if points is None:
        return 0.0
    return min(1.0, cv2.contourArea(points) * height / (a[0] * a[1] * a[2]))


def word_lookup():
    """Recover only requested centred directions. Cache for this query only."""
    bank = verify._bank()
    words = {}

    def word(label):
        if bank is None or label not in bank[0]:
            return None
        if label not in words:
            ids, directions, scale, mean = bank
            i = ids[label]
            u = directions[i].astype(np.float32) * scale[i]
            u /= max(1e-6, float(np.linalg.norm(u)))
            offset = float(u @ mean)
            words[label] = u * (np.sqrt(max(0.0, offset**2 + 1.0 - float(mean @ mean))) - offset)
        return words[label]

    return word


def check(rows, index, *, labels=True):
    """Use two bounded passes. Candidates within a pass never depend on traversal order."""
    candidates = [r for r in rows if r["score"] is not None and r["state"] != "absent"]
    if not candidates or not labels or not any(row.get("label_similarity") is not None for row in candidates):
        return rows
    first = candidates[0]
    peak = first["score"]
    name = first["label"].strip().casefold()
    agreement = ramp(first.get("label_similarity") or 0.0, 0.59, 0.69)
    strong = ramp(peak, 0.14, 0.16)
    # The sum of the first pass positive corrections is bounded by 0.095.
    # Drop no row from the result. Skip gathering evidence for weak proposals.
    active = [r for r in candidates if r["score"] > 0.005 and r["visual_score"] > 0.05]
    if not active or active[0] is not first:
        return rows
    pooled = {}

    def direction(gid):
        if gid not in pooled:
            v = index.features[gid].mean(axis=0, dtype=np.float32)
            pooled[gid] = v / max(1e-6, float(np.linalg.norm(v)))
        return pooled[gid]

    # Neighbor searches need only plausible supporters. Use a fixed budget for very large maps.
    support = [r for r in active if r["score"] > 0.09][:48]
    boxes = {}

    def bounds(row):
        gid = row["id"]
        if gid not in boxes:
            box = row["box"]
            size = np.asarray(box["size"], dtype=float)
            boxes[gid] = (
                np.asarray(box["center"], dtype=float),
                float(np.linalg.norm(size)) * 0.5,
                float(size[0] * size[1] * size[2]),
            )
        return boxes[gid]

    word = word_lookup()
    updates = []
    for row in active:
        gid = row["id"]
        old, image = row["score"], row["visual_score"]
        affinity = row.get("label_similarity") or 0.0
        label = row["label"].strip().casefold()
        history = index.feature_confidences.get(gid)
        quality = ramp(float(history.mean()), 0.45, 0.80) if history is not None and len(history) else 0.0
        # Detector confidence is useful only together with query-to-image agreement.
        clarity = 0.015 * quality * ramp(image, 0.105, 0.130)
        related = 0.0
        # A more specific English detector noun can be evidence for the same category.
        # Do not apply this in reverse to a broader label.
        subtype = bool(name) and label.endswith(" " + name)
        if strong and name and (label == name or subtype):
            similarity = float(direction(gid) @ direction(first["id"]))
            appearance = ramp(similarity, 0.63, 0.76)
            category = agreement * appearance * ramp(row["supported_score"], 0.05, 0.075)
            reliable = quality * ramp(image, 0.10, 0.125) * ramp(similarity, 0.7, 0.8)
            related = strong * 0.035 * max(category, reliable)
            if subtype:
                related += strong * category * max(0.0, -row["adjustments"].get("competition", 0.0))

        # If text favors the leader's name but the candidate image prefers its own
        # different name, the query may be matching a related object.
        conflict = 0.0
        anchor = first.get("label_similarity") or 0.0
        if strong and old > 0.05 and not subtype and label != name and anchor > 0.45 and anchor > affinity:
            target, alternative = word(name), word(label)
            if target is not None and alternative is not None:
                margin = float(index.features[gid].mean(axis=0) @ (alternative - target))
                conflict = (
                    strong
                    * ramp(anchor, 0.45, 0.62)
                    * ramp(anchor - affinity, 0.015, 0.08)
                    * ramp(margin, 0.004, 0.020)
                )
        # Similar-looking neighbors can contain the same visible object in their context.
        # Require independent label evidence before crediting the shared visual word twice.
        borrowed = ramp(old - row["supported_score"], 0.01, 0.04) * (1.0 - ramp(affinity, 0.16, 0.49))
        neighbors = support if borrowed > 0 or len(index.features[gid]) < 8 else ()
        hidden = overlap = 0.0
        for other in neighbors:
            oid = other["id"]
            if gid == oid:
                continue
            same = label == other["label"].strip().casefold()
            if not same and (borrowed <= 0 or other["score"] <= old):
                continue
            center, radius, volume = bounds(row)
            point, extent, outer = bounds(other)
            if same:
                if (
                    len(index.features[gid]) >= 8
                    or volume <= 0.0
                    or outer < 3.0 * volume
                    or other["score"] < old - 0.025
                    or len(index.features[oid]) < 3 * len(index.features[gid])
                ):
                    continue
            distance = float(np.linalg.norm(center - point))
            if distance >= radius + extent:
                continue
            if same:
                hidden = max(hidden, ramp(containment(row["box"], other["box"]), 0.65, 0.85))
            else:
                proximity = ramp((radius + extent - distance) / max(0.001, extent), 0.0, 0.5)
                similarity = float(direction(gid) @ direction(oid))
                overlap = max(
                    overlap, proximity * ramp(similarity, 0.68, 0.88) * ramp(other["score"], 0.09, 0.15)
                )
        updates.append(
            (
                row,
                {
                    "clarity": clarity,
                    "peer": related,
                    "context": -0.11 * borrowed * overlap,
                    "fragment": -0.10 * hidden,
                    "alternative": -0.08 * conflict,
                },
            )
        )
    for row, delta in updates:
        row["prior_score"] = row["score"]
        row["adjustments"].update(delta)
        row["score"] = max(-1.0, min(1.0, row["score"] + sum(delta.values())))
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.0), r["id"]))
    return _refine(rows, direction, bounds)


def _refine(rows, direction, bounds):
    # All comparisons are against the same set of results from the first pass.
    active = [r for r in rows if "prior_score" in r and r["score"] > 0.02]
    if not active or active[0]["score"] <= 0.085:
        return rows
    support = [r for r in active if r["score"] > 0.085][:48]

    def affinity(row):
        return max(row.get("label_similarity") or 0.0, row.get("word_similarity") or 0.0)

    confident = ramp(max(map(affinity, support)), 0.35, 0.44)
    pending = []
    for a in active:
        prior = a["score"]
        lost = -a["adjustments"].get("competition", 0.0)
        # Avoid crediting a proposal twice or undoing the fragment check.
        restore = (
            a["adjustments"]["peer"] == 0
            and a["adjustments"]["fragment"] == 0
            and a["adjustments"]["context"] == 0
            and a["adjustments"]["alternative"] == 0
        )
        revive = ramp(lost, 0.012, 0.030) * ramp(a["supported_score"], 0.068, 0.089) if restore else 0.0
        weak = confident * (1.0 - ramp(a.get("label_similarity") or 0.0, 0.32, 0.55)) if prior > 0.075 else 0.0
        if not revive and not weak:
            continue
        name = a["label"].strip().casefold()
        # Recover a penalty from the limited visual-word shortlist only when multiple
        # related instances have independent visual and label support. Preserve a
        # plausible minority group when comparing with a nearby different label.
        count = agree = proximity = 0.0
        for b in support:
            if a is b:
                continue
            label = b["label"].strip().casefold()
            strength = ramp(b["score"], 0.085, 0.135)
            if name and label and (name == label or label.endswith(" " + name) or name.endswith(" " + label)):
                evidence = strength * ramp(float(direction(a["id"]) @ direction(b["id"])), 0.62, 0.82)
                count += evidence
                agree = max(agree, evidence)
            elif weak and b["score"] > prior:
                center, r, _ = bounds(a)
                point, extent, _ = bounds(b)
                d = float(np.linalg.norm(center - point))
                near = ramp((r + extent - d) / max(0.0001, extent), 0.0, 0.5)
                proximity = max(proximity, near * strength * ramp(b["score"] - prior, 0.0, 0.02))
        recovered = (0.035 + lost) * revive * ramp(count, 0.9, 2.0)
        cost = 0.09 * weak * (1.0 - agree) * proximity
        if recovered or cost:
            pending.append((a, recovered, cost))
    for row, bonus, cost in pending:
        row["adjustments"].update(consensus=bonus, neighbor=-cost)
        row["score"] = max(-1.0, min(1.0, row["score"] + bonus - cost))
    if pending:
        rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0.0), r["id"]))
    return rows
