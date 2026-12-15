"""Write the versioned instance map and its numerical arrays."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..mapping.planar_motion import published_cloud


REFERENCE_SAMPLING = "quality_weighted_reservoir_v1"


def write_json(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _numpy_json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot encode {type(value).__name__} in map metadata")


def write_snapshot(output, tracker):
    """Write global instances, archived geometry, and search embeddings to the run directory."""
    output = Path(output)
    tracks = sorted((track for track in tracker.tracks.values() if track.global_id is not None),
                    key=lambda track: track.global_id)
    arrays = {}
    records = []
    for track in tracks:
        xyz_key = f"{track.key}_xyz"
        rgb_key = f"{track.key}_rgb"
        features_key = f"{track.key}_features" if len(track.features) else None
        xyz, colors = published_cloud(track)
        arrays[xyz_key] = np.asarray(xyz, dtype=np.float32)
        arrays[rgb_key] = np.asarray(colors, dtype=np.uint8)
        record = {
            "id": track.global_id, "key": track.key, "state": track.state, "label": track.label,
            "hits": track.hits, "last_seen_ns": track.last_seen_ns,
            "box": {"center": track.box.center, "size": track.box.size,
                    "yaw": track.box.yaw, "partial": track.box.partial},
            "xyz": xyz_key, "rgb": rgb_key, "features": features_key,
            "point_count": len(xyz), "feature_count": len(track.features),
            "presence": track.presence,
        }
        if getattr(track, "articulation", None) is not None and track.articulation.verified:
            record["articulation"] = track.articulation.as_dict()
        if features_key is not None:
            arrays[features_key] = np.asarray(track.features, dtype=np.float32)
            details = getattr(track, "detail_features", {})
            if details:
                detail_key = f"{track.key}_detail_features"
                arrays[detail_key] = np.stack([details[i] for i in sorted(details)]).astype(np.float32, copy=False)
                record["detail_features"] = detail_key
            confidences = getattr(track, "feature_confidences", None)
            if confidences is not None and len(confidences) == len(track.features):
                confidence_key = f"{track.key}_feature_confidences"
                arrays[confidence_key] = np.asarray(confidences, dtype=np.float32)
                record["feature_confidences"] = confidence_key
        records.append(record)
    document = {"schema_version": 1, "coordinate_frame": "map", "units": "m",
                "semantic_reference_sampling": REFERENCE_SAMPLING,
                "arrays": "instances.npz", "instances": records}
    aliases = getattr(tracker, "aliases", {})
    if aliases:
        document["aliases"] = dict(aliases)
    with TemporaryDirectory(dir=output) as temp_dir:
        temp = Path(temp_dir)
        np.savez_compressed(temp / "instances.npz", **arrays)
        payload = json.dumps(document, ensure_ascii=False, allow_nan=False, default=_numpy_json, indent=2)
        (temp / "map.json").write_text(payload + "\n", encoding="utf-8")
        (temp / "instances.npz").replace(output / "instances.npz")
        (temp / "map.json").replace(output / "map.json")
    return json.loads(payload)
