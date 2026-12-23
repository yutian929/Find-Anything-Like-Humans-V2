"""Encode confirmed tracker state without serializing spatial indexes or Python objects."""

from collections import Counter
import json
from math import prod

import numpy as np

from ..models import Box, Observation
from ..mapping.planar_motion import DepthReference, FaceMotion
from ..mapping.presence import ThinReference, _Patch
from ..mapping.support import SupportFootprint
from ..mapping.tracker import Track, _Surface, _View, _normalized


_ARRAY_MAGIC = b"IMA\x01"


def encode_arrays(arrays):
    """Store numeric arrays together with one compact directory of shapes and dtypes."""
    directory = [(name, array.dtype.str, array.shape) for name, array in arrays.items()]
    header = json.dumps(directory, separators=(",", ":")).encode("ascii")
    return b"".join((_ARRAY_MAGIC, len(header).to_bytes(4, "little"), header,
                     *(array.tobytes() for array in arrays.values())))


def decode_arrays(blob):
    if not blob.startswith(_ARRAY_MAGIC):
        raise ValueError("Unsupported map checkpoint array format")

    start = len(_ARRAY_MAGIC) + 4
    offset = start + int.from_bytes(blob[len(_ARRAY_MAGIC):start], "little")
    arrays = {}
    for name, dtype, shape in json.loads(blob[start:offset]):
        dtype = np.dtype(dtype)
        count = prod(shape)
        array = np.frombuffer(blob, dtype=dtype, count=count, offset=offset).reshape(shape)
        # Packed offsets are arbitrary. Arrow's zero-copy FFI requires natural alignment.
        arrays[name] = array if array.flags.aligned else array.copy()
        offset += count * dtype.itemsize
    if offset != len(blob):
        raise ValueError("Invalid map checkpoint array payload length")
    return arrays


def box_record(box):
    if box is None:
        return None
    return dict(center=box.center.tolist(), size=box.size.tolist(), yaw=float(box.yaw), partial=bool(box.partial))


def _box(record):
    if record is None:
        return None
    return Box(np.asarray(record["center"]), np.asarray(record["size"]), record["yaw"], record["partial"])


def track_record(track):
    """Small mutable state, safe to hand to a background writer."""
    return {
        "box": box_record(track.box), "anchor": box_record(track.anchor),
        "face_motion": track.articulation.checkpoint() if track.articulation is not None else None,
        "state": track.state, "presence": dict(track.presence), "labels": list(track.labels.items()),
        "hits": track.hits, "first_seen_ns": track.first_seen_ns, "last_seen_ns": track.last_seen_ns,
        "geometry_revision": track.geometry_revision, "reference_revision": track.reference_revision,
        "last_fusion_ns": track.last_fusion_ns, "last_box_refit_ns": track.last_box_refit_ns,
        "box_fitted_revision": track.box_fitted_revision, "combined_span": track.combined_span,
        "settling_geometry": track.settling_geometry,
        "last_motion_ns": track.last_motion_ns,
        "box_review_reason": track.box_review_reason,
    }


def track_arrays(track):
    """Copy bounded geometry and embeddings for a track that gained evidence."""
    view = track.last_view
    arrays = {
        "xyz": track.xyz, "rgb": track.colors, "measured": track.surface.measured,
        "last_xyz": view.surface.xyz, "last_rgb": view.surface.colors, "last_measured": view.surface.measured,
        "last_center": view.observation.box.center, "last_size": view.observation.box.size,
        "last_yaw": view.observation.box.yaw, "last_partial": view.observation.box.partial,
        "observer": view.observer,
    }
    if view.forward is not None:
        arrays['observer_forward'] = view.forward
    motion = track.articulation
    if motion is not None and motion.side:
        if motion.angle and motion.interior is not None:
            arrays['interior_xyz'], arrays['interior_rgb'] = motion.interior
        if motion.point_surface is track.surface and motion.moving_points is not None:
            arrays["face_points"] = motion.moving_points
        ref = motion.reference
        if ref is not None:
            arrays.update(face_depth=ref.raw_depth, face_K=ref.K, face_pose=ref.T_map_camera,
                          face_stamp_ns=ref.stamp_ns)
    if view.feature is not None:
        arrays["last_feature"] = view.feature
    if track.support is not None:
        arrays.update(support_height=track.support.height, support_bounds=track.support.bounds,
                      support_color=track.support.color)
    if track.foreshortened_axis is not None:
        arrays["foreshortened_axis"] = track.foreshortened_axis
    if track.features:
        arrays.update(features=np.stack(track.features), feature_priorities=track.feature_priorities,
                      feature_confidences=track.feature_confidences, feature_sum=track.feature_sum)
        if track.reference_views:
            arrays["reference_views"] = np.asarray(track.reference_views, dtype=np.float64)
    if track.detail_features:
        slots = sorted(track.detail_features)
        arrays.update(detail_slots=slots, detail_features=np.stack([track.detail_features[i] for i in slots]))
    if track.thin_reference is not None:
        patch = track.thin_reference.patch
        arrays.update(thin_xyz=patch.xyz, thin_rgb=patch.rgb, thin_center=patch.center, thin_sizes=patch.sizes,
                      thin_origin=patch.camera_origin, thin_forward=patch.camera_forward,
                      thin_stamp=patch.stamp_ns, thin_partial=patch.partial, thin_stable=track.thin_reference.stable)
    return {key: np.array(value, copy=True) for key, value in arrays.items()}


def restore_track(local_id, global_id, record, arrays):
    box, anchor = _box(record["box"]), _box(record["anchor"])
    surface = _Surface(arrays["xyz"], arrays["rgb"], arrays["measured"])
    previous = _Surface(arrays["last_xyz"], arrays["last_rgb"], arrays["last_measured"])
    previous_box = Box(arrays["last_center"], arrays["last_size"], float(arrays["last_yaw"]),
                       bool(arrays["last_partial"]))
    # The previous view is used for its box, sampled surface and appearance.
    # Pixel masks belong to a single camera frame and are acquired again.
    label = record["labels"][0][0] if record["labels"] else ""
    observation = Observation(0, label, 0.0, previous_box, previous.xyz, previous.colors,
                              np.empty(0, dtype=int), (0, 0, 0, 0))
    view = _View(observation, previous, np.empty(0, dtype=bool), arrays.get("last_feature"),
                 arrays["observer"], arrays.get('observer_forward'))
    fields = dict(record)
    del fields["box"]
    del fields["anchor"]
    fields["labels"] = Counter(dict(fields["labels"]))
    face = fields.pop("face_motion", None)
    # A historical experimental writer persisted a classified part without
    # its reference depth. Retain its instance cloud and relearn the pivot.
    fields.pop("articulation", None)
    track = Track(articulation=FaceMotion.restore(face) if face else None, local_track_id=local_id, global_id=global_id, box=box, anchor=anchor, surface=surface,
                  last_view=view, resume_pending=record["state"] != "absent", **fields)
    if track.articulation is not None:
        if 'interior_xyz' in arrays and 'interior_rgb' in arrays:
            track.articulation.interior = arrays['interior_xyz'], arrays['interior_rgb']
        if "face_depth" in arrays:
            track.articulation.reference = DepthReference(arrays["face_depth"], arrays["face_K"],
                                                         arrays["face_pose"], int(arrays["face_stamp_ns"]))
        if "face_points" in arrays:
            track.articulation.point_surface = track.surface
            track.articulation.moving_points = arrays["face_points"]
    if "support_height" in arrays:
        track.support = SupportFootprint(float(arrays["support_height"]), arrays["support_bounds"],
                                        arrays["support_color"])
    track.foreshortened_axis = arrays.get("foreshortened_axis")
    if "features" in arrays:
        track.features = list(arrays["features"])
        track.feature_priorities = arrays["feature_priorities"].tolist()
        if "reference_views" in arrays:
            track.reference_views = [tuple(row) for row in arrays["reference_views"].tolist()]
        track.feature_confidences = arrays["feature_confidences"].tolist()
        track.feature_sum = arrays["feature_sum"].copy()
        track.semantic_feature = _normalized(track.feature_sum)
    if "detail_slots" in arrays:
        track.detail_features = dict(zip(arrays["detail_slots"].tolist(), arrays["detail_features"], strict=True))
    if "thin_xyz" in arrays:
        patch = _Patch(arrays["thin_xyz"], arrays["thin_rgb"], arrays["thin_center"], arrays["thin_sizes"],
                       arrays["thin_origin"], arrays["thin_forward"], int(arrays["thin_stamp"]),
                       bool(arrays["thin_partial"]))
        track.thin_reference = ThinReference(patch, bool(arrays["thin_stable"]))
    return track
