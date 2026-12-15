"""Verify a vacated rigid body when its newly observed pose hides part of the old one."""

import numpy as np

from .observed_geometry import _different_surface_color, _mutual_overlap
from .shape import covers_extent


def _broad_face_cleared(points, far, available, noise, *, confirmed_translation=False):
    """Fit the face seen through by the sensor and check its entire visible footprint."""
    cleared = points[far]
    if len(cleared) < 24:
        return None
    center = np.median(cleared, axis=0)
    for _ in range(3):
        centered = cleared - center
        _, axes = np.linalg.eigh(centered.T @ centered / len(centered))
        signed = (points[far] - center) @ axes[:, 0]
        cleared = points[far][np.abs(signed - np.median(signed)) <= noise]
        if len(cleared) < 24:
            return None
        center = np.median(cleared, axis=0)
    face = np.abs((points - center) @ axes[:, 0]) <= noise
    passed = face & far
    # A repeated landing can cover some of the original body. Still demand a broad,
    # mostly vacated face and independent measurements at the destination.
    fraction = .25 if confirmed_translation else .28
    if passed.sum() < max(24, .75 * far.sum(), .80 * (face & available).sum(), fraction * available.sum()):
        return None
    tangents = (points - center) @ axes[:, 1:]
    occupied = np.quantile(tangents[face], (.05, .95), axis=0)
    through = np.quantile(tangents[passed], (.05, .95), axis=0)
    size = occupied[1] - occupied[0]
    if np.min(size) < 4 * noise or np.any((through[1] - through[0]) < .70 * size):
        return None
    return face


def relocated_surface_clearance(track, projected, frame, arrivals, available, far, near, delta, config):
    if track.box.partial or frame.rgb is None or not arrivals:
        return None
    count = np.count_nonzero(available)
    if count < 36 or np.count_nonzero(far) < max(24, .25 * count) or np.count_nonzero(near) < .12 * count:
        return None
    size = np.sort(track.box.size)
    for new in arrivals:
        if not 0 < new.first_seen_ns - track.last_seen_ns <= int(config.candidate_timeout_s * 1e9):
            continue
        if new.surface.measured_count < config.min_depth_samples:
            continue
        offset = new.box.center - track.box.center
        distance = np.linalg.norm(offset)
        new_size = np.sort(new.box.size)
        if (not .30 * track.box.diagonal <= distance <= 1.6 * track.box.diagonal
                or np.min(np.minimum(size, new_size) / np.maximum(size, new_size)) < .75):
            continue
        covers = new.last_view.cell_support[projected.cells]
        if np.count_nonzero(near & covers) < .55 * np.count_nonzero(near):
            continue
        if (_different_surface_color(track.surface, new.surface)
                or not covers_extent(track.box, new.surface.measured_xyz - offset, .75)
                or not covers_extent(new.box, track.surface.measured_xyz + offset, .75)):
            continue
        overlap = _mutual_overlap(track.surface, new.surface, .055, offset, measured=True)
        if overlap < .78:
            continue
        repeated = (config.fast_clearance and overlap >= .84 and track.negative_hits > 0
                    and track.presence.get("destination") == new.key)
        face = _broad_face_cleared(track.xyz[projected.rows], far, available, .040,
                                   confirmed_translation=repeated)
        if face is None:
            continue
        # Reject a component still visible outside the foreground. Near a floor
        # or wall, depth can agree even after removal, so compare surface color.
        outside = available & ~covers & ~face
        agreeing = outside & (np.abs(delta) < .025 + .005 * projected.depth)
        rows = np.flatnonzero(agreeing)
        colors = frame.rgb.reshape(-1, 3)[projected.pixels[rows]].astype(np.int16)
        old = track.colors[projected.rows[rows]].astype(np.int16)
        retained = np.count_nonzero(np.max(np.abs(colors - old), axis=1) <= 32)
        if retained >= max(8, .08 * outside.sum()):
            continue
        return dict(evidence="translated_body_cleared", destination=new.key,
                    moved_m=round(float(distance), 3), surface_overlap=round(float(overlap), 3),
                    face_clear=int(np.count_nonzero(far & face)), retained_samples=int(retained))
    return None
