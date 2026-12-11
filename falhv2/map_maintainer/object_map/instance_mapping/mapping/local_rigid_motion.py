"""Test translation and fixed-axis rotation on measured 3-D surface patches."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PatchMotion:
    kind: str
    rotation: np.ndarray
    offset: np.ndarray
    support: float
    prior_support: float
    angle_deg: float

    def apply(self, xyz):
        return xyz @ self.rotation.T + self.offset


def _normal(points):
    center = points.mean(axis=0)
    centered = points - center
    values, directions = np.linalg.eigh(centered.T @ centered / len(points))
    if values[1] < 0.001 or values[0] > 0.075 * values[1]:
        return None
    return center, directions[:, 0]


def _hypotheses(old, new):
    offset = new.mean(axis=0) - old.mean(axis=0)
    distance = np.linalg.norm(offset)
    if 0.045 <= distance <= 1.2:
        yield "translation", np.eye(3), offset, 0.
    source, target = _normal(old), _normal(new)
    if source is None or target is None:
        return
    point_a, normal_a = source
    point_b, normal_b = target
    if normal_a @ normal_b < 0:
        normal_b = -normal_b
    cross = np.cross(normal_a, normal_b)
    sine = np.linalg.norm(cross)
    angle = np.arctan2(sine, np.dot(normal_a, normal_b))
    if angle < np.deg2rad(7):
        return
    axis = cross / sine
    pivot = np.linalg.solve(np.stack((normal_a, normal_b, axis)),
                            [normal_a @ point_a, normal_b @ point_b, axis @ (0.5 * (point_a + point_b))])
    lever_a = np.linalg.norm(np.cross(old - pivot, axis), axis=1)
    lever_b = np.linalg.norm(np.cross(new - pivot, axis), axis=1)
    # Nearly intersecting unrelated planes need support near the common axis
    # and at similar distances from it before trying to explain a rotation.
    if max(np.percentile(lever_a, 10), np.percentile(lever_b, 10)) > 0.33:
        return
    if abs(np.percentile(lever_a, 80) - np.percentile(lever_b, 80)) > 0.22:
        return
    rotation = Rotation.from_rotvec(axis * angle).as_matrix()
    yield "rotation", rotation, pivot - rotation @ pivot, float(np.rad2deg(angle))


def estimate_local_motion(old, new, *, radius=0.065):
    """Find a pose only when both directions improve over leaving the patch still."""
    if min(len(old), len(new)) < 24 or max(len(old), len(new)) > 5 * min(len(old), len(new)):
        return None
    old = old[::max(1, len(old) // 550)]
    new = new[::max(1, len(new) // 550)]
    new_tree, old_tree = cKDTree(new), cKDTree(old)

    def support(rotated, previous_tree):
        forward = new_tree.query(rotated, distance_upper_bound=radius)[0]
        reverse = previous_tree.query(new, distance_upper_bound=radius)[0]
        return float(min(np.isfinite(forward).mean(), np.isfinite(reverse).mean()))

    prior = support(old, old_tree)
    best = None
    for kind, rotation, offset, angle in _hypotheses(old, new):
        transformed = old @ rotation.T + offset
        score = support(transformed, cKDTree(transformed))
        if score >= 0.60 and score - prior >= 0.20 and (best is None or score > best.support):
            best = PatchMotion(kind, rotation, offset, score, prior, angle)
    return best


def patches(points, voxel_m, *, maximum=5):
    """Group neighboring voxels into measurable patches, without class labels."""
    if len(points) < 24:
        return []
    pairs = cKDTree(points).query_pairs(2.65 * voxel_m, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points))).tocsr()
    count, ids = connected_components(graph, directed=False)
    sizes = np.bincount(ids, minlength=count)
    groups = [np.flatnonzero(ids == index) for index in np.argsort(sizes)[::-1][:maximum]
              if sizes[index] >= 24]
    return groups


def match_patches(removed, added, voxel_m):
    """Leave ambiguous or unsupported correspondences for measured replacement."""
    source = patches(removed, voxel_m)
    target = patches(added, voxel_m)
    proposals = []
    for old_idx in source:
        old = removed[old_idx]
        center = old.mean(axis=0)
        for new_idx in target:
            new = added[new_idx]
            if np.linalg.norm(center - new.mean(axis=0)) > 1.45:
                continue
            motion = estimate_local_motion(old, new)
            if motion is not None:
                proposals.append((old_idx, new_idx, motion))
    matches = []
    for old_idx, new_idx, motion in proposals:
        competing = (other.support for a, b, other in proposals if other is not motion
                     and (a is old_idx or b is new_idx))
        if all(score < motion.support - 0.08 for score in competing):
            matches.append((old_idx, new_idx, motion))
    return matches
