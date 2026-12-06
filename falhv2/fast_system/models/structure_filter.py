"""Fast local depth rejection with plane and thin centre-support protection.

No long-range transition search or radial curtain rejection: steepness alone
cannot distinguish a real grazing plane from an interpolated sheet. Surviving
samples retain their original depth. No Raw guidance, smoothing or hole fill.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .depth_edge_filter import DFKIDepthEdgeFilter, DepthEdgeFilterResult


def shifted(image, dy, dx):
    h, w = image.shape
    output = np.zeros_like(image)
    y0, y1 = max(0, -dy), min(h, h-dy)
    x0, x1 = max(0, -dx), min(w, w-dx)
    if y1 > y0 and x1 > x0:
        output[y0:y1, x0:x1] = image[y0+dy:y1+dy, x0+dx:x1+dx]
    return output


@dataclass(frozen=True)
class StructureResult(DepthEdgeFilterResult):
    protected_count: int
    centerline_count: int
    plane_protected_count: int


class StructureAwareDepthFilter:
    def __init__(self, dfki_cfg, cfg):
        self.dfki = DFKIDepthEdgeFilter(dfki_cfg)
        self.center_enabled = bool(cfg.get('centerline_enabled', True))
        self.plane_enabled = bool(cfg.get('plane_protection_enabled', True))
        self.jump = float(cfg.get('min_jump_m', .20))
        self.continuity = float(cfg.get('centerline_continuity_m', .03))
        self.plane_tolerance = float(cfg.get('plane_residual_m', .005))
        for value in (self.jump, self.continuity, self.plane_tolerance):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('structure_filter distances must be finite and positive')

    def centerline(self, depth):
        """Local depth ridges, reduced to their central support samples.

Four fixed orientations, no width/radius sweep. Keep transverse minima
with farther background at +/-4 pixels and longitudinal agreement at +/-1.
Discard fragments shorter than five candidate pixels. A distance transform
then retains only ridge-centre maxima (an even-width plateau may have two
central samples), rather than preserving its complete foreground strip.
        """
        height, width = depth.shape
        padded = np.pad(depth, 4, mode='constant')

        def neighbour(dy, dx):
            return padded[4+dy:4+dy+height, 4+dx:4+dx+width]

        ridge = np.zeros(depth.shape, bool)
        farther_than_ridge = depth + self.jump
        positive = depth > 0
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a, b = neighbour(-dy, -dx), neighbour(dy, dx)
            minimum = (depth <= a) & (depth <= b)
            far_a, far_b = neighbour(-4*dy, -4*dx), neighbour(4*dy, 4*dx)
            # Longitudinal support is only relevant at transverse ridges.
            # Real frames have few such pixels; avoid four full-image float
            # differences per direction while retaining the exact conditions.
            candidate = minimum & (far_a > farther_than_ridge) & (far_b > farther_than_ridge) & positive
            ys, xs = np.divmod(np.flatnonzero(candidate), width)
            along_a = padded[4+ys+dx, 4+xs-dy]
            along_b = padded[4+ys-dx, 4+xs+dy]
            center = depth[ys, xs]
            supported = ((along_a > 0) & (along_b > 0)
                         & (np.abs(along_a-center) < self.continuity)
                         & (np.abs(along_b-center) < self.continuity))
            ridge[ys[supported], xs[supported]] = True
        # Empty support cannot gain components or distance-transform peaks.
        # Return the owned Boolean image already allocated above.
        if ridge.size and not ridge.any():
            return ridge
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ridge.astype(np.uint8), connectivity=8)
        keep = np.zeros(count, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 5
        mask = keep[labels].astype(np.uint8)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        peaks = cv2.dilate(distance, np.ones((3, 3), np.uint8))
        return (mask > 0) & (distance >= peaks)

    def plane_support(self, depth):
        """A perspective plane has locally affine inverse axial depth.

Check independent second differences, including the mixed derivative, rather
than one Laplacian that could cancel curvature. Convert inverse-depth errors
approximately back to metres at the centre. Require a fully valid 3x3 patch;
this does not bridge an occlusion or supply missing depths.
        """
        inverse = np.divide(1., depth, out=np.zeros_like(depth), where=depth > 0)
        kernels = (
            np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32),
            np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], np.float32),
            np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], np.float32)/4,
        )
        residual = np.zeros_like(depth)
        for kernel in kernels:
            residual = np.maximum(residual, np.abs(cv2.filter2D(inverse, -1, kernel)))
        full = cv2.erode((depth > 0).astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        return full & (residual * depth * depth < self.plane_tolerance)

    def protection(self, analysis):
        depth = analysis.working
        centers = self.centerline(depth) if self.center_enabled else np.zeros(depth.shape, bool)
        planes = self.plane_support(depth) if self.plane_enabled else np.zeros(depth.shape, bool)
        return centers, planes

    def apply(self, analysis, candidates, centers, planes):
        proposals = candidates & analysis.unsupported
        base = self.dfki.apply(analysis, candidates, centers | planes)
        return StructureResult(
            depth_m=base.depth_m, candidate_count=base.candidate_count,
            removed_count=base.removed_count, valid_ratio_before=base.valid_ratio_before,
            valid_ratio_after=base.valid_ratio_after,
            protected_count=int(np.count_nonzero(proposals & (centers | planes))),
            centerline_count=int(np.count_nonzero(centers)),
            plane_protected_count=int(np.count_nonzero(proposals & planes & ~centers)),
        )

    def filter(self, refined, K=None):
        analysis = self.dfki.analyze(refined)
        return self.apply(analysis, self.dfki.candidates(analysis), *self.protection(analysis))
