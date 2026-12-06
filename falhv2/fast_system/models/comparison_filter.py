"""Share depth analysis and centre support between the two filtering branches."""
from dataclasses import dataclass
import time
import numpy as np

from .depth_edge_filter import DFKIDepthEdgeFilter, DepthEdgeFilterResult
from .structure_filter import StructureAwareDepthFilter
from .rgb_edge_extension import RGBEdgeExtension
from .rgb_edge_extension_fast import FastRGBEdgeExtension


@dataclass(frozen=True)
class ComparisonFilterResult:
    depth_only: DepthEdgeFilterResult
    assisted: DepthEdgeFilterResult
    seed_count: int
    extended_count: int
    extra_removed_count: int
    rgb_extension_ms: float
    depth_edges: np.ndarray
    seed_edges: np.ndarray
    extended_edges: np.ndarray
    unused_rgb_edges: np.ndarray
    ambiguous_edges: np.ndarray


class ComparisonDepthFilter:
    def __init__(self, depth_cfg, structure_cfg, rgb_cfg):
        self.structure = StructureAwareDepthFilter(depth_cfg, structure_cfg) if structure_cfg.get('enabled', False) else None
        self.dfki = self.structure.dfki if self.structure else DFKIDepthEdgeFilter(depth_cfg)
        algorithm = rgb_cfg.get('algorithm', 'legacy')
        if algorithm not in ('legacy', 'fast'):
            raise ValueError('rgb_edge_extension.algorithm must be legacy or fast')
        self.rgb = (FastRGBEdgeExtension(rgb_cfg) if algorithm == 'fast' else RGBEdgeExtension(rgb_cfg))

    def warmup(self, height, width):
        """Initialize CPU kernels/graph traversal before live frame timing."""
        depth = np.ones((height, width), np.float32)
        rgb = np.zeros((height, width, 3), np.uint8)
        depth[:, width//2:] = 3.
        rgb[:, width//2:] = 255
        self.filter(depth, rgb)

    def filter_timed(self, refined, rgb):
        """Time actual CPU work, excluding executor queue/join latency."""
        started = time.perf_counter()
        result = self.filter(refined, rgb)
        return result, (time.perf_counter() - started) * 1000.0

    def filter(self, refined, rgb):
        analysis = self.dfki.analyze(refined)
        protection = self.structure.protection(analysis) if self.structure else None

        def apply(candidates):
            return (self.structure.apply(analysis, candidates, *protection)
                    if self.structure else self.dfki.apply(analysis, candidates))

        baseline = apply(self.dfki.candidates(analysis))
        t = time.perf_counter()
        extension = self.rgb.extend(rgb, analysis)
        rgb_ms = (time.perf_counter()-t)*1000
        assisted = (apply(self.dfki.candidates(analysis, extension.edges))
                    if extension.extended_count else baseline)
        return ComparisonFilterResult(
            depth_only=baseline, assisted=assisted,
            seed_count=extension.seed_count, extended_count=extension.extended_count,
            extra_removed_count=assisted.removed_count-baseline.removed_count,
            rgb_extension_ms=rgb_ms,
            depth_edges=analysis.edges, seed_edges=extension.seeds,
            extended_edges=extension.edges & ~extension.seeds,
            unused_rgb_edges=extension.unused, ambiguous_edges=extension.ambiguous,
        )
