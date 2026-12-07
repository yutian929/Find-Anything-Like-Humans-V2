"""Entry point reserved for the new category-free object-map algorithm.

L2 supplies RGBDFrame and GridData; see contracts.py. Publish complete
ObjectMapUpdate values to ObjectMapStore or MapWriter, then pass the same update
to SnapshotMaintainer.on_frame_and_tracking for snapshot-map staleness/capture.
The old detection, segmentation, filtering and tracking pipeline was removed.
"""
from __future__ import annotations

from typing import Any


def run_daemon(cfg: dict[str, Any]) -> int:
    """Start L3 once an object-map algorithm is installed."""
    raise NotImplementedError(
        "The L3 object-map maintainer has no algorithm implementation. "
        "Implement falhv2.map_maintainer.object_map.maintainer.run_daemon "
        "using contracts.py and ObjectMapStore."
    )
