"""Recover lost unknown cells in a verified RealMan trinary map, inside L2 only."""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml


# Nav2 uses (255 - gray) / 255 for non-negated PGMs. Gray 205 is
# unknown in RealMan maps, but a free threshold of 0.25 loses that class.
_UNKNOWN_GRAY = 205
_FREE_LIMIT = 0.196


def _version(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=1)
def _decode(path: Path, version: tuple[int, ...], free: float, occupied: float):
    """Return both interpretations in ROS order, cached only for this file version."""
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.ndim != 2 or pixels.dtype != np.uint8:
        raise ValueError("expected an 8-bit grayscale PGM")
    if version != _version(path):
        raise ValueError("PGM changed while reading")
    if not np.any(pixels == _UNKNOWN_GRAY):
        return None
    # Row zero in the image is the last row in the unrotated ROS grid.
    probability = (255.0 - np.arange(256)) / 255.0
    lut = np.where(probability > occupied, 100, np.where(probability < free, 0, -1)).astype(np.int8)
    original = lut[pixels[::-1]]
    lut[(lut == 0) & (probability >= _FREE_LIMIT)] = -1
    restored = lut[pixels[::-1]]
    restored.setflags(write=False)
    return original, restored, int(np.count_nonzero(original != restored))


class StaticGrid:
    """Read the active map on each ROS update, including periodic GetMap replies."""

    def __init__(self, manifest: str, logger):
        self.manifest = Path(manifest).expanduser()
        self.logger = logger
        self._last_message = None

    def _report(self, message: str, *, warning: bool = False):
        if message != self._last_message:
            (self.logger.warning if warning else self.logger.info)(message)
            self._last_message = message

    def _current_yaml(self) -> Path | None:
        root = self.manifest.parent
        state_path = root / "runtime_pose_state.yaml"
        state = yaml.safe_load(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if not isinstance(state, dict):
            raise ValueError("invalid runtime pose state")
        if state.get("mode", "LocalizationAndNavigation") != "LocalizationAndNavigation":
            return None  # Live SLAM owns the grid during mapping.
        manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
        current = [m for m in manifest["maps"] if m["is_current"] is True]
        if len(current) != 1:
            raise ValueError("expected one current map")
        entry = current[0]
        if state.get("current_map_id") and state["current_map_id"] != entry.get("map_id"):
            raise ValueError("map switch in progress")
        return root / entry["map_yaml"]

    def restore(self, data, info, yaw: float):
        """Only change free to unknown. Never infer a mask from occupancy statistics."""
        try:
            path = self._current_yaml()
            if path is None:
                self._report("Live mapping, using ROS occupancy directly")
                return data
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict):
                raise ValueError("invalid map YAML")
            image = path.parent / cfg["image"]
            if (cfg.get("mode", "trinary") != "trinary" or cfg.get("negate", 0) != 0
                    or image.suffix.lower() != ".pgm"):
                self._report(f"Using ROS occupancy for {path.name} (not a standard trinary PGM)")
                return data
            free, occupied = float(cfg["free_thresh"]), float(cfg["occupied_thresh"])
            if not 0 <= free < occupied <= 1:
                raise ValueError("invalid map thresholds")
            if free <= (255 - _UNKNOWN_GRAY) / 255:
                self._report(f"Using ROS occupancy for {path.name} (free_thresh={free})")
                return data
            x, y, theta = map(float, cfg["origin"])
            pos = info.origin.position
            if not (math.isclose(float(cfg["resolution"]), info.resolution, rel_tol=1e-6)
                    and math.isclose(x, pos.x, abs_tol=1e-6) and math.isclose(y, pos.y, abs_tol=1e-6)
                    and abs(math.remainder(theta - yaw, math.tau)) < 1e-6):
                raise ValueError("ROS and PGM geometry differ")
            decoded = _decode(image, _version(image), free, occupied)
            if decoded is None:
                self._report(f"Using ROS occupancy for {path.name} (no gray 205)")
                return data
            original, restored, count = decoded
            raw = np.asarray(data).reshape(info.height, info.width)
            if not np.array_equal(raw, original):
                if np.array_equal(raw, restored):
                    self._report(f"ROS occupancy already preserves unknowns for {path.name}")
                    return data
                raise ValueError("ROS occupancy does not match active PGM")
            self._report(f"Restored {count} unknown cells from {path.name} in L2")
            return restored
        except (OSError, KeyError, TypeError, ValueError, OverflowError, yaml.YAMLError, cv2.error) as exc:
            self._report(f"Static grid check skipped, using ROS occupancy: {exc}", warning=True)
            return data
