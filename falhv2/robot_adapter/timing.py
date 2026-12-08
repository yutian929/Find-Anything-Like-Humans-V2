"""Clock and alignment checks shared by the L2 ROS bridge and offline tests."""

from __future__ import annotations

from collections.abc import Iterable


def validate_rgbd_timing(
    color_ns: int, depth_ns: int, received_unix_ns: int, *,
    max_pair_skew_ns: int, max_age_ns: int, max_future_ns: int,
) -> None:
    """Require RealMan ROS headers to use the host Unix clock and be recent."""
    if color_ns <= 0 or depth_ns <= 0:
        raise ValueError("RGB-D header timestamp is missing")
    if abs(color_ns - depth_ns) > max_pair_skew_ns:
        raise ValueError("RGB-D timestamps are not aligned")
    if received_unix_ns - color_ns > max_age_ns:
        raise ValueError("RGB-D frame is stale at the L2 bridge")
    if color_ns - received_unix_ns > max_future_ns:
        raise ValueError("RGB-D timestamp is in the future; check ROS/host clocks")


def closest_odom(
    samples: Iterable[tuple[int, float, float]], frame_ns: int, *, max_skew_ns: int,
) -> tuple[int, float, float] | None:
    """Return speed stamped closest to the image, or no sample if too far away."""
    best = min(samples, key=lambda item: abs(item[0] - frame_ns), default=None)
    if best is None or abs(best[0] - frame_ns) > max_skew_ns:
        return None
    return best
