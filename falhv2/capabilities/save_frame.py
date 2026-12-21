"""Save one synchronized L2 exposure without opening the map databases."""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from falhv2.config import Falhv2Config
from falhv2.paths import resolve_path
from falhv2.robot_adapter.models import base_xy_yaw_from_transform, camera_in_base
from falhv2.robot_adapter.stream import capture_rgbd_pose


def _write_png(path: Path, image: np.ndarray) -> None:
    try:
        ok, encoded = cv2.imencode(".png", image)
    except cv2.error as exc:
        raise OSError(f"Cannot encode {path.name}: {exc}") from exc
    if not ok:
        raise OSError(f"Cannot encode {path.name}")
    path.write_bytes(encoded.tobytes())


def save_frame(config: Falhv2Config, *, output_dir: Path | None = None, frame_timeout_s: float = 5.0) -> dict:
    """Export the same exposure in lossless image and metric depth formats."""
    if (config.session or {}).get("source") == "replay":
        return {"status": "replay_unavailable", "error": "save-frame requires a live L2 session"}

    root = (output_dir.expanduser().resolve() if output_dir is not None
            else resolve_path(config.runtime["outputs_dir"]) / "frames")
    frame, meta, depth_z16 = capture_rgbd_pose(config.l2, timeout_s=frame_timeout_s)
    x, y, yaw = base_xy_yaw_from_transform(frame.T_map_base)
    pose = {"x": x, "y": y, "z": float(frame.T_map_base[2, 3]),
            "yaw_rad": yaw, "yaw_deg": math.degrees(yaw)}
    preview_max_m = 5.0
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
    preview = np.clip(frame.depth_m * (255 / preview_max_m), 0, 255).astype(np.uint8)
    preview = cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)
    preview[~valid] = 0

    # Preserve sensor timestamps, depth scale and synchronization diagnostics from L2.
    meta.update(
        robot=config.robot, clock_domain=frame.clock_domain, robot_pose=pose,
        intrinsics=frame.intrinsics.to_dict(), depth_preview_max_m=preview_max_m,
        valid_depth_pixels=int(valid.sum()),
    )
    if "T_base_camera" not in meta:
        meta["T_base_camera"] = camera_in_base(frame.T_map_base, frame.T_map_camera).tolist()

    # Publish the directory only after all files have been closed successfully.
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(frame.timestamp_ns / 1e9).strftime("%Y%m%d_%H%M%S_%f")
    with TemporaryDirectory(prefix=f".{stamp}_", dir=root) as tmp:
        stage = Path(tmp)
        destination = root / stage.name[1:]
        _write_png(stage / "rgb.png", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
        _write_png(stage / "depth.png", depth_z16)
        np.save(stage / "depth_m.npy", frame.depth_m, allow_pickle=False)
        _write_png(stage / "depth_preview.png", preview)
        (stage / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        stage.rename(destination)

    return {"status": "ok", "directory": str(destination), "frame_id": frame.frame_id,
            "timestamp_ns": frame.timestamp_ns, "map_id": frame.map_id, "robot_pose": pose,
            "valid_depth_pixels": meta["valid_depth_pixels"]}
