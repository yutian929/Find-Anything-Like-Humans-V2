"""Read-only projection of L2 telemetry and the two persistent maps for a UI."""
from __future__ import annotations

from datetime import datetime, timezone

from falhv2.capabilities.registry import CapabilityRegistry
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config as load_instance_config
from falhv2.map_maintainer.object_map.instance_mapping.storage.read_view import read_live_points


class WorldView:
    def __init__(self, config_path):
        self.registry = CapabilityRegistry(config_path)
        root = self.registry.system_config
        instance_name = root.l3["map_maintainer"].get("object_algorithm_config", "instance_mapping.yaml")
        instance_path = root.path.parent / instance_name
        instance_config = load_instance_config(instance_path, models_dir=root.runtime.get("models_dir"))
        self.point_database_root = instance_config.map_database.output_root
        self.point_database_resume = instance_config.map_database.resume

    def read_cloud(self) -> dict:
        return read_live_points(self.point_database_root, resume=self.point_database_resume)

    def read_pose(self) -> dict:
        return self.registry.get_robot_pose()

    def read_config(self) -> dict:
        dashboard = self.registry.system_config.dashboard
        return {"refresh_intervals_s": {
            key: dashboard[key] for key in ("map_refresh_s", "cloud_refresh_s", "pose_refresh_s")
        }}

    def read(self) -> dict:
        reg = self.registry
        errors = {}
        try:
            grid = reg.robot_client.get_occupancy_grid()
        except Exception as exc:
            grid = None
            errors["grid"] = str(exc)
        try:
            pose = reg.get_robot_pose()
        except Exception as exc:
            pose = None
            errors["pose"] = str(exc)
        objects = reg.objects.read_boxes()
        views = reg.snapshots.list_anchor_views()
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "grid": grid,
            "pose": pose,
            "objects": objects,
            "anchors": views,
            "errors": errors,
        }
