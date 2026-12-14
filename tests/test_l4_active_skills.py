"""Unit tests for L4 active observation, en-route waypoints, viewpoint selection, and raw vision."""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from falhv2.capabilities.instant_search import search_frame
from falhv2.capabilities.registry import CapabilityRegistry, OPENAI_TOOL_SCHEMAS
from falhv2.paths import SOURCE_ROOT
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.client import RobotAdapterClient
from falhv2.robot_adapter.ipc_server import _dispatch as dispatch_ipc
from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    CameraMount,
    GridData,
    RGBDFrame,
    build_planner_camera_config,
    pose_2d_to_matrix,
)


def _make_box(oid: int, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict:
    return {
        "id": oid,
        "corners_map": [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
    }


def _open_room_grid(width_cells: int = 40, height_cells: int = 30, res: float = 0.2) -> GridData:
    data = [0] * (width_cells * height_cells)
    return GridData.from_ros_occupancy_grid(
        data=data,
        width=width_cells,
        height=height_cells,
        resolution=res,
        origin_x=0.0,
        origin_y=0.0,
        map_id="mock",
    )


class _FakeValenClient:
    model = "fake-valen"

    def __init__(self, *, hit: bool = False):
        self.hit = hit

    def inspect(self, _image, _query):
        return {
            "present": 0.9 if self.hit else 0.1,
            "bbox_confidence": 0.9 if self.hit else 0.1,
            "visibility": 0.9,
            "bbox": [0.4, 0.4, 0.6, 0.6],
        }

    def verify(self, _crop, _query):
        return "match" if self.hit else "no_match"

    def inspect_batch(self, images, query):
        return [self.inspect(img, query) for img in images]

    def verify_batch(self, crops, query):
        return [self.verify(c, query) for c in crops]


class L4ActiveSkillsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root_dir = Path(self.tmp.name)
        self.configs = self.root_dir / "configs"
        shutil.copytree(SOURCE_ROOT / "configs", self.configs)
        self.cfg_path = self.configs / "falhv2.yaml"

    def _make_registry(self, adapter: MockRobotAdapter) -> CapabilityRegistry:
        env = {"FALHV2_HOME": str(self.root_dir), "FALHV2_SESSION": ""}
        with patch.dict("os.environ", env):
            reg = CapabilityRegistry(self.cfg_path)
        reg.robot_client = adapter
        return reg

    def test_tool_schemas_expose_all_14_agent_tools(self):
        names = {item["function"]["name"] for item in OPENAI_TOOL_SCHEMAS}
        expected = {
            "get_world_status",
            "get_robot_pose",
            "valen_search",
            "instant_search",
            "vector_query",
            "plan_anchors",
            "list_anchors",
            "plan_waypoints",
            "select_viewpoint",
            "navigate_to",
            "move_step",
            "capture_live_view",
            "read_snapshot_view",
            "localize_box_3d",
        }
        self.assertEqual(names, expected)

    def test_move_step_over_ipc_and_obstacle_guard(self):
        import msgpack
        from falhv2.robot_adapter.base import PROTOCOL_VERSION

        # 20x20 grid (4m x 4m at 0.2m res), wall column at x >= 2.2m (col >= 11)
        w, h = 20, 20
        data = [100 if (col >= 11) else 0 for _row in range(h) for col in range(w)]
        grid = GridData.from_ros_occupancy_grid(data, w, h, 0.2, 0.0, 0.0, map_id="mock")
        adapter = MockRobotAdapter({
            "grid": asdict(grid),
            "pose": {"x": 1.4, "y": 2.0, "yaw_rad": 0.0},
        })
        # Verify IPC server dispatch allows move_relative over wire format
        ipc_resp = dispatch_ipc(
            adapter,
            msgpack.packb(
                {"version": PROTOCOL_VERSION, "method": "move_relative", "params": {"dyaw_rad": math.radians(30.0)}},
                use_bin_type=True,
            ),
        )
        self.assertTrue(ipc_resp["ok"], ipc_resp)
        self.assertAlmostEqual(ipc_resp["result"]["target_pose"]["yaw_rad"], math.radians(30.0), places=4)

        reg = self._make_registry(adapter)
        # Turn right 30 deg back to 0 yaw, then try stepping 0.75m forward into the wall at x=2.2m
        turn_res = reg.dispatch_tool("move_step", {"action": "turn_right", "amount": 30.0, "capture_after": False})
        self.assertEqual(turn_res["status"], "succeeded")
        blocked = reg.move_step("forward", amount=0.75, capture_after=False)
        self.assertEqual(blocked["status"], "blocked_by_obstacle")
        self.assertAlmostEqual(reg.get_robot_pose()["x"], 1.4, places=4)

        # Small backward step into open space succeeds
        back_res = reg.move_step("backward", amount=0.30, capture_after=False)
        self.assertEqual(back_res["status"], "succeeded")
        self.assertAlmostEqual(reg.get_robot_pose()["x"], 1.1, places=4)

    def test_plan_waypoints_inserts_corridor_anchors_in_order(self):
        grid = _open_room_grid(40, 25, 0.2)  # 8m x 5m open room
        adapter = MockRobotAdapter({
            "grid": asdict(grid),
            "pose": {"x": 1.0, "y": 2.5, "yaw_rad": 0.0},
        })
        reg = self._make_registry(adapter)
        reg.snapshots.ensure_initialized(map_id="mock")

        # Publish a synthetic anchor plan with 3 corridor anchors and 1 far off-corridor anchor
        plan_payload = {
            "map_sha256": "m1",
            "grid_sha256": grid.content_sha256,
            "camera_sha256": "c1",
            "robot_sha256": "r1",
            "camera_config": adapter.get_camera_calibration(),
            "source_objects": [],
            "anchors": [
                {"station_index": 0, "region_id": 1, "position": [2.5, 2.6], "observations": [{"yaw_index": 0, "yaw_rad": 1.57, "object_ids": []}]},
                {"station_index": 1, "region_id": 1, "position": [4.5, 2.4], "observations": [{"yaw_index": 0, "yaw_rad": -1.57, "object_ids": []}]},
                {"station_index": 2, "region_id": 1, "position": [3.5, 4.3], "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": []}]},
                {"station_index": 3, "region_id": 1, "position": [6.5, 2.5], "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": []}]},
            ],
        }
        reg.snapshots.publish_anchor_plan(plan_payload, grid_revision_used=1, object_revision_used=1, map_id="mock")

        wp = reg.plan_waypoints(station_index=3, yaw_index=0, corridor_radius_m=0.6, max_waypoints=3)
        self.assertEqual(wp["status"], "ok")
        enroute_stations = [item["station_index"] for item in wp["enroute_waypoints"]]
        # Stations 0 (x=2.5, y=2.6) and 1 (x=4.5, y=2.4) lie along y=2.5 corridor; station 2 (y=4.3) is excluded
        self.assertEqual(enroute_stations, [0, 1])
        self.assertEqual(wp["route"][-1]["station_index"], 3)
        self.assertEqual(wp["route"][-1]["role"], "primary_target")

    def test_select_viewpoint_avoids_occluder_and_navigates_to_object(self):
        grid = _open_room_grid(35, 35, 0.2)  # 7m x 7m open room
        camera = build_planner_camera_config(
            CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0),
            CameraMount((0.0, 0.0, 1.0), pitch_deg=0.0),
        )
        adapter = MockRobotAdapter({
            "grid": asdict(grid),
            "pose": {"x": 1.5, "y": 3.5, "yaw_rad": 0.0},
            "camera_calibration": camera,
        })
        reg = self._make_registry(adapter)
        # Object 10 (milk bottle) at x=3.5, y=3.5, z=[0.85, 1.15]
        # Object 20 (tall box occluder) directly between robot (1.5, 3.5) and target at x=[2.6, 3.1], y=[3.1, 3.9], z=[0.5, 1.4]
        reg.objects.replace_boxes(
            {
                "frame_id": 1,
                "timestamp_ns": 100,
                "boxes": [
                    _make_box(10, 3.4, 3.6, 3.4, 3.6, 0.85, 1.15),
                    _make_box(20, 2.6, 3.1, 3.1, 3.9, 0.50, 1.40),
                ],
            },
            map_id="mock",
        )
        vp = reg.select_viewpoint(object_id=10, top_k=3)
        self.assertEqual(vp["status"], "ok")
        rec = vp["recommended"]
        self.assertIsNotNone(rec)
        self.assertTrue(rec["qualified"])
        # The selected viewpoint must NOT stay at (1.5, 3.5) behind the occluder!
        self.assertGreater(math.hypot(rec["x"] - 1.5, rec["y"] - 3.5), 0.3)

        nav = reg.navigate_to(object_id=10)
        self.assertEqual(nav["status"], "succeeded")
        self.assertAlmostEqual(reg.get_robot_pose()["x"], rec["x"], places=3)
        self.assertAlmostEqual(reg.get_robot_pose()["y"], rec["y"], places=3)

    def test_raw_vision_capture_localize_3d_and_depth_diagnosis(self):
        stream_ep = f"ipc://{self.root_dir}/live_stream.ipc"
        camera = build_planner_camera_config(
            CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0),
            CameraMount((0.0, 0.0, 1.0), pitch_deg=0.0),
        )
        adapter = MockRobotAdapter({
            "pose": {"x": 1.0, "y": 1.0, "yaw_rad": 0.0},
            "camera_calibration": camera,
            "stream_endpoint": stream_ep,
        })
        adapter.start()
        self.addCleanup(adapter.stop)

        reg = self._make_registry(adapter)
        reg.system_config.l2["stream_endpoint"] = stream_ep
        # MockRobotAdapter publishes constant 1.500m depth; with base at (1,1,yaw=0) and mount z=1.0,
        # camera optical Z points along +X in map frame -> center pixel projects to (2.5, 1.0, 1.0)!
        reg.objects.replace_boxes(
            {
                "frame_id": 1,
                "timestamp_ns": time.time_ns(),
                "boxes": [_make_box(42, 2.4, 2.6, 0.9, 1.1, 0.9, 1.1)],
            },
            map_id="mock",
        )

        obs = reg.capture_live_view(annotate_objects=True, include_base64=True)
        self.assertEqual(obs["status"], "ok")
        self.assertTrue(obs["image_base64"].startswith("data:image/jpeg;base64,"))
        self.assertIn(42, [o["object_id"] for o in obs["visible_objects"]])

        # VLM outputs normalized box [0.45, 0.45, 0.55, 0.55] -> localize_box_3d lifts to (2.5, 1.0, 1.0)
        loc = reg.localize_box_3d(obs["frame_ref"], bbox_norm=[0.45, 0.45, 0.55, 0.55])
        self.assertEqual(loc["status"], "ok")
        self.assertTrue(loc["localized"])
        self.assertAlmostEqual(loc["map_xyz_m"][0], 2.5, places=2)
        self.assertAlmostEqual(loc["map_xyz_m"][1], 1.0, places=2)
        self.assertAlmostEqual(loc["map_xyz_m"][2], 1.0, places=2)
        self.assertEqual(loc["matched_object_id"], 42)

        # Test instant_search expected_xyz depth diagnosis:
        t_base = pose_2d_to_matrix(1.0, 1.0, 0.0)
        t_cam = t_base @ CameraMount(**camera["mount"]).to_T_base_camera()
        frame = RGBDFrame(
            frame_id=99,
            timestamp_ns=time.time_ns(),
            rgb=np.zeros((480, 640, 3), dtype=np.uint8),
            depth_m=np.full((480, 640), 2.5, dtype=np.float32),
            intrinsics=CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0),
            T_map_camera=t_cam,
            T_map_base=t_base,
            map_id="mock",
        )
        # Expected target at x=2.5 (1.5m from camera), but measured depth is 2.5m -> clearly_observed_empty!
        empty_res = search_frame(
            frame, "瓶装牛奶", _FakeValenClient(hit=False),
            predicate_min=0.65, bbox_min=0.5, expected_xyz=[2.5, 1.0, 1.0],
        )
        self.assertEqual(empty_res["region_observation"]["status"], "clearly_observed_empty")

        # Expected target at x=4.5 (3.5m from camera), measured depth is 2.5m -> occluded_by_closer_surface!
        occ_res = search_frame(
            frame, "瓶装牛奶", _FakeValenClient(hit=False),
            predicate_min=0.65, bbox_min=0.5, expected_xyz=[4.5, 1.0, 1.0],
        )
        self.assertEqual(occ_res["region_observation"]["status"], "occluded_by_closer_surface")


if __name__ == "__main__":
    unittest.main()
