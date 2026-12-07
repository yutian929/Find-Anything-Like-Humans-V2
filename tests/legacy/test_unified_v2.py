"""End-to-end unit & integration tests for Unified FALHv2 Architecture (v2)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from falhv2.agent import OPENAI_TOOL_SCHEMAS, SearchAgentToolkit, run_active_find
from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    CameraMount,
    GridData,
    RGBDFrame,
    pose_2d_to_matrix,
)
from falhv2.map_maintainer.storage.fast_writer import MapWriter
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.capabilities.legacy_cli import main as cli_main


def _box_corners(lo, hi):
    return [
        [x, y, z]
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ]


class _MockValenClient:
    model = "mock-valen"

    def __init__(self, hit_station: int = 0):
        self.hit_station = hit_station

    def inspect(self, image_bgr, target: str):
        # Blue mug synthetic marker check: if top-left pixel has blue=250, report high probability
        is_hit = int(image_bgr[10, 10, 0]) == 250
        return {
            "present": 0.95 if is_hit else 0.05,
            "visibility": 1.8 if is_hit else 0.1,
            "bbox": [0.25, 0.25, 0.75, 0.75],
            "bbox_confidence": 0.92 if is_hit else 0.1,
        }

    def verify(self, crop_bgr, target: str) -> str:
        return "match" if int(crop_bgr[0, 0, 0]) == 250 else "other"


class TestUnifiedWorldAndAgent(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "world" / "world.sqlite3"
        self.db = ObjectMapStore(self.db_path)
        self.snapshots = SnapshotMapStore(self.db, self.db_path.parent / "snapshot.db")

    def test_camera_mount_roundtrip_matches_l2_tf(self):
        # Live L2 head_cam TF rotation + translation
        from scipy.spatial.transform import Rotation

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat([-0.5831557, 0.5991921, -0.3888646, 0.3868884]).as_matrix()
        T[:3, 3] = [0.055, -0.075, 1.393]
        mount = CameraMount.from_T_base_camera(T)
        reconstructed = mount.to_T_base_camera()
        np.testing.assert_allclose(reconstructed, T, atol=1e-6)

    def test_occupancy_grid_row_flip_and_values(self):
        # 3x2 ROS OccupancyGrid: row 0 (bottom) = [-1, 0], row 1 (top) = [100, 0]
        grid = GridData.from_ros_occupancy_grid(
            data=[-1, 0, 100, 0],
            width=2,
            height=2,
            resolution=0.05,
            origin_x=-1.0,
            origin_y=-2.0,
            map_id="test_map",
        )
        # Top row must come first in planner convention
        self.assertEqual(grid.rows, ("#.", "?."))
        self.assertEqual(grid.origin, (-1.0, -2.0))

    def test_world_db_dual_maps_and_snapshot_inheritance(self):
        grid = GridData.from_ros_occupancy_grid(
            data=[0] * 100, width=10, height=10, resolution=0.1, origin_x=0.0, origin_y=0.0, map_id="room"
        )
        self.assertEqual(self.db.upsert_grid(grid), 1)
        # Unchanged sha256 does not bump revision
        self.assertEqual(self.db.upsert_grid(grid), 1)

        snap = {
            "frame_id": 10,
            "timestamp_ns": 1_000_000,
            "globals": [{"id": 1, "state": "present", "corners": _box_corners([1.0, 0.2, 0.1], [1.3, 0.5, 0.4])}],
        }
        self.assertEqual(self.db.publish_instances(snap, map_id="room"), 1)

        plan_payload = {
            "anchor_count": 1,
            "photo_count": 1,
            "covered_object_ids": ["global-1"],
            "uncovered_object_ids": [],
            "anchors": [
                {
                    "station_index": 0,
                    "region_id": 0,
                    "position": [0.5, 0.5],
                    "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": ["global-1"]}],
                }
            ],
        }
        pub1 = self.snapshots.publish_anchor_plan(plan_payload, grid_revision_used=1, instance_revision_used=1, map_id="room")
        self.assertEqual(pub1["plan_revision"], 1)

        intr = CameraIntrinsics(64, 48, 50.0, 50.0, 32.0, 24.0)
        rgb1 = np.full((48, 64, 3), 100, dtype=np.uint8)
        depth = np.full((48, 64), 1.2, dtype=np.float32)
        T_base = pose_2d_to_matrix(0.52, 0.49, math.radians(3.0))
        frame1 = RGBDFrame(1, 2_000_000, rgb1, depth, intr, np.eye(4), T_map_base=T_base, map_id="room")

        self.assertEqual(self.snapshots.record_snapshot(0, 0, "visit-A", frame1), "first")
        self.assertEqual(self.snapshots.record_snapshot(0, 0, "visit-A", frame1), "same_visit")

        rgb2 = np.full((48, 64, 3), 200, dtype=np.uint8)
        frame2 = RGBDFrame(2, 3_000_000, rgb2, depth, intr, np.eye(4), T_map_base=T_base, map_id="room")
        self.assertEqual(self.snapshots.record_snapshot(0, 0, "visit-B", frame2), "last")

        views = self.snapshots.list_anchor_views()
        self.assertEqual(views[0]["status"], "fresh")

        # Republish an updated plan keeping the same anchor pose -> inherits first & last snapshots!
        pub2 = self.snapshots.publish_anchor_plan(plan_payload, grid_revision_used=1, instance_revision_used=1, map_id="room")
        self.assertEqual(pub2["plan_revision"], 2)
        self.assertEqual(pub2["inherited_views"], 1)

        with self.snapshots.pin_snapshots_for_search() as (_, _, latest, history):
            self.assertEqual(len(latest), 1)
            self.assertEqual(len(history), 1)
            self.assertEqual(latest[0]["slot"], "last")
            self.assertEqual(history[0]["slot"], "first")

    def test_snapshot_maintainer_steady_capture_and_stale_propagation(self):
        writer = MapWriter(self.db, self.snapshots, states=("present",), map_id="lab")
        try:
            plan_payload = {
                "anchor_count": 1,
                "photo_count": 1,
                "covered_object_ids": ["global-1"],
                "uncovered_object_ids": [],
                "anchors": [
                    {
                        "station_index": 2,
                        "region_id": 0,
                        "position": [1.0, 2.0],
                        "observations": [{"yaw_index": 1, "yaw_rad": 0.0, "object_ids": ["global-1"]}],
                    }
                ],
            }
            self.snapshots.publish_anchor_plan(plan_payload, grid_revision_used=0, instance_revision_used=0, map_id="lab")

            maintainer = SnapshotMaintainer(
                {"enabled": True, "min_steady_frames": 2, "reload_interval_s": 0.0},
                self.snapshots,
                writer,
            )
            T_base = pose_2d_to_matrix(1.02, 1.98, 0.02)
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            depth = np.ones((48, 64), dtype=np.float32) * 1.5
            meta_fast = {
                "color_intr": {"width": 64, "height": 48, "fx": 50.0, "fy": 50.0, "ppx": 32.0, "ppy": 24.0},
                "T_map_base": T_base.tolist(),
                "linear_speed_mps": 0.30,  # Moving too fast -> must NOT capture
                "angular_speed_rps": 0.0,
                "map_id": "lab",
            }
            raw_moving = SimpleNamespace(
                frame_id=1, timestamp_ns=10_000, rgb=rgb, T_map_camera=np.eye(4), meta=meta_fast
            )
            track_present = {
                "frame_id": 1,
                "timestamp_ns": 10_000,
                "globals": [{"id": 1, "state": "present", "corners": _box_corners([2.2, 1.9, 0.1], [2.5, 2.1, 0.4])}],
                "deleted_global_ids": [],
            }
            maintainer.on_frame_and_tracking(raw_moving, depth, track_present)
            self.assertEqual(self.snapshots.list_anchor_views()[0]["status"], "unvisited")

            # Now steady for 2 frames -> auto-captures 'fresh'!
            meta_steady = dict(meta_fast, linear_speed_mps=0.0)
            for fid, ts in ((2, 20_000), (3, 30_000)):
                raw_steady = SimpleNamespace(
                    frame_id=fid, timestamp_ns=ts, rgb=rgb, T_map_camera=np.eye(4), meta=meta_steady
                )
                maintainer.on_frame_and_tracking(raw_steady, depth, dict(track_present, frame_id=fid, timestamp_ns=ts))

            writer.close()
            self.assertEqual(self.snapshots.list_anchor_views()[0]["status"], "fresh")

            # Reopen writer and simulate global-1 becoming absent -> view must flip to 'stale'!
            writer2 = MapWriter(self.db, self.snapshots, states=("present",), map_id="lab", reset_instances_on_start=False)
            maintainer.writer = writer2
            maintainer._known_present = {1: np.array([2.35, 2.0, 0.25])}
            maintainer._last_reload_mono = -1e9
            track_absent = {
                "frame_id": 4,
                "timestamp_ns": 40_000,
                "globals": [{"id": 1, "state": "absent", "corners": _box_corners([2.2, 1.9, 0.1], [2.5, 2.1, 0.4])}],
                "deleted_global_ids": [],
            }
            raw_away = SimpleNamespace(
                frame_id=4,
                timestamp_ns=40_000,
                rgb=rgb,
                T_map_camera=np.eye(4),
                meta=dict(meta_steady, T_map_base=pose_2d_to_matrix(0.0, 0.0, 0.0).tolist()),
            )
            maintainer.on_frame_and_tracking(raw_away, depth, track_absent)
            writer2.close()

            updated_view = self.snapshots.list_anchor_views()[0]
            self.assertEqual(updated_view["status"], "stale")
            self.assertEqual(updated_view["stale_reason"], "instance_absent:global-1")
        finally:
            writer.close()

    def test_planner_valen_search_and_agent_toolkit_end_to_end(self):
        # Build synthetic open 4m x 4m room with one table-height object at (2.0, 2.0, 0.8)
        scene_path = self.root / "scene.json"
        rows = ["#" * 40] + ["#" + "." * 38 + "#" for _ in range(38)] + ["#" * 40]
        scene = {
            "name": "synthetic_room",
            "grid": {"rows": rows, "resolution": 0.10, "origin": [0.0, 0.0]},
            "objects": [
                {
                    "id": "global-7",
                    "position": [2.0, 2.0, 0.8],
                    "aabb": {"min": [1.85, 1.85, 0.65], "max": [2.15, 2.15, 0.95]},
                }
            ],
        }
        scene_path.write_text(json.dumps(scene), encoding="utf-8")

        cfg_path = self.root / "slow_test.yaml"
        robot_path = self.root / "robot.json"
        cam_path = self.root / "cam.json"
        robot_path.write_text(
            json.dumps({"robot": {"footprint_width_m": 0.4, "footprint_length_m": 0.4, "safety_margin_m": 0.05}}),
            encoding="utf-8",
        )
        cam_path.write_text(
            json.dumps(
                {
                    "camera": {
                        "width": 640,
                        "height": 480,
                        "fx": 368.0,
                        "fy": 368.0,
                        "cx": 320.0,
                        "cy": 240.0,
                        "distortion_model": "plumb_bob",
                        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
                    },
                    "mount": {"position_in_base_m": [0.0, 0.0, 0.8], "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0},
                    "observation_quality": {"min_distance_m": 0.3, "max_distance_m": 3.0},
                }
            ),
            encoding="utf-8",
        )
        cfg_path.write_text(
            json.dumps(
                {
                    "world_db": {"path": str(self.db_path)},
                    "outputs_dir": str(self.root / "outputs"),
                    "profiles": {"robot": str(robot_path), "camera": str(cam_path)},
                    "planner": {"yaw_step_deg": 90.0, "observation_workers": 1, "observation_executor": "threads", "audit_sample_grid": 16},
                    "valen": {"endpoint": "http://127.0.0.1:19999/v1/decisions", "auto_cuda_fallback": False},
                    "vector_query": {"endpoint": "http://127.0.0.1:19998/v1/vector_query"},
                }
            ),
            encoding="utf-8",
        )

        # CLI import-scene + plan-anchors
        self.assertEqual(cli_main(["--config", str(cfg_path), "import-scene", "--scene", str(scene_path)]), 0)
        toolkit = SearchAgentToolkit(cfg_path)
        plan_out = toolkit.dispatch_tool("plan_anchors", {"export_artifacts": False})
        self.assertEqual(plan_out["status"], "complete")
        self.assertGreaterEqual(plan_out["anchor_count"], 1)

        views = toolkit.dispatch_tool("list_anchors", {"status_filter": "unvisited"})["views"]
        self.assertGreaterEqual(len(views), 1)
        v0 = views[0]

        # Simulate Fast System capturing a snapshot with blue=250 marker at depth=1.5m
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, :, 2] = 250  # RGB red=250 -> BGR blue=0; wait: cv2 imwrite converts RGB->BGR, so RGB[:,:,2]=250 -> BGR[:,:,0]=250!
        # Wait: in BGR, channel 0 is Blue, which comes from RGB channel 2!
        depth = np.full((480, 640), 1.5, dtype=np.float32)
        intr = CameraIntrinsics(640, 480, 368.0, 368.0, 320.0, 240.0)
        T_base = pose_2d_to_matrix(v0["position"][0], v0["position"][1], v0["yaw_rad"])
        T_cam = np.eye(4, dtype=np.float64)
        T_cam[:3, 3] = [1.0, 2.0, 0.8]
        self.snapshots.record_snapshot(
            v0["station_index"],
            v0["yaw_index"],
            "visit-hit",
            RGBDFrame(10, 50_000, rgb, depth, intr, T_cam, T_map_base=T_base, map_id="synthetic_room"),
        )

        toolkit._valen_client = _MockValenClient()
        toolkit.cfg["valen"]["auto_cuda_fallback"] = True
        search_res = toolkit.valen_search("蓝色马克杯", valen_client_override=_MockValenClient())
        self.assertEqual(search_res["status"], "found_latest")
        self.assertIsNotNone(search_res["match"]["map_xyz_m_estimate"])

        # Verify OpenAI tool schemas structure
        self.assertEqual(len(OPENAI_TOOL_SCHEMAS), 6)
        names = {s["function"]["name"] for s in OPENAI_TOOL_SCHEMAS}
        self.assertEqual(
            names,
            {"get_world_status", "valen_search", "vector_query", "plan_anchors", "list_anchors", "navigate_to"},
        )

        # Verify offline vector_query returns structured offline status instead of crashing
        vq_res = toolkit.dispatch_tool("vector_query", {"query": "水杯"})
        self.assertEqual(vq_res["status"], "object_map_offline")


if __name__ == "__main__":
    unittest.main()
