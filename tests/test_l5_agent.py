"""End-to-end tests for L5 ActiveSearchAgentEngine and `falhv2 cmd`."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from falhv2.agent import ActiveSearchAgentEngine, parse_instruction
from falhv2.capabilities.registry import CapabilityRegistry
from falhv2.cli import main as cli_main
from falhv2.paths import SOURCE_ROOT
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    CameraMount,
    GridData,
    build_planner_camera_config,
)


def _open_grid(w: int = 40, h: int = 25, res: float = 0.2) -> GridData:
    return GridData.from_ros_occupancy_grid([0] * (w * h), w, h, res, 0.0, 0.0, map_id="mock")


class L5ActiveAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root_dir = Path(self.tmp.name)
        self.configs = self.root_dir / "configs"
        shutil.copytree(SOURCE_ROOT / "configs", self.configs)
        self.cfg_path = self.configs / "falhv2.yaml"

    def _setup_world(self, adapter: MockRobotAdapter) -> CapabilityRegistry:
        env = {"FALHV2_HOME": str(self.root_dir), "FALHV2_SESSION": ""}
        with patch.dict("os.environ", env):
            reg = CapabilityRegistry(self.cfg_path)
        reg.robot_client = adapter
        grid = GridData(**adapter.get_occupancy_grid())
        reg.snapshots.ensure_initialized(map_id="mock")
        plan_payload = {
            "map_sha256": "m1",
            "grid_sha256": grid.content_sha256,
            "camera_sha256": "c1",
            "robot_sha256": "r1",
            "camera_config": adapter.get_camera_calibration(),
            "source_objects": [],
            "anchors": [
                # Corridor anchor (0, 0) at (2.4, 2.5) - unvisited
                {"station_index": 0, "region_id": 1, "position": [2.4, 2.5], "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": []}]},
                # Candidate #1 (1, 0) at (4.0, 2.5) - historical memory hit, but object moved away!
                {"station_index": 1, "region_id": 1, "position": [4.0, 2.5], "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": []}]},
                # Candidate #2 (2, 0) at (6.0, 2.5) - object is actually here after a 25-deg left turn!
                {"station_index": 2, "region_id": 1, "position": [6.0, 2.5], "observations": [{"yaw_index": 0, "yaw_rad": 0.0, "object_ids": []}]},
            ],
        }
        reg.snapshots.publish_anchor_plan(plan_payload, grid_revision_used=1, object_revision_used=1, map_id="mock")
        return reg

    def test_natural_language_intent_parsing(self):
        p1 = parse_instruction("我的瓶装牛奶去哪了？")
        self.assertEqual(p1.target, "瓶装牛奶")
        self.assertFalse(p1.recall_only)

        p2 = parse_instruction("帮我找一下茶几上的蓝色马克杯")
        self.assertEqual(p2.target, "蓝色马克杯")
        self.assertEqual(p2.carrier_priors, ["茶几"])
        self.assertFalse(p2.recall_only)

        p3 = parse_instruction("上次在哪看到我的眼镜？")
        self.assertEqual(p3.target, "眼镜")
        self.assertTrue(p3.recall_only)

        p4 = parse_instruction("Where did my bottled milk go?")
        self.assertEqual(p4.target, "bottled milk")

    def test_first_candidate_empty_continues_with_enroute_refresh_and_move_step_recovery(self):
        grid = _open_grid()
        adapter = MockRobotAdapter({
            "grid": asdict(grid),
            "pose": {"x": 1.0, "y": 2.5, "yaw_rad": 0.0},
        })
        reg = self._setup_world(adapter)
        # Fast navigate wait_snapshot_timeout_s for snappy unit test
        reg.cfg["navigate"]["wait_snapshot_timeout_s"] = 0.05

        # Memory recalls two old snapshot hits: (1, 0) first, (2, 0) second
        def fake_valen_search(query, *, only_views=None, **_kwargs):
            self.assertEqual(query, "瓶装牛奶")
            if only_views is None:
                hits = [
                    {"station_index": 1, "yaw_index": 0, "pass": "latest", "present": 0.88, "map_xyz_m_estimate": [5.2, 2.5, 0.8]},
                    {"station_index": 2, "yaw_index": 0, "pass": "historical", "present": 0.72, "map_xyz_m_estimate": [7.1, 3.0, 0.8]},
                ]
                return {"status": "found_latest", "match": hits[0], "matches": hits}
            return {"status": "not_found_in_snapshots", "match": None, "matches": []}

        # Live camera only sees the milk bottle when robot reaches x>=5.9 (Station 2) AND turns left (~25 deg)!
        def fake_instant_search(query, *, expected_xyz=None, **_kwargs):
            pose = reg.get_robot_pose()
            if abs(pose["x"] - 6.0) < 0.2 and pose["yaw_rad"] > math.radians(15.0):
                return {
                    "status": "ok",
                    "results": [{"id": -1, "score": 0.93, "box": {"center": [7.15, 3.05, 0.82]}}],
                }
            diag = {"status": "clearly_observed_empty"} if abs(pose["x"] - 4.0) < 0.2 else {"status": "out_of_fov"}
            return {"status": "ok", "results": [], "region_observation": diag}

        reg.valen_search = fake_valen_search  # type: ignore[method-assign]
        reg.instant_search = fake_instant_search  # type: ignore[method-assign]
        reg.vector_query = lambda *_a, **_kw: {"status": "object_map_offline", "results": [], "matched_ids": []}  # type: ignore[method-assign]

        engine = ActiveSearchAgentEngine({"max_visits": 5, "max_active_steps": 2, "enable_enroute_refresh": True})
        result = engine.run("我的瓶装牛奶去哪了？", reg)

        self.assertEqual(result["status"], "found_live")
        self.assertEqual(result["target"], "瓶装牛奶")
        self.assertEqual(result["found_stage"], "active_move_step")
        self.assertEqual(result["location_xyz_m"], [7.15, 3.05, 0.82])
        self.assertEqual(result["visited_count"], 2)

        step_names = [s["step"] for s in result["steps"]]
        # En-route corridor anchor (0, 0) was refreshed on the way to (1, 0)!
        self.assertIn("enroute_refresh", step_names)
        # Candidate #1 (1, 0) was visited, checked, refuted, and agent continued to Candidate #2 (2, 0)!
        self.assertIn("continue_next_candidate", step_names)
        self.assertIn("active_move_step", step_names)

    def test_vlm_raw_image_fallback_rescues_valen_false_negative(self):
        stream_ep = f"ipc://{self.root_dir}/vlm_stream.ipc"
        camera = build_planner_camera_config(
            CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0),
            CameraMount((0.0, 0.0, 1.0), pitch_deg=0.0),
        )
        grid = _open_grid()
        adapter = MockRobotAdapter({
            "grid": asdict(grid),
            "pose": {"x": 1.0, "y": 2.5, "yaw_rad": 0.0},
            "camera_calibration": camera,
            "stream_endpoint": stream_ep,
        })
        adapter.start()
        self.addCleanup(adapter.stop)

        reg = self._setup_world(adapter)
        reg.system_config.l2["stream_endpoint"] = stream_ep
        reg.cfg["navigate"]["wait_snapshot_timeout_s"] = 0.05
        # Valen misses everything (0.8B false negative), but 3D vector query recalls object #7
        reg.valen_search = lambda *_a, **_kw: {"status": "not_found_in_snapshots", "match": None, "matches": []}  # type: ignore[method-assign]
        reg.instant_search = lambda *_a, **_kw: {"status": "ok", "results": []}  # type: ignore[method-assign]
        reg.objects.replace_boxes(
            {
                "frame_id": 1,
                "timestamp_ns": 100,
                "boxes": [{"id": 7, "corners_map": [[x, y, z] for x in (3.4, 3.6) for y in (2.4, 2.6) for z in (0.9, 1.1)]}],
            },
            map_id="mock",
        )
        reg.vector_query = lambda *_a, **_kw: {  # type: ignore[method-assign]
            "status": "ok",
            "matched_ids": [7],
            "results": [{"id": 7, "score": 0.24, "box": {"center": [3.5, 2.5, 1.0]}}],
        }

        class _FakeVLM:
            is_configured = True
            vision = True

            def extract_intent(self, instruction):
                return {"target": "瓶装牛奶", "search_terms": ["瓶装牛奶"], "carrier_priors": [], "recall_only": False}

            def inspect_image(self, image_b64, target, visible_objs):
                # Only sees the milk bottle after robot navigated near object #7 (distance < 3m)
                pose = reg.get_robot_pose()
                if pose["x"] > 1.5 and image_b64.startswith("data:image/jpeg;base64,"):
                    return {"found": True, "confidence": 0.96, "object_id": None, "bbox_norm": [0.45, 0.45, 0.55, 0.55], "reason": "桌面上清晰可见瓶装牛奶"}
                return {"found": False, "confidence": 0.1, "object_id": None, "bbox_norm": None, "suggested_step": None, "reason": "距离太远未见"}

        engine = ActiveSearchAgentEngine({"max_visits": 3, "max_active_steps": 1}, llm_client=_FakeVLM())
        result = engine.run("我的瓶装牛奶去哪了？", reg)
        self.assertEqual(result["status"], "found_live")
        self.assertEqual(result["method"], "vlm_raw_live_view")
        self.assertIsNotNone(result["location_xyz_m"])

    def test_falhv2_cmd_cli_no_move_runs_cleanly(self):
        buf = io.StringIO()
        env = {"FALHV2_HOME": str(self.root_dir), "FALHV2_SESSION": ""}
        with patch.dict("os.environ", env), redirect_stdout(buf):
            rc = cli_main(["--config", str(self.cfg_path), "cmd", "--no-move", "我的瓶装牛奶去哪了？"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["target"], "瓶装牛奶")
        self.assertFalse(payload["navigation_enabled"])


    def test_deepseek_flash_client_alias_dotenv_and_vision_wire_format(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from falhv2.agent.llm_client import OpenAICompatibleClient
        from falhv2.config import load_config

        loaded = load_config(self.cfg_path)
        llm_cfg = loaded.l5["agent"]["llm"]
        self.assertEqual(llm_cfg["base_url"], "https://api.deepseek.com/v1")
        self.assertEqual(llm_cfg["model"], "deepseek-flash")
        self.assertTrue(llm_cfg["vision"])

        # Explicit checkpoint string DeepSeek-V4.1-Flash-1214 normalizes to deepseek-flash on api.deepseek.com
        dotenv_file = self.root_dir / ".env"
        dotenv_file.write_text("FALHV2_LLM_API_KEY='sk-test-deepseek'\n", encoding="utf-8")
        with patch.dict("os.environ", {"FALHV2_LLM_API_KEY": "", "OPENAI_BASE_URL": "https://wrong.example.com/v1"}):
            ds_client = OpenAICompatibleClient(
                {"base_url": "https://api.deepseek.com/v1", "model": "DeepSeek-V4.1-Flash-1214", "vision": True},
                dotenv_path=dotenv_file,
            )
            self.assertTrue(ds_client.is_configured)
            self.assertEqual(ds_client.api_key, "sk-test-deepseek")
            self.assertEqual(ds_client.effective_model, "deepseek-flash")

        # Verify wire payload for text + multimodal image_url + response_format json_object
        captured: list[dict] = []

        class _MockDeepSeekHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": body,
                })
                if isinstance(body["messages"][-1]["content"], list):
                    reply = {"found": True, "confidence": 0.94, "object_id": 12, "bbox_norm": [0.2, 0.3, 0.4, 0.6], "suggested_step": None, "reason": "看到瓶装牛奶"}
                else:
                    reply = {"target": "瓶装牛奶", "search_terms": ["瓶装牛奶", "牛奶"], "carrier_priors": ["餐桌"], "recall_only": False}
                resp = json.dumps({"choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        server = HTTPServer(("127.0.0.1", 0), _MockDeepSeekHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        local_client = OpenAICompatibleClient({
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key": "sk-ds-1214",
            "model": "deepseek-flash",
            "vision": True,
        })
        parsed = parse_instruction("我的瓶装牛奶去哪了？", llm_client=local_client)
        self.assertEqual(parsed.parser, "llm")
        self.assertEqual(parsed.target, "瓶装牛奶")
        self.assertEqual(parsed.carrier_priors, ["餐桌"])

        verdict = local_client.inspect_image("data:image/jpeg;base64,AAAA", "瓶装牛奶", [{"object_id": 12, "bbox_norm": [0.2, 0.3, 0.4, 0.6]}])
        self.assertTrue(verdict["found"])
        self.assertEqual(verdict["object_id"], 12)
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0]["path"], "/v1/chat/completions")
        self.assertEqual(captured[0]["auth"], "Bearer sk-ds-1214")
        self.assertEqual(captured[0]["body"]["model"], "deepseek-flash")
        self.assertEqual(captured[0]["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(captured[1]["body"]["messages"][0]["content"][1]["type"], "image_url")

if __name__ == "__main__":
    unittest.main()
