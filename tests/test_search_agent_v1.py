"""Exercise planning boundaries without contacting a provider or running a simulator."""

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from falhv2.agent import (
    ActiveSearchAgentEngine,
    SearchAgentV1,
    StubAgentDecisionEngine,
    build_agent_engine,
)
from falhv2.agent.model_client import Remote, NoRedirect
from falhv2.agent.planner import Planner
from falhv2.agent.memory import candidates, reject_view
from falhv2.agent.search_agent import _SearchTask, Budget
from falhv2.agent.verifier import conservative_checks, verdict
from falhv2.config import load_config, validate_search_agent_v1
from falhv2.paths import SOURCE_ROOT
from falhv2.capabilities.registry import CapabilityRegistry
from falhv2.robot_adapter.models import GridData
from PIL import Image
from base64 import b64encode
from io import BytesIO


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.l5 = load_config(
            SOURCE_ROOT / "configs/falhv2.yaml", select_maps=False, use_session=False
        ).l5
        self.settings = self.l5["agent"]
        self.cfg = self.settings["v1"]
        self.limits = self.cfg["limits"]

    def test_keep_complementary_views(self):
        raw = [
            dict(
                station_index=i,
                yaw_index=7,
                frame_id=i,
                slot="first",
                present=0.9,
                map_xyz_m_estimate=p,
                bbox_xyxy_px=[20, 35, 122, 236],
            )
            for i, p in enumerate([[0, 0, 1], [0.34, 0, 1.22], [0, 0, 2], [5, 8, 1]])
        ]
        views = candidates(raw, self.limits)
        self.assertEqual([x["group"] for x in views], ["G1", "G1", "G2", "G3"])
        self.assertEqual(len(views), len(raw))
        other = dict(views[1], box=[0, 50, 40, 95], pixels=1800)
        self.assertTrue(reject_view(views[0], other, 360, 640, self.limits))
        self.assertIsNone(reject_view(views[0], other, 360, 640, self.limits, True))
        self.assertIsNone(reject_view(views[0], dict(other, group="G2"), 360, 640, self.limits))

    def test_not_found_is_not_absence(self):
        self.assertEqual(verdict([], False), "no_live")
        self.assertEqual(verdict([], True), "category_confirmed")
        self.assertEqual(verdict([{"verdict": "unknown"}], True), "unresolved")
        self.assertEqual(verdict([{"verdict": "yes"}, {"verdict": "no"}], True), "conflict")

    def test_no_movement_without_confirmation_budget(self):
        a = _SearchTask(None, self.limits, None)
        a.ncalls = self.limits["max_actions"] - 1
        a.requires_check = True
        with self.assertRaises(Budget):
            a.dispatch()

    def test_model_can_select_only_allowed_actions(self):
        b = Planner.__new__(Planner)
        b.limit = 2
        b.text = SimpleNamespace(complete=lambda _: json.dumps(dict(id="reset_maps", basis="no")))
        with self.assertRaises(ValueError):
            b.choose({}, {"V1": "visit", "V2": "visit"})

    def test_insufficient_geometric_evidence(self):
        a = _SearchTask(None, self.limits, None)
        a.plan = {
            "attributes": [],
            "relations": [
                dict(relation="right of", reference="table"),
                dict(relation="under", reference="desk"),
            ],
        }
        data = {"checks": [{"verdict": "yes"}, {"verdict": "yes"}]}
        conservative_checks(data, a.steps, a.at, a.plan)
        self.assertEqual([item["verdict"] for item in data["checks"]], ["unknown", "unknown"])

    def test_forbid_inline_credential(self):
        self.cfg["deepseek"]["api_key"] = "placeholder"
        with self.assertRaises(ValueError):
            validate_search_agent_v1(self.cfg)

    def test_remote_transport_offline(self):
        # No actual cloud request. The model is allowed only JSON text payloads.
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sentinel"}),
            patch("falhv2.agent.model_client.build_opener") as op,
        ):
            op.return_value.open.return_value.__enter__.return_value.read.return_value = (
                b'{"choices":[{"message":{"content":"{}"}}]}'
            )
            r = Remote(self.cfg["deepseek"])
            self.assertEqual(r.complete('{"target":"object"}'), "{}")
            req = op.return_value.open.call_args.args[0]
            self.assertEqual(req.full_url, "https://api.deepseek.com/chat/completions")
            self.assertNotIn(b"sentinel", req.data)
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "sentinel")
            self.assertNotIn(b"image_url", req.data)
            with self.assertRaises(RuntimeError):
                NoRedirect().redirect_request()
            with self.assertRaises(ValueError):
                Remote(dict(self.cfg["deepseek"], base_url="https://other.invalid"))

    def test_opt_in_only(self):
        self.assertIsInstance(build_agent_engine(self.l5), ActiveSearchAgentEngine)
        self.settings["engine"] = "search_agent_v1"
        self.assertIsInstance(build_agent_engine(self.l5), SearchAgentV1)
        self.assertIsInstance(
            build_agent_engine(dict(self.l5, enabled=False)), StubAgentDecisionEngine
        )
        self.settings["engine"] = "missing"
        with self.assertRaises(ValueError):
            build_agent_engine(self.l5)

    def test_config_limits(self):
        for k, bad in (
            ("max_visits", -1),
            ("min_return_calls", 1),
            ("json_attempts", 0),
            ("stop_distance_m", float("nan")),
            ("yaw_step_deg", 181),
            ("approach_on_live", 1),
            ("max_actions", False),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate_search_agent_v1(dict(self.cfg, limits={**self.limits, k: bad}))

    def test_native_task_no_external_state(self):
        planner = _Planner()
        agent = SearchAgentV1(self.settings, planner=planner)
        log = []
        first = agent.run("cabinet", _Tools(), on_step=log.append)
        self.assertEqual(
            [r["tool"] for r in log],
            [
                "parse-goal",
                "visual-search",
                "instant-search",
                "navigate",
                "instant-search",
                "approach",
                "instant-search",
                "verify-constraints",
                "finish",
            ],
        )
        self.assertEqual(planner.pixels, [(3, 2)])
        self.assertEqual(first["status"], "confirmed")
        self.assertNotIn("image_base64", json.dumps(first))
        self.assertEqual(first["found_at"], 2)
        log[0]["tool"] = "observer edit"
        self.assertEqual(first["steps"][0]["tool"], "parse-goal")
        second = agent.run("cabinet", _Tools(), max_visits=0)
        self.assertEqual(second["status"], "unresolved")
        self.assertEqual(second["visited"], [])
        self.assertIsNone(second["found_at"])
        self.assertEqual(second["steps"][0]["number"], 1)

    def test_no_move_or_dry_run_never_dispatch(self):
        for args in ({"allow_navigation": False}, {"dry_run_nav": True}):
            out = SearchAgentV1(self.settings, planner=_Planner()).run("cabinet", _Tools(), **args)
            self.assertEqual(out["status"], "recalled_from_memory")
            self.assertEqual(
                [s["tool"] for s in out["steps"]], ["parse-goal", "visual-search", "finish"]
            )
        self.settings["allow_navigation"] = False
        out = SearchAgentV1(self.settings, planner=_Planner()).run(
            "cabinet", _Tools(), allow_navigation=True
        )
        self.assertEqual(out["evidence"], "no_live")

    def test_missing_or_stale_evidence_cannot_confirm(self):
        engine = SearchAgentV1(self.settings, planner=_Planner())
        for mode, status in (
            ("no_rgb", "observation_unavailable"),
            ("lost", "unresolved"),
            ("timeout", "observation_unavailable"),
        ):
            with self.subTest(mode=mode):
                out = engine.run("cabinet", _Tools(mode))
                self.assertEqual(out["status"], status)
                self.assertEqual(out["checks"], [])

    def test_approach_uses_nav_and_checks_grid_without_adapter_route(self):
        reg = CapabilityRegistry.__new__(CapabilityRegistry)
        moves = []
        reg.navigate_to = lambda **args: moves.append(args) or dict(status="dry_run")
        robot = dict(robot=dict(footprint_width_m=0.2, footprint_length_m=0.2, safety_margin_m=0.0))
        cells = [0] * 400
        reg.robot_client = SimpleNamespace(
            get_pose=lambda: dict(x=1.1, y=2.1),
            get_robot_spec=lambda: robot,
            get_occupancy_grid=lambda: vars(
                GridData.from_ros_occupancy_grid(cells, 20, 20, 0.2, 0.0, 0.0, map_id="test")
            ),
        )

        def approach(x):
            return reg.approach([x, 2.1, 0.9], stand_off_m=0.7, dry_run=True)["status"]

        self.assertEqual(approach(1.6), "within_range")
        self.assertEqual(approach(3.1), "dry_run")
        self.assertTrue(moves[0]["dry_run"])
        self.assertAlmostEqual(moves[0]["x"], 2.4)
        cells[:] = [100] * 400
        self.assertEqual(approach(3.1), "no_approach")
        self.assertEqual(len(moves), 1)


class _Planner:
    text = eye = SimpleNamespace(name="local")

    def __init__(self):
        self.pixels = []

    def parse(self, instruction, images):
        return dict(category=instruction, attributes=["red"], relations=[]), 1

    def inspect(self, plan, live, ref, arrival):
        self.pixels.append((live.getpixel((0, 0))[0], arrival.getpixel((0, 0))[0]))
        return dict(checks=[dict(claim="red", verdict="yes")]), 1


class _Tools:
    """An ordinary L4 interface with no simulator, step counter, event list or filesystem."""

    def __init__(self, mode="ok"):
        self.mode = mode
        self.n = 0

    def valen_search(self, query, only_views):
        hit = dict(
            station_index=3,
            yaw_index=2,
            frame_id=81,
            slot="latest",
            present=0.9,
            map_xyz_m_estimate=[2, 1, 1],
            bbox_xyxy_px=[0, 0, 3, 3],
        )
        return dict(
            status="found_latest", matches=[hit], checked=[{"pass": "latest", "image_present": 0.9}]
        )

    def instant_search(self, query, expected_xyz):
        self.n += 1
        if self.mode == "timeout":
            return dict(status="frame_unavailable")
        if self.n == 1 or (self.n == 3 and self.mode == "lost"):
            return dict(status="ok", results=[])
        im = BytesIO()
        Image.new("RGB", (4, 4), (self.n, 0, 0)).save(im, format="PNG")
        return dict(
            status="ok",
            image_type="rgb",
            image_base64=None if self.mode == "no_rgb" else b64encode(im.getvalue()).decode(),
            results=[
                dict(
                    box=dict(center=[2, 1, 1]),
                    presence=dict(frame_id=self.n, bbox_xyxy_px=[0, 0, 3, 3]),
                    score=0.9,
                )
            ],
        )

    def navigate_to(self, station_index, yaw_index):
        assert (station_index, yaw_index) == (3, 2)
        return dict(status="succeeded")

    def approach(self, xyz, **kw):
        return dict(status="succeeded")
