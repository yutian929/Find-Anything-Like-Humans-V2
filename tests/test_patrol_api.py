"""HTTP through L4 with isolated maps, a mock chassis and real snapshot writes."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from falhv2.interfaces.search_api import make_server
from falhv2.interfaces.search_history import history_path
from test_patrol_anchors import PatrolFixture
from test_search_api import post, running


PATH = "/v1/patrol-anchors"
EXECUTE = {"mode": "all", "dry_run": False}


def get(base, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = urlopen(Request(base + PATH, headers=headers), timeout=3)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


class PatrolHTTPTests(PatrolFixture):
    def setUp(self):
        super().setUp()
        ctx = running(make_server(self.reg, "127.0.0.1", 0))
        self.base = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_empty_plan_replay_and_wrong_grid(self):
        for state in ("empty", "replay", "changed"):
            with self.subTest(state=state):
                if state == "replay":
                    self.publish()
                    self.reg.replaying = True
                if state == "changed":
                    self.reg.replaying = False
                    self.robot.config["grid"]["content_sha256"] = "other"
                code, error = post(self.base, PATH, EXECUTE)
                self.assertEqual((code, error["status"], error["success"]), (409, "error", False))
                self.assertTrue(error["error"])
        self.robot.navigate_to_pose.assert_not_called()

    def test_preview_is_the_default_and_does_not_replace_execution_state(self):
        self.publish()
        code, preview = post(self.base, PATH, {"mode": "all", "return_home": True})
        self.assertEqual((code, preview["status"], preview["success"]), (200, "dry_run", True))
        self.assertEqual(preview["route"], self.cli("--all", "--return-home", "--dry-run")[1]["route"])
        self.assertEqual((preview["planned_views"], preview["refreshed"]), (3, 0))
        self.assertEqual(get(self.base), (200, {"status": "idle"}))
        self.robot.navigate_to_pose.assert_not_called()
        self.assertFalse(history_path().exists())

    def test_execution_refreshes_and_returns_home_then_skips_fresh(self):
        self.publish()
        code, report = post(self.base, PATH, dict(EXECUTE, return_home=True, timeout_s=42.5))
        self.assertEqual((code, report["status"], report["success"]), (200, "completed", True))
        self.assertEqual((report["refreshed"], report["return_status"]), (3, "succeeded"))
        self.assertEqual(self.robot.get_pose(), self.start)
        self.assertEqual(self.robot.navigate_to_pose.call_count, 4)
        self.assertTrue(all(c.kwargs["timeout_s"] == 42.5 for c in self.robot.navigate_to_pose.call_args_list))
        self.assertEqual(post(self.base, PATH, {"mode": "all"})[0], 200)
        self.assertEqual(get(self.base), (200, report))
        code, result = post(self.base, PATH, {"mode": "pending", "dry_run": False})
        self.assertEqual((code, result["status"], result["success"]), (200, "nothing_pending", True))
        self.assertEqual(self.robot.navigate_to_pose.call_count, 4)
        self.assertFalse(history_path().exists())

    def test_validation_rejects_ambiguous_or_unbounded_requests_before_dispatch(self):
        self.publish()
        bad = [None, [], {}, {"dry_run": False}, b'{', b'{"mode":"all","dry_run":true,"dry_run":false}',
               dict(EXECUTE, mode="ALL"), dict(EXECUTE, mode=["pending"]), dict(EXECUTE, x=1),
               dict(EXECUTE, query="box"), dict(EXECUTE, pending=True), dict(EXECUTE, dry_run=0),
               dict(EXECUTE, dry_run="false"), dict(EXECUTE, return_home=1), dict(EXECUTE, retry_aborted=None)]
        bad.extend(dict(EXECUTE, timeout_s=t) for t in [True, None, "90", 0, -1, 3601, float("nan"), float("inf")])
        with patch("falhv2.interfaces.patrol_api.patrol_anchors") as dispatch:
            for payload in bad:
                with self.subTest(payload=payload):
                    code, error = post(self.base, PATH, payload)
                    self.assertEqual((code, error["success"]), (400, False))
            self.assertEqual(post(self.base, PATH, EXECUTE, content_type="text/plain")[0], 415)
            self.assertEqual(post(self.base, PATH, b" " * 16385)[0], 413)
            dispatch.assert_not_called()

    def test_auth_protects_progress_and_dispatch(self):
        self.publish()
        with running(make_server(self.reg, "127.0.0.1", 0, token="test-token")) as url:
            for token in (None, "wrong"):
                self.assertEqual(post(url, PATH, EXECUTE, token=token)[0], 401)
                self.assertEqual(get(url, token)[0], 401)
            self.assertEqual(get(url, "test-token"), (200, {"status": "idle"}))
            self.assertEqual(post(url, PATH, {"mode": "pending"}, token="test-token")[0], 200)
        self.robot.navigate_to_pose.assert_not_called()

    def test_progress_and_exclusion_of_parallel_http_and_cli_runs(self):
        self.publish()
        reached, release = Event(), Event()

        def drive(*args, **kwargs):
            if self.robot.navigate_to_pose.call_count == 2:
                reached.set()
                self.assertTrue(release.wait(5))
            return self.drive(*args, **kwargs)

        self.robot.navigate_to_pose.side_effect = drive
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(post, self.base, PATH, EXECUTE)
            try:
                self.assertTrue(reached.wait(3))
                code, progress = get(self.base)
                self.assertEqual((code, progress["status"], progress["refreshed"]), (200, "running", 1))
                self.assertEqual((progress["planned_views"], progress["station_index"]), (3, 5))
                self.assertEqual(post(self.base, PATH, EXECUTE)[0], 429)
                self.assertEqual(self.cli("--all")[1]["status"], "busy")
                self.assertEqual(get(self.base)[1], progress)
            finally:
                release.set()
            code, done = first.result()
        self.assertEqual((code, done["started_at"]), (200, progress["started_at"]))
        self.assertEqual(get(self.base), (200, done))
        self.assertEqual(self.robot.navigate_to_pose.call_count, 3)

    def test_navigation_failure_keeps_partial_report_and_pending_can_resume(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = lambda *a, **kw: (
            {"status": "aborted"} if self.robot.navigate_to_pose.call_count == 2 else self.drive(*a, **kw))
        code, result = post(self.base, PATH, dict(EXECUTE, retry_aborted=False, return_home=True))
        self.assertEqual((code, result["status"], result["success"]), (502, "navigation_failed", False))
        self.assertEqual((result["refreshed"], result["failed_view"]["nav_status"]), (1, "aborted"))
        self.assertEqual(self.robot.navigate_to_pose.call_count, 2)
        self.assertEqual(get(self.base), (200, result))
        code, resumed = post(self.base, PATH, {"mode": "pending", "dry_run": False})
        self.assertEqual((code, resumed["refreshed"]), (200, 2))

    def test_timeout_no_snapshot_and_internal_failure_release_the_slot(self):
        self.publish()
        self.robot.navigate_to_pose.side_effect = TimeoutError("No reply")
        code, result = post(self.base, PATH, EXECUTE)
        self.assertEqual((code, result["success"]), (503, False))
        self.robot.navigate_to_pose.assert_called_once()
        self.robot.navigate_to_pose.side_effect = self.nav
        code, result = post(self.base, PATH, EXECUTE)
        self.assertEqual((code, result["status"], result["success"]), (502, "snapshot_not_refreshed", False))
        for exc, expected in [(RuntimeError("private"), 502), (TypeError("private"), 500)]:
            self.robot.navigate_to_pose.side_effect = exc
            with self.assertLogs("falhv2.interfaces.patrol_api", level="ERROR"):
                code, result = post(self.base, PATH, EXECUTE)
            self.assertEqual((code, result["success"]), (expected, False))
            self.assertNotIn("private", str(result))
        self.robot.navigate_to_pose.side_effect = self.drive
        self.assertEqual(post(self.base, PATH, EXECUTE)[0], 200)
