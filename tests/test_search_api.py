"""Exercise the actual search HTTP interface on ephemeral loopback ports."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from falhv2.interfaces.search_api import make_server


@contextmanager
def running(server):
    with server:
        worker = Thread(target=server.serve_forever, args=(.02,), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def post(base, route, payload, *, token=None, content_type="application/json"):
    body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
    headers = {"Content-Type": content_type}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = urlopen(Request(base + route, data=body, headers=headers), timeout=5)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


class SearchStartupTests(unittest.TestCase):
    def test_cli_health(self):
        with subprocess.Popen([sys.executable, "-m", "falhv2.cli", "api-serve", "--port", "0"],
                              stdout=subprocess.PIPE, text=True) as proc:
            try:
                address = proc.stdout.readline().strip().removeprefix("Search API: ")
                self.assertTrue(address.startswith("http://127.0.0.1:"))
                with urlopen(address + "health", timeout=3) as response:
                    self.assertEqual(json.load(response), {"status": "ok"})
            finally:
                proc.terminate()


class SearchHTTPTests(unittest.TestCase):
    def setUp(self):
        self.registry = Mock()
        self.registry.valen_search.return_value = {"status": "no_snapshots", "match": None}
        self.registry.instant_search.return_value = {"status": "ok", "matched_ids": [], "results": []}
        self.registry.vector_query.return_value = {"status": "ok", "matched_ids": [7]}
        self.server = make_server(self.registry, "127.0.0.1", 0)
        ctx = running(self.server)
        self.base = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_routes_and_parameter_delegation(self):
        query = {"query": "杯子"}
        self.assertEqual(post(self.base, "/v1/visual-search", dict(query, only_views=[[0, 1]])),
                         (200, {**self.registry.valen_search.return_value, "success": False}))
        self.registry.valen_search.assert_called_once_with(**query, only_views=[[0, 1]], export=False)
        vector = dict(query, top_k=3, threshold=.11, use_templates=True, include_absent=True, export=True)
        self.assertEqual(post(self.base, "/v1/vector-search", vector),
                         (200, {**self.registry.vector_query.return_value, "success": True}))
        self.registry.vector_query.assert_called_once_with(**vector)
        single = dict(query, frame_timeout_s=1)
        self.assertEqual(post(self.base, "/v1/instant-search", single),
                         (200, {**self.registry.instant_search.return_value, "success": False}))
        self.registry.instant_search.assert_called_once_with(**single, export=False)

    def test_success_reports_a_match_independently_of_depth_or_candidates(self):
        unlocalized = {"presence": {"localized": False}, "box": {"center": None}}
        cases = [
            ("instant", self.registry.instant_search, {"status": "ok", "results": [unlocalized]}, True),
            ("instant", self.registry.instant_search, {"status": "ok", "results": []}, False),
            ("visual", self.registry.valen_search, {"status": "found_historical",
                                                    "match": {"matched": True, "map_xyz_m_estimate": None}}, True),
            ("visual", self.registry.valen_search, {"status": "not_found_in_snapshots", "match": None}, False),
            ("visual", self.registry.valen_search, {"status": "no_snapshots", "match": None}, False),
            ("vector", self.registry.vector_query, {"status": "ok", "matched_ids": [0]}, True),
            ("vector", self.registry.vector_query, {"status": "ok", "matched_ids": [],
                                                    "results": [{"id": 7, "score": 0.01}]}, False),
        ]
        for route, search, result, expected in cases:
            with self.subTest(route=route, result=result):
                search.return_value = result
                code, data = post(self.base, f"/v1/{route}-search", {"query": "cup"})
                self.assertEqual(code, 200)
                self.assertIs(data.pop("success"), expected)
                self.assertNotIn("success", result)
                self.assertEqual(data, result)

    def test_search_errors_return_false_and_keep_http_error_details(self):
        q = {"query": "cup"}
        code, data = post(self.base, "/v1/instant-search", {"query": ""})
        self.assertEqual(code, 400)
        self.assertIs(data["success"], False)
        self.assertIn("error", data)
        self.registry.instant_search.return_value = {"status": "frame_unavailable", "error": "no fresh frame"}
        code, data = post(self.base, "/v1/instant-search", q)
        self.assertEqual(code, 503)
        self.assertEqual(data["status"], "frame_unavailable")
        self.assertEqual(data["error"], "no fresh frame")
        self.assertIs(data["success"], False)

    def test_validation_precedes_dispatch(self):
        for route, fields in [
            ("instant", {"valen_client_override": 1}), ("instant", {"only_views": []}),
            ("instant", {"predicate_min": .6}), ("instant", {"bbox_min": .7}),
            ("instant", {"threshold": .5}), ("instant", {"frame_timeout_s": 0}),
            ("instant", {"frame_timeout_s": 0}), ("visual", {"only_views": [[0, "1"]]}),
            ("visual", {"predicate_min": .55}), ("visual", {"bbox_min": .01}),
            ("visual", {"query": " "}), ("visual", {"export": "false"}),
            ("vector", {"threshold": 1.1}), ("vector", {"include_candidates": True}),
            ("vector", {"top_k": False}), ("vector", {"endpoint": "invalid"}),
        ]:
            with self.subTest(route=route, fields=fields):
                self.assertEqual(post(self.base, f"/v1/{route}-search", {"query": "cup", **fields})[0], 400)
        for payload in (b"{", b"[]", b"null", b"\xff", b'{"query":"\\ud800"}'):
            self.assertEqual(post(self.base, "/v1/visual-search", payload)[0], 400)
        self.assertEqual(post(self.base, "/v1/vector-search", b"x" * 16385)[0], 413)
        self.assertEqual(post(self.base, "/v1/vector-search", {}, content_type="text/plain")[0], 415)
        self.assertEqual(post(self.base, "/v1/navigate", {})[0], 404)
        self.assertEqual(self.registry.method_calls, [])

    def test_auth_and_binding_policy(self):
        with self.assertRaisesRegex(ValueError, "FALHV2_API_TOKEN"):
            make_server(self.registry, "0.0.0.0", 0)
        with running(make_server(self.registry, "127.0.0.1", 0, token="test-token")) as url:
            for token, code in [(None, 401), ("other", 401), ("test-token", 200)]:
                self.assertEqual(post(url, "/v1/instant-search", {"query": "cup"}, token=token)[0], code)
            self.registry.instant_search.assert_called_once()

    def test_busy_and_unavailable_backends(self):
        q = {"query": "cup"}
        with self.server.searches["/v1/visual-search"][1]:
            code, data = post(self.base, "/v1/instant-search", q)
            self.assertEqual(code, 429)
            self.assertIs(data["success"], False)
            self.assertEqual(post(self.base, "/v1/vector-search", q)[0], 200)
        self.registry.instant_search.return_value = {"status": "frame_unavailable"}
        self.assertEqual(post(self.base, "/v1/instant-search", q)[0], 503)
        self.registry.instant_search.return_value = {"status": "replay_unavailable"}
        self.assertEqual(post(self.base, "/v1/instant-search", q)[0], 409)
        self.registry.vector_query.return_value = {"status": "object_map_offline", "endpoint": "private"}
        code, data = post(self.base, "/v1/vector-search", q)
        self.assertEqual(code, 503)
        self.assertIs(data["success"], False)
        self.assertNotIn("private", str(data))
        self.registry.valen_search.side_effect = ConnectionError("private")
        self.assertEqual(post(self.base, "/v1/visual-search", q)[0], 503)


class SimulatedBackend(BaseHTTPRequestHandler):
    """Serve deterministic Decisions answers and a real empty L3 vector response."""
    def _reply(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        self._reply({"status": "ok"})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/vector_query":
            from falhv2.map_maintainer.object_map.instance_mapping.debug.http import vector_query_response
            from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch

            return self._reply(vector_query_response(LiveSearch(None), data))

        def answers(request):
            if [q["type"] for q in request["questions"]] == ["bbox"]:
                return {"answers": [{"name": "region", "type": "bbox", "bbox": [.25, .25, .75, .75], "confidence": .03}]}
            if [q["type"] for q in request["questions"]] == ["predicate"]:
                name = request["questions"][0]["name"]
                count = len(request["input"][0]["content"])
                if name == "present" and count == 1:
                    return {"answers": [{"name": "present", "type": "predicate", "probability": .54}]}
                if name == "identity" and count == 2:
                    return {"answers": [{"name": "identity", "type": "predicate", "probability": .58}]}
            raise AssertionError("Unexpected Valen questions or image count")
        if self.path.endswith("/batch"):
            self._reply({"responses": [answers(x) for x in data["requests"]]})
        else:
            self._reply(answers(data))


class SearchIntegrationTests(unittest.TestCase):
    def test_l5_through_l4_using_isolated_stream_and_maps(self):
        from falhv2.capabilities.registry import CapabilityRegistry
        from falhv2.map_maintainer.object_map.store import ObjectMapStore
        from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
        from falhv2.robot_adapter.adapters.mock import MockRobotAdapter
        from falhv2.robot_adapter.stream import latest_rgbd_pose

        with TemporaryDirectory() as tmp, running(ThreadingHTTPServer(("127.0.0.1", 0), SimulatedBackend)) as backend:
            registry = CapabilityRegistry()
            registry.cfg["visual-search"].update(endpoint=backend + "/v1/decisions", auto_cuda_fallback=False)
            registry.cfg["vector-search"]["endpoint"] = backend + "/v1/vector_query"
            registry.db_path = Path(tmp) / "object.db"
            registry.snapshot_db_path = Path(tmp) / "snapshot.db"
            registry.snapshots_dir = Path(tmp) / "snapshots"
            registry.outputs_dir = Path(tmp) / "outputs"
            registry.system_config.l2["stream_endpoint"] = f"ipc://{tmp}/source.ipc"
            adapter = MockRobotAdapter(registry.system_config.l2)
            adapter.start()
            try:
                with running(make_server(registry, "127.0.0.1", 0)) as base:
                    q = {"query": "杯子"}
                    code, live = post(base, "/v1/instant-search", q)
                    self.assertEqual(code, 200, live)
                    self.assertIs(live["success"], True)
                    self.assertFalse(registry.snapshot_db_path.exists())
                    self.assertFalse(registry.db_path.exists())
                    self.assertEqual(live["matched_ids"], [-1])
                    self.assertEqual(live["threshold"], .5)
                    self.assertEqual(live["results"][0]["score"], .58)
                    center = live["results"][0]["box"]["center"]
                    self.assertEqual(len(center), 3)
                    code, vector = post(base, "/v1/vector-search", q)
                    self.assertEqual(code, 200, vector)
                    self.assertEqual(set(vector), set(live))
                    self.assertIs(vector["success"], False)
                    self.assertEqual(vector["matched_ids"], [])
                    snapshots = SnapshotMapStore(ObjectMapStore(registry.db_path), registry.snapshot_db_path)
                    anchor = dict(station_index=0, position=[0, 0], observations=[dict(yaw_index=0, yaw_rad=0)])
                    snapshots.publish_anchor_plan({"anchors": [anchor]}, grid_revision_used=1,
                                                  object_revision_used=0, map_id="mock")
                    frame = latest_rgbd_pose(registry.system_config.l2)
                    snapshots.record_snapshot(0, 0, "visit", frame, simulated=True)
                    code, visual = post(base, "/v1/visual-search", q)
                    self.assertEqual(code, 200, visual)
                    self.assertEqual(visual["status"], "found_latest")
                    self.assertIs(visual["success"], True)
                    self.assertNotIn("predicate_min", visual)
                    self.assertNotIn("bbox_min", visual)
                    self.assertEqual(visual["match"]["image_present"], .54)
                    self.assertEqual(visual["match"]["present"], .58)
                    self.assertTrue(visual["match"]["matched"])
                    self.assertEqual(visual["match"]["bbox_confidence"], .03)
                    for key in ("image_present", "bbox_confidence", "bbox_xyxy_px", "present"):
                        self.assertEqual(live["results"][0]["presence"][key], visual["match"][key])
                    self.assertEqual(visual["match"]["map_xyz_m_estimate"], center)
                    self.assertFalse(registry.outputs_dir.exists())
                    code, saved = post(base, "/v1/visual-search", dict(q, export=True))
                    self.assertEqual(code, 200, saved)
                    for key in ("rgb_path", "bbox_path", "crop_path"):
                        self.assertTrue(Path(saved["match"][key]).is_file())
            finally:
                adapter.stop()
