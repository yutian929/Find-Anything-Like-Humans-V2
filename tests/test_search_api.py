"""Exercise the actual search HTTP interface on ephemeral loopback ports."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from falhv2.cli import main
from falhv2.interfaces.search_api import make_server
from falhv2.interfaces.search_history import history_path, read_history, write_record
from falhv2.search_artifacts import search_success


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


class IsolatedHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = patch("falhv2.interfaces.search_history.runtime_root", return_value=Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)


class SearchHTTPTests(IsolatedHistoryTests):
    def setUp(self):
        super().setUp()
        self.registry = Mock()
        self.registry.valen_search.return_value = {"status": "no_snapshots", "match": None, "success": False}
        self.registry.instant_search.return_value = {"status": "ok", "matched_ids": [], "results": [], "success": False}
        self.server = make_server(self.registry, "127.0.0.1", 0)
        ctx = running(self.server)
        self.base = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_routes_and_parameter_delegation(self):
        query = {"query": "杯子"}
        self.assertEqual(post(self.base, "/v1/visual-search", dict(query, only_views=[[0, 1]])),
                         (200, self.registry.valen_search.return_value))
        self.registry.valen_search.assert_called_once_with(**query, only_views=[[0, 1]], export=False)
        single = dict(query, frame_timeout_s=1)
        self.assertEqual(post(self.base, "/v1/instant-search", single),
                         (200, self.registry.instant_search.return_value))
        self.registry.instant_search.assert_called_once_with(**single, export=False)

    def test_vector_search_is_not_exposed_or_logged(self):
        route = "/v1/vector-search"
        self.assertNotIn(route, self.server.searches)
        with self.assertRaises(HTTPError) as error:
            urlopen(self.base + route, timeout=3)
        with error.exception as response:
            self.assertEqual(response.code, 404)
        self.assertEqual(post(self.base, route, {"query": "杯子", "top_k": 3}),
                         (404, {"error": "Unknown endpoint"}))
        self.assertEqual(self.registry.method_calls, [])
        self.assertFalse(history_path().exists())

    def test_history_captures_original_request_and_returned_json_across_restart(self):
        self.registry.instant_search.return_value = {
            "status": "ok", "success": True, "results": [{"label": "蓝杯"}],
            "image_base64": "a" * 600000, "bbox_base64": "b" * 600000,
        }
        cases = [
            ("/v1/visual-search", {"query": "蓝杯", "only_views": [[1, 2]]}),
            ("/v1/visual-search", {"query": "杯子", "export": True}),
            ("/v1/instant-search", {"query": " 蓝杯 ", "mode": "fast", "export": False}),
        ]
        with patch("falhv2.interfaces.search_history.perf_counter", side_effect=[1., 1.125, 2., 2.25, 3., 3.5]):
            responses = [post(self.base, route, payload) for route, payload in cases]
        self.registry.instant_search.assert_called_once_with(query="蓝杯", mode="fast", export=False)
        self.server.shutdown()
        self.server.server_close()
        with running(make_server(self.registry, "127.0.0.1", 0)) as base:
            self.assertEqual(post(base, "/v1/visual-search", {"query": "新请求"})[0], 200)
        summaries = read_history()
        self.assertEqual(len(summaries), 4)
        root = history_path()
        folders = sorted(root.glob("*/*/查看.html"))
        self.assertEqual(len(folders), 4)
        page = (root / "index.html").read_text(encoding="utf-8")
        for path in folders:
            self.assertIn(quote(path.relative_to(root).as_posix()), page)
        instant = folders[2].parent
        self.assertIn("instant-search_蓝杯_命中", instant.name)
        self.assertEqual(json.loads((instant / "request.json").read_text()), cases[2][1])
        self.assertEqual(json.loads((instant / "response.json").read_text()), responses[2][1])
        self.assertEqual(json.loads((instant / "meta.json").read_text())["elapsed_ms"], 500)
        self.assertNotIn("a" * 100, folders[2].read_text(encoding="utf-8"))
        self.assertEqual([r["request"] for r in read_history(limit=1)], [{"query": "新请求"}])
        for index, (endpoint, payload) in enumerate(cases):
            summary = summaries[-1-index]
            self.assertNotIn("response", summary)
            self.assertEqual(summary["request"], payload)
            self.assertEqual(summary["endpoint"], endpoint)
            self.assertIsNotNone(datetime.fromisoformat(summary["started_at"]).tzinfo)
            self.assertEqual(summary["elapsed_ms"], [125, 250, 500][index])
            record, = read_history(call_id=summary["id"])
            self.assertEqual((record["http_status"], record["response"]), responses[index])
            self.assertIs(record["success"], responses[index][1]["success"])
        self.assertEqual(history_path().stat().st_mode & 0o077, 0)
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["search-history", "--limit", "2"]), 0)
        self.assertEqual(json.loads(out.getvalue()), summaries[:2])
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["search-history", "--id", str(summaries[1]["id"])]), 0)
        self.assertEqual(json.loads(out.getvalue())["response"], responses[2][1])

    def test_history_records_public_errors_and_excludes_credentials(self):
        with urlopen(self.base + "/health", timeout=3) as response:
            self.assertEqual(response.status, 200)
        self.assertEqual(post(self.base, "/v1/navigate", {})[0], 404)
        self.assertFalse(history_path().exists())
        route = "/v1/instant-search"
        q = {"query": "杯子"}
        with running(make_server(self.registry, "127.0.0.1", 0, token="valid-secret")) as url:
            rejected = post(url, route, {"query": "not-authorized"}, token="bad-secret")
            invalid = post(url, route, {**q, "token": "body-secret"}, token="valid-secret")
        broken = post(self.base, route, b"{")
        with self.server.searches[route][1]:
            busy = post(self.base, route, q)
        self.registry.instant_search.side_effect = ConnectionError("private backend detail")
        failed = post(self.base, route, q)
        self.registry.instant_search.side_effect = None
        self.registry.instant_search.return_value = {"score": float("nan")}
        with self.assertLogs("falhv2.interfaces.search_api", level="ERROR"):
            bad_result = post(self.base, route, q)
        summaries = read_history()
        self.assertEqual([r["http_status"] for r in summaries], [500, 503, 429, 400, 400, 401])
        self.assertEqual([r["request"] for r in summaries], [q, q, q, None, q, None])
        records = [read_history(call_id=row["id"])[0] for row in reversed(summaries)]
        self.assertEqual([(r["http_status"], r["response"]) for r in records],
                         [rejected, invalid, broken, busy, failed, bad_result])
        self.assertTrue(all(r["success"] is False for r in records))
        stored = b"".join(p.read_bytes() for p in history_path().rglob("*") if p.is_file())
        for secret in ("valid-secret", "bad-secret", "not-authorized", "body-secret", "private backend detail"):
            self.assertNotIn(secret.encode(), stored)

    def test_history_escapes_names_and_html_but_preserves_original_values(self):
        payload = {"query": '../../<script>alert("茶杯")</script>'}
        self.registry.valen_search.return_value = {"success": False, "label": "<script>1</script>"}
        self.assertEqual(post(self.base, "/v1/visual-search", payload)[0], 200)
        root = history_path()
        detail, = root.glob("*/*/查看.html")
        self.assertNotIn("..", detail.parent.name)
        for page in (root / "index.html", detail):
            html = page.read_text(encoding="utf-8")
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;", html)
        self.assertEqual(read_history()[0]["request"], payload)
        self.assertEqual(post(self.base, "/v1/visual-search", {"query": []})[0], 400)
        self.assertEqual(read_history()[0]["request"], {"query": []})

    def test_index_limit_does_not_delete_older_folders_or_repeat_imports(self):
        meta = dict(id=7, started_at="2025-04-15T23:59:59.700+08:00", endpoint="/v1/vector-search",
                    success=False, elapsed_ms=25.5, http_status=200)
        for _ in range(2):
            write_record(meta, {"query": "旧请求"}, '{"success":false}')
        for i in range(50):
            write_record(dict(meta, id=8+i, started_at="2025-04-16T00:00:00.000+08:00"),
                         {"query": "新请求"}, '{"success":false}')
        self.assertEqual(len(read_history(limit=100)), 51)
        self.assertEqual(read_history(limit=1)[0]["id"], 57)
        self.assertEqual(read_history(call_id=7)[0]["request"]["query"], "旧请求")
        index = (history_path() / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("旧请求", index)
        self.assertEqual(index.count('class="row"'), 50)

    def test_concurrent_requests_each_get_one_record(self):
        route = "/v1/visual-search"
        with ThreadPoolExecutor(max_workers=5) as pool:
            replies = list(pool.map(lambda i: post(self.base, route, {"query": str(i)}), range(16)))
        rows = read_history()
        self.assertEqual(len(rows), len(replies))
        self.assertEqual({r["request"]["query"]: r["http_status"] for r in rows},
                         {str(i): code for i, (code, _) in enumerate(replies)})

    def test_history_write_failure_preserves_response(self):
        with patch("falhv2.interfaces.search_history._publish", side_effect=OSError("disk full")), \
                self.assertLogs("falhv2.interfaces.search_history", level="ERROR"):
            reply = post(self.base, "/v1/instant-search", {"query": "杯子"})
        self.assertEqual(reply, (200, self.registry.instant_search.return_value))

    def test_damaged_old_file_does_not_block_new_records(self):
        route = "/v1/instant-search"
        post(self.base, route, {"query": "杯子"})
        old, = history_path().glob("*/*/meta.json")
        old.write_text("{}")
        with self.assertLogs("falhv2.interfaces.search_history", level="WARNING"):
            self.assertEqual(post(self.base, route, {"query": "盘子"})[0], 200)
        index = (history_path() / "index.html").read_text(encoding="utf-8")
        self.assertIn("盘子", index)
        self.assertNotIn("杯子", index)

    def test_success_reports_a_match_independently_of_depth_or_candidates(self):
        unlocalized = {"presence": {"localized": False}, "box": {"center": None}}
        cases = [
            ("instant", self.registry.instant_search, {"status": "ok", "results": [unlocalized]}, True),
            ("instant", self.registry.instant_search, {"status": "ok", "results": []}, False),
            ("visual", self.registry.valen_search, {"status": "found_historical",
                                                    "match": {"matched": True, "map_xyz_m_estimate": None}}, True),
            ("visual", self.registry.valen_search, {"status": "not_found_in_snapshots", "match": None}, False),
            ("visual", self.registry.valen_search, {"status": "no_snapshots", "match": None}, False),
        ]
        for route, search, result, expected in cases:
            with self.subTest(route=route, result=result):
                self.assertIs(search_success(route, result), expected)
                search.return_value = {**result, "success": expected}
                code, data = post(self.base, f"/v1/{route}-search", {"query": "cup"})
                self.assertEqual(code, 200)
                self.assertIs(data.pop("success"), expected)
                self.assertEqual(data, result)

    def test_l4_vector_success_requires_a_match(self):
        self.assertTrue(search_success("vector", {"status": "ok", "matched_ids": [0]}))
        self.assertFalse(search_success("vector", {"status": "ok", "matched_ids": [],
                                                   "results": [{"id": 7, "score": 0.01}]}))

    def test_http_forwards_l4_success_without_recomputing_it(self):
        self.registry.instant_search.return_value = {"status": "ok", "success": True}
        self.assertEqual(post(self.base, "/v1/instant-search", {"query": "cup"}),
                         (200, self.registry.instant_search.return_value))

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
            ("instant", {"mode": "parallel"}), ("instant", {"mode": None}),
            ("instant", {"mode": ["fast"]}), ("instant", {"mode": "FAST"}),
            ("instant", {"threshold": .11}), ("instant", {"mode": "accurate", "threshold": .11}),
            ("instant", {"mode": "fast", "threshold": True}), ("instant", {"mode": "fast", "threshold": 2}),
            ("visual", {"mode": "accurate"}),
            ("instant", {"valen_client_override": 1}), ("instant", {"only_views": []}),
            ("instant", {"predicate_min": .6}), ("instant", {"bbox_min": .7}),
            ("instant", {"threshold": .5}), ("instant", {"frame_timeout_s": 0}),
            ("instant", {"frame_timeout_s": 0}), ("visual", {"only_views": [[0, "1"]]}),
            ("visual", {"predicate_min": .55}), ("visual", {"bbox_min": .01}),
            ("visual", {"query": " "}), ("visual", {"export": "false"}),
            ("visual", {"top_k": 3}), ("instant", {"include_candidates": False}),
        ]:
            with self.subTest(route=route, fields=fields):
                self.assertEqual(post(self.base, f"/v1/{route}-search", {"query": "cup", **fields})[0], 400)
        for payload in (b"{", b"[]", b"null", b"\xff", b'{"query":"\\ud800"}'):
            self.assertEqual(post(self.base, "/v1/visual-search", payload)[0], 400)
        self.assertEqual(post(self.base, "/v1/visual-search", b"x" * 16385)[0], 413)
        self.assertEqual(post(self.base, "/v1/visual-search", {}, content_type="text/plain")[0], 415)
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
            self.assertEqual(post(self.base, "/v1/instant-search", dict(q, mode="accurate"))[0], 429)
            self.assertEqual(post(self.base, "/v1/instant-search", dict(q, mode="fast"))[0], 200)
        with self.server.fast_lock:
            self.assertEqual(post(self.base, "/v1/instant-search", dict(q, mode="fast"))[0], 429)
            self.assertEqual(post(self.base, "/v1/instant-search", q)[0], 200)
        self.registry.instant_search.return_value = {"status": "busy"}
        self.assertEqual(post(self.base, "/v1/instant-search", dict(q, mode="fast"))[0], 429)
        self.registry.instant_search.return_value = {"status": "frame_unavailable"}
        self.assertEqual(post(self.base, "/v1/instant-search", q)[0], 503)
        self.registry.instant_search.return_value = {"status": "replay_unavailable"}
        self.assertEqual(post(self.base, "/v1/instant-search", q)[0], 409)
        self.registry.valen_search.side_effect = ConnectionError("private")
        code, data = post(self.base, "/v1/visual-search", q)
        self.assertEqual(code, 503)
        self.assertIs(data["success"], False)
        self.assertNotIn("private", str(data))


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
            if [q["type"] for q in request["questions"]] == ["predicate", "bbox"]:
                assert [q["name"] for q in request["questions"]] == ["present", "region"]
                assert len(request["input"][0]["content"]) == 1
                return {"answers": [
                    {"name": "region", "type": "bbox", "bbox": [.25, .25, .75, .75], "confidence": .03},
                    {"name": "present", "type": "predicate", "probability": .54},
                ]}
            if [q["type"] for q in request["questions"]] == ["predicate"]:
                name = request["questions"][0]["name"]
                count = len(request["input"][0]["content"])
                if name == "identity" and count == 2:
                    return {"answers": [{"name": "identity", "type": "predicate", "probability": .58}]}
            raise AssertionError("Unexpected Valen questions or image count")
        if self.path.endswith("/batch"):
            self._reply({"responses": [answers(x) for x in data["requests"]]})
        else:
            self._reply(answers(data))


class SearchIntegrationTests(IsolatedHistoryTests):
    def test_snapshot_http_images_follow_the_winner_and_only_checked_views(self):
        import cv2
        import numpy as np
        from falhv2.capabilities.registry import CapabilityRegistry
        from falhv2.capabilities.visual_search.service import _rainbow_box
        from falhv2.map_maintainer.object_map.store import ObjectMapStore
        from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
        from falhv2.robot_adapter.models import CameraIntrinsics, RGBDFrame, pose_2d_to_matrix

        registry = CapabilityRegistry()
        client = Mock(model="test")

        def predictions(*scores):
            return [dict(image_present=p, bbox=[.25, .25, .75, .75], bbox_confidence=.8) for p in scores]

        with TemporaryDirectory() as tmp, patch.object(registry, "_get_valen_client", return_value=client), \
                running(make_server(registry, "127.0.0.1", 0)) as base:
            registry.db_path = Path(tmp) / "object.db"
            registry.snapshot_db_path = Path(tmp) / "snapshot.db"
            registry.snapshots_dir = Path(tmp) / "snapshots"
            registry.outputs_dir = Path(tmp) / "outputs"
            store = SnapshotMapStore(ObjectMapStore(registry.db_path), registry.snapshot_db_path,
                                     registry.snapshots_dir)
            grid = {"map_id": "room", "content_sha256": "grid", "revision": 1}
            for station, number in [(0, 1), (1, 2), (1, 3), (0, 4)]:
                pose = pose_2d_to_matrix(station, 0., 0.)
                rgb = np.full((20, 32, 3), [number, 22, 173], np.uint8)
                frame = RGBDFrame(number, number, rgb, np.ones((20, 32), np.float32),
                                  CameraIntrinsics(32, 20, 20, 20, 16, 10), pose, pose, map_id="room")
                store.record_manual_snapshot(frame, grid)

            def search(only_views=None):
                payload = {"query": "床", "export": False}
                if only_views is not None:
                    payload["only_views"] = only_views
                code, data = post(base, "/v1/visual-search", payload)
                self.assertEqual(code, 200, data)
                self.assertEqual(data["image_type"], "rgb")
                self.assertFalse(registry.outputs_dir.exists())
                return data

            def assert_hit(data, station, slot):
                match = data["match"]
                self.assertEqual((match["station_index"], match["slot"]), (station, slot))
                src = store.snapshot_rgb_path(station, 0, slot)
                self.assertEqual(base64.b64decode(data["image_base64"], validate=True), src.read_bytes())
                marked = base64.b64decode(data["bbox_base64"], validate=True)
                np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(marked, np.uint8), cv2.IMREAD_COLOR),
                                              _rainbow_box(cv2.imread(str(src)), match["bbox_xyxy_px"]))
                for row in data["matches"] + data["checked"]:
                    self.assertNotIn("image_base64", row)
                    self.assertNotIn("bbox_base64", row)

            client.presence_and_locate_batch.return_value = predictions(.99, .51)
            client.verify_pairs_batch.return_value = [.6, .95]
            hit = search()
            self.assertEqual([m["frame_id"] for m in hit["matches"]], [3, 4])
            self.assertTrue(all(m["verification_performed"] for m in hit["matches"]))
            self.assertEqual(hit["match"]["present"], .95)
            client.verify_pairs_batch.assert_called_once()
            assert_hit(hit, 1, "last")
            found, = history_path().glob("*/00000001_*_命中")
            self.assertEqual(json.loads((found / "response.json").read_text()), hit)
            for name, field in (("rgb.png", "image_base64"), ("bbox.png", "bbox_base64")):
                self.assertEqual((found / name).read_bytes(), base64.b64decode(hit[field]))
                self.assertIn(f'src="{name}"', (found / "查看.html").read_text())

            # If every latest candidate loses or ties in verification, start a fresh history pass.
            client.reset_mock()
            client.presence_and_locate_batch.side_effect = [predictions(.9, .8), predictions(.51, .5)]
            client.verify_pairs_batch.return_value = [.5, .49]
            historical = search()
            self.assertEqual(historical["status"], "found_historical")
            assert_hit(historical, 0, "first")
            self.assertEqual([row["matched"] for row in historical["checked"]], [False, False, True, False])
            self.assertEqual([row["verification_performed"] for row in historical["checked"]],
                             [True, True, False, False])
            self.assertEqual(historical["match"]["present"], .51)
            client.verify_pairs_batch.assert_called_once()

            client.presence_and_locate_batch.side_effect = lambda images, _: predictions(*([.1] * len(images)))
            for views, station in [(None, 0), ([[1, 0]], 1)]:
                miss = search(views)
                self.assertEqual(miss["status"], "not_found_in_snapshots")
                self.assertIsNone(miss["bbox_base64"])
                self.assertEqual(base64.b64decode(miss["image_base64"], validate=True),
                                 store.snapshot_rgb_path(station, 0, "last").read_bytes())
            missed, = history_path().glob("*/00000004_*_未命中")
            self.assertTrue((missed / "rgb.png").exists())
            self.assertFalse((missed / "bbox.png").exists())

            empty = search([[9, 0]])
            self.assertEqual(empty["status"], "no_snapshots")
            self.assertIsNone(empty["image_base64"])
            self.assertIsNone(empty["bbox_base64"])

            client.reset_mock()
            client.presence_and_locate_batch.side_effect = [predictions(.5001)]
            single = search([[0, 0]])
            self.assertEqual(single["status"], "found_latest")
            self.assertFalse(single["match"]["verification_performed"])
            self.assertEqual(single["match"]["present"], .5001)
            assert_hit(single, 0, "last")
            client.presence_and_locate_batch.assert_called_once()
            client.verify_pairs_batch.assert_not_called()

    def test_fast_search_through_both_http_servers_uses_only_the_requested_frame(self):
        import cv2
        import msgpack
        import numpy as np
        from falhv2.capabilities.registry import CapabilityRegistry
        from falhv2.capabilities.visual_search.service import _rainbow_box
        from falhv2.map_maintainer.object_map.instance_mapping.debug.http import serve_api
        from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch
        from falhv2.robot_adapter.models import RGBDFrame, CameraIntrinsics

        registry = CapabilityRegistry()
        detector = Mock(spec=["predict"])
        detector.predict.return_value = ([
            {"score": .99, "xyxy": [0, 0, 6, 8]}, {"score": .4, "xyxy": [5.3, 5.1, 14.8, 14.9]},
            {"score": .8, "xyxy": [1, 1, 20, 20]},
        ], {})
        encoder = Mock(spec=["encode", "encode_text"])
        encoder.encode.return_value = np.array([[0., 1.], [.6, .8], [0., 0.]])
        encoder.encode_text.return_value = np.array([[1., 0.]])
        search = LiveSearch(encoder)
        frame = RGBDFrame(123, 456, np.full((20, 20, 3), [7, 5, 3], dtype=np.uint8),
                          np.full((20, 20), 2, dtype=np.float32),
                          CameraIntrinsics(20, 20, 10, 10, 10, 10), np.eye(4), map_id="lab")
        route = "/v1/instant-search"
        q = {"query": "杯子", "mode": "fast"}
        with (serve_api(search, "127.0.0.1", 0, vector_query=True, frame_detector=detector) as l3,
              running(make_server(registry, "127.0.0.1", 0)) as base,
              patch("falhv2.robot_adapter.stream.latest_rgbd_pose", return_value=frame) as capture,
              patch.object(registry, "_get_valen_client", side_effect=AssertionError),
              patch.object(search, "rank_text", side_effect=AssertionError)):
            internal = f"http://127.0.0.1:{l3.server_port}"
            registry.cfg["vector-search"].update(endpoint=internal + "/v1/vector_query", default_threshold=.11)
            code, hit = post(base, route, q)
            self.assertEqual(code, 200, hit)
            self.assertIs(hit["success"], True)
            self.assertEqual(hit["method"], "siglip2_instant")
            self.assertEqual((hit["matched_ids"], hit["threshold"]), ([-1], .11))
            self.assertEqual((hit["eligible_count"], hit["scored_count"]), (3, 2))
            row, = hit["results"]
            self.assertEqual(row["presence"]["bbox_xyxy_px"], [5, 5, 15, 15])
            self.assertEqual(hit["image_type"], "rgb")
            png = base64.b64decode(hit["image_base64"], validate=True)
            np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR),
                                          frame.rgb[:, :, ::-1])
            png = base64.b64decode(hit["bbox_base64"], validate=True)
            np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR),
                                          _rainbow_box(frame.rgb[:, :, ::-1], [5, 5, 15, 15]))
            self.assertEqual(row["presence"]["frame_id"], 123)
            self.assertEqual(row["presence"]["evidence"], "siglip2_frame")
            self.assertNotIn("present", row["presence"])
            self.assertAlmostEqual(row["score"], .6)
            # The right and bottom edges are exclusive. The sampled pixel is (9, 9).
            self.assertEqual(row["box"]["center"], [-.2, -.2, 2.])
            capture.assert_called_once()
            np.testing.assert_array_equal(detector.predict.call_args.args[0], frame.rgb[:, :, ::-1])
            rgb, masks = encoder.encode.call_args.args
            np.testing.assert_array_equal(rgb, frame.rgb)
            self.assertEqual(int(masks[1].sum()), 100)
            encoder.encode_text.assert_called_once_with("杯子")
            frame.depth_m.fill(0)
            code, no_depth = post(base, route, dict(q, threshold=.59))
            self.assertIs(no_depth["success"], True)
            self.assertEqual(no_depth["image_base64"], hit["image_base64"])
            self.assertEqual(no_depth["bbox_base64"], hit["bbox_base64"])
            self.assertFalse(no_depth["results"][0]["presence"]["localized"])
            self.assertIsNone(no_depth["results"][0]["box"]["center"])
            code, miss = post(base, route, dict(q, threshold=row["score"]))
            self.assertEqual((code, miss["success"], miss["results"], miss["matched_ids"]), (200, False, [], []))
            self.assertEqual(miss["image_type"], "rgb")
            self.assertEqual(miss["image_base64"], hit["image_base64"])
            self.assertIsNone(miss["bbox_base64"])
            found, = history_path().glob("*/00000001_*_命中")
            missed, = history_path().glob("*/00000003_*_未命中")
            for folder in (found, missed):
                self.assertEqual((folder / "rgb.png").read_bytes(), base64.b64decode(hit["image_base64"]))
                self.assertIn('src="rgb.png"', (folder / "查看.html").read_text(encoding="utf-8"))
            self.assertEqual((found / "bbox.png").read_bytes(), base64.b64decode(hit["bbox_base64"]))
            self.assertIn('src="bbox.png"', (found / "查看.html").read_text(encoding="utf-8"))
            self.assertFalse((missed / "bbox.png").exists())
            self.assertNotIn('src="bbox.png"', (missed / "查看.html").read_text(encoding="utf-8"))
            detector.predict.return_value = ([], {})
            code, empty = post(base, route, dict(q, threshold=-1))
            self.assertEqual((code, empty["success"], empty["scored_count"]), (200, False, 0))
            self.assertEqual(empty["image_type"], "rgb")
            self.assertEqual(empty["image_base64"], miss["image_base64"])
            self.assertIsNone(empty["bbox_base64"])
            bad = msgpack.packb({"query": "cup", "height": 2, "width": 2, "rgb": b"x"})
            self.assertEqual(post(internal, "/v1/frame_query", bad, content_type="application/msgpack")[0], 400)
            self.assertEqual(post(internal, "/v1/frame_query", q)[0], 400)
            self.assertEqual(post(internal, "/v1/vector_query", b"x" * 16385)[0], 400)
            capture.side_effect = TimeoutError("no new frame")
            code, error = post(base, route, q)
            self.assertEqual((code, error["status"], error["success"]), (503, "frame_unavailable", False))
            self.assertNotIn("image_type", error)
            self.assertNotIn("image_base64", error)
            self.assertNotIn("bbox_base64", error)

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
                    self.assertEqual(live["image_type"], "rgb")
                    for key in ("image_base64", "bbox_base64"):
                        self.assertTrue(base64.b64decode(live[key], validate=True).startswith(b"\x89PNG"))
                    self.assertNotEqual(live["image_base64"], live["bbox_base64"])
                    code, explicit = post(base, "/v1/instant-search", dict(q, mode="accurate"))
                    self.assertEqual((code, explicit["method"]), (200, live["method"]))
                    self.assertEqual(explicit["results"][0]["score"], live["results"][0]["score"])
                    self.assertFalse(registry.snapshot_db_path.exists())
                    self.assertFalse(registry.db_path.exists())
                    self.assertEqual(live["matched_ids"], [-1])
                    self.assertEqual(live["threshold"], .5)
                    hit = live["results"][0]
                    self.assertEqual(hit["presence"]["evidence"], "valen_frame")
                    self.assertEqual((hit["score"], hit["raw_score"], hit["presence"]["present"]), (.54, .54, .54))
                    center = live["results"][0]["box"]["center"]
                    self.assertEqual(len(center), 3)
                    self.assertEqual(post(base, "/v1/vector-search", q)[0], 404)
                    vector = registry.vector_query(**q, export=False)
                    self.assertEqual(set(vector), set(live) - {"image_type", "image_base64", "bbox_base64"})
                    self.assertIs(vector["success"], False)
                    self.assertEqual(vector["matched_ids"], [])
                    snapshots = SnapshotMapStore(ObjectMapStore(registry.db_path), registry.snapshot_db_path)
                    anchor = dict(station_index=0, position=[0, 0], observations=[dict(yaw_index=0, yaw_rad=0)])
                    snapshots.publish_anchor_plan({"anchors": [anchor]}, grid_revision_used=1,
                                                  object_revision_used=0, map_id="mock")
                    empty = registry.valen_search("杯子", export=False)
                    self.assertEqual(empty["status"], "no_snapshots")
                    self.assertIs(empty["success"], False)
                    frame = latest_rgbd_pose(registry.system_config.l2)
                    snapshots.record_snapshot(0, 0, "visit", frame, simulated=True)
                    code, visual = post(base, "/v1/visual-search", q)
                    self.assertEqual(code, 200, visual)
                    self.assertEqual(visual["status"], "found_latest")
                    self.assertIs(visual["success"], True)
                    self.assertNotIn("predicate_min", visual)
                    self.assertNotIn("bbox_min", visual)
                    self.assertEqual(visual["match"]["image_present"], .54)
                    self.assertEqual(visual["match"]["present"], .54)
                    self.assertIs(visual["match"]["verification_performed"], False)
                    self.assertTrue(visual["match"]["matched"])
                    self.assertEqual(visual["match"]["bbox_confidence"], .03)
                    for key in ("image_present", "bbox_confidence", "bbox_xyxy_px"):
                        self.assertEqual(live["results"][0]["presence"][key], visual["match"][key])
                    self.assertEqual(visual["match"]["map_xyz_m_estimate"], center)
                    self.assertFalse(registry.outputs_dir.exists())
                    code, instant = post(base, "/v1/instant-search", dict(q, export=True))
                    self.assertEqual(code, 200)
                    self.assertEqual(instant["image_type"], "rgb")
                    report = json.loads(Path(instant["result_json_path"]).read_text())
                    self.assertEqual(report, instant)
                    bbox = Path(instant["results"][0]["evidence"]["bbox_path"])
                    self.assertEqual(bbox.read_bytes(), base64.b64decode(instant["bbox_base64"], validate=True))
                    code, saved = post(base, "/v1/visual-search", dict(q, export=True))
                    self.assertEqual(code, 200, saved)
                    self.assertIs(saved["success"], True)
                    self.assertEqual(json.loads(Path(saved["result_json_path"]).read_text()), saved)
                    for field, key in (("image_base64", "rgb_path"), ("bbox_base64", "bbox_path")):
                        self.assertEqual(saved[field], visual[field])
                        self.assertEqual(base64.b64decode(saved[field], validate=True),
                                         Path(saved["match"][key]).read_bytes())
                    miss = registry.valen_search("杯子", only_views=[[99, 0]], export=True)
                    self.assertIs(miss["success"], False)
                    self.assertIs(json.loads(Path(miss["result_json_path"]).read_text())["success"], False)
                    for key in ("rgb_path", "bbox_path", "crop_path"):
                        self.assertTrue(Path(saved["match"][key]).is_file())
            finally:
                adapter.stop()
