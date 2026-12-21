"""The dashboard serves a read-only API and never accepts control commands."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from falhv2.interfaces.web.app import make_handler
from falhv2.cli import main as cli_main


class _Snapshots:
    def __init__(self, image):
        self.image = image

    def snapshot_rgb_path(self, station, yaw, slot):
        return self.image if (station, yaw, slot) == (3, 2, "last") else None


class _World:
    def __init__(self, image):
        self.registry = type("Registry", (), {"snapshots": _Snapshots(image)})()

    def read(self):
        return {"grid": None, "objects": {"boxes": []}, "anchors": []}

    def read_cloud(self):
        return {"status": "ok", "points": [[1, 2, 3, 4, 5, 6]]}

    def read_pose(self):
        return {"x": 1, "y": 2, "yaw_rad": 0.5}

    def read_config(self):
        return {"refresh_intervals_s": {"map_refresh_s": 10, "cloud_refresh_s": 30, "pose_refresh_s": 2}}


class DashboardWebTests(unittest.TestCase):
    def test_dashboard_command_prints_url_for_running_service(self):
        health = BytesIO(b'{"status":"ok"}')
        health.status = 200
        output = StringIO()
        with patch("falhv2.cli.urlopen", return_value=health), redirect_stdout(output):
            self.assertEqual(cli_main(["dashboard"]), 0)
        self.assertIn("http://127.0.0.1:18766/", output.getvalue())

    def test_dashboard_command_reports_stopped_service(self):
        error = StringIO()
        with patch("falhv2.cli.urlopen", side_effect=OSError("offline")), redirect_stderr(error):
            self.assertEqual(cli_main(["dashboard"]), 1)
        self.assertIn("bash falhv2.sh up", error.getvalue())

    def test_read_routes_and_reject_control_requests(self):
        with TemporaryDirectory() as tmp:
            image = Path(tmp) / "rgb.png"
            image.write_bytes(b"png-test")
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(_World(image)))
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base + "/") as response:
                    self.assertIn(b'type="module" src="/app.js"', response.read())
                for script in ("/app.js", "/camera.mjs"):
                    with urlopen(base + script) as response:
                        self.assertEqual(response.headers.get_content_type(), "text/javascript")
                        self.assertIn(b"MapCamera", response.read())
                with urlopen(base + "/api/world") as response:
                    self.assertIn(b'"anchors": []', response.read())
                with urlopen(base + "/api/cloud") as response:
                    self.assertIn(b'"points": [[1, 2, 3, 4, 5, 6]]', response.read())
                with urlopen(base + "/api/pose") as response:
                    self.assertIn(b'"yaw_rad": 0.5', response.read())
                with urlopen(base + "/api/config") as response:
                    self.assertIn(b'"cloud_refresh_s": 30', response.read())
                with urlopen(base + "/api/snapshots/3/2/last/rgb") as response:
                    self.assertEqual(response.read(), b"png-test")
                with self.assertRaises(HTTPError) as missing:
                    urlopen(base + "/api/snapshots/3/2/first/rgb")
                self.assertEqual(missing.exception.code, 404)
                with self.assertRaises(HTTPError) as rejected:
                    urlopen(Request(base + "/api/world", data=b"{}", method="POST"))
                self.assertEqual(rejected.exception.code, 405)
            finally:
                server.shutdown()
                server.server_close()
                worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
