import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from urllib.error import HTTPError

import numpy as np
from PIL import Image

from falhv2.valen_scene import annotations, geometry, ingest
from falhv2.valen_scene.workspace import read_json, save_json


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.raw = self.work / "raw"
        self.raw.mkdir()
        self.directory = self.work / "sessions" / "run"

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", "-m", "falhv2.valen_scene", "--work",
                               str(self.work), *args], check=True, capture_output=True)

    def test_input_and_split(self):
        for n in range(2):
            Image.new("RGB", (80, 64), "green").save(self.raw / f"{n}.png")
        self.cli("ingest", "--source", str(self.raw), "--session", "run",
                 "--group", "A", "--split", "train", "--queries", "杯子，水瓶,杯子")
        session = read_json(self.directory / "session.json")
        self.assertEqual(session["queries"], ["杯子", "水瓶"])
        self.assertEqual(len(session["frames"]), 1)
        for name, split in [("../bad", "train"), ("run", "train"), ("second", "test")]:
            with self.assertRaises(ValueError):
                ingest.ingest(self.raw, self.work, name, "A", split, ["杯子"], 0)

    def test_projection(self):
        for i, depth in enumerate((1000, 1000, 0, 500)):
            pose = np.eye(4)
            pose[0, 3] = .1 if i else 0.
            np.savez(self.raw / f"{i}.npz", rgb=np.zeros((50, 60, 3), np.uint8),
                     timestamp_ns=i, depth_mm=np.full((50, 60), depth, np.uint16),
                     intrinsics=np.array([[100, 0, 30], [0, 100, 25], [0, 0, 1]]), T_map_camera=pose)
        ingest.ingest(self.raw, self.work, "run", "A", "train", ["杯子"], 0)
        frames = read_json(self.directory / "session.json")["frames"]
        def project(i):
            return geometry.hint(self.directory, frames, 0, i, [25, 20, 36, 31])
        self.assertEqual(project(1), [20, 25])
        self.assertIsNone(project(2))
        self.assertIsNone(project(3))

    def test_label_api(self):
        self.cli("demo")
        server = annotations.make_server(self.work, 0)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        def request(path, row=None, origin=url):
            body = json.dumps({"row": row}).encode() if row else None
            req = urllib.request.Request(url+path+"?session=demo-train", data=body,
                                         headers={"Content-Type": "application/json", "Origin": origin})
            with urllib.request.urlopen(req, timeout=3) as response:
                return response.read()
        self.assertIn(b"canvas", request("/"))
        row = json.loads(request("/api/session"))["labels"][0]
        row["visibility"] = 1
        request("/api/label", row)
        self.assertEqual(json.loads(request("/api/session"))["labels"][-1], row)
        with self.assertRaises(HTTPError):
            request("/api/label", row, "http://example.com")
        row["box"] = [-1, 2, 77, 123]
        with self.assertRaises(HTTPError):
            request("/api/label", row)
        row.update(visibility=0, box=None)
        with self.assertRaises(HTTPError):
            request("/api/label", row)
        self.assertEqual(len(json.loads(request("/api/session"))["labels"]), 2)
