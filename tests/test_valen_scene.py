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

    def test_export_and_media(self):
        from falhv2.valen_scene.dataset import check, export
        self.cli("demo")
        out = self.work / "bundle"
        with self.assertRaises(ValueError):
            export(self.work, out)
        self.cli("build", "--demo", "--out", str(out))
        self.assertEqual(check(out)["sizes"], dict(train=4, val=4, test=4))
        rows = [json.loads(s) for s in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        pos = next(r for r in rows if "region" in r["targets"])
        self.assertEqual(pos["targets"]["region"]["bbox"], [90/640,160/480,180/640,300/480])
        self.assertEqual(pos["request"]["questions"]["present"]["type"], "noul")
        self.assertEqual(pos["request"]["questions"]["visibility"]["type"], "score")
        neg = next(r for r in rows if r["meta"]["query"] == "绿色三角形")
        self.assertNotIn("region", neg["targets"])
        self.assertIn("region", neg["request"]["questions"])
        self.assertEqual(neg["targets"]["present"]["probabilities"]["false"], 1)
        self.assertTrue(all((out/r["meta"]["raw"]).is_file() for r in rows))
        with self.assertRaises(ValueError):
            export(self.work, out, True)
        (out / pos["assets"][0]["path"]).write_bytes(b"bad data")
        with self.assertRaises(ValueError):
            check(out)

    def test_cross_split_leakage_and_skips(self):
        from falhv2.valen_scene.dataset import export
        self.raw.mkdir(exist_ok=True)
        Image.new("RGB", (65, 63), "green").save(self.raw / "img.png")
        for split in ("train", "val"):
            ingest.ingest(self.raw, self.work, split, split, split, ["纸杯", "柜子"], 0)
            directory = self.work / "sessions" / split
            save_json(directory / "labels.json", [dict(index=0, query="纸杯", visibility=0, box=None, crops=[])])
        with self.assertRaisesRegex(ValueError, "同时出现在"):
            export(self.work, self.work / "pack")
        self.assertFalse((self.work / "pack").exists())
        save_json(self.work / "sessions/val/labels.json", [])
        summary = export(self.work, self.work / "pack")
        self.assertEqual(summary["counts"]["train"], {"absent": 1})
        self.assertEqual(summary["sessions"]["train"]["total"], 2)
        self.assertFalse((self.work / "pack/val.jsonl").exists())

    def test_training_plan_and_merge_guards(self):
        from argparse import Namespace
        from unittest.mock import patch
        from falhv2.valen_scene import training
        self.cli("demo")
        repo, base, data, out = [self.work / name for name in ("official", "base", "ds", "job")]
        self.cli("build", "--demo", "--out", str(data))
        save_json(repo / "configs/train/qwen/sft_finetune_lora.json",
                  {"model": {}, "data": {}, "training": {"max_steps": 100}})
        save_json(base / "config.json", dict(model_type="valen_qwen", valen_grounding={"width": 1},
                                            valen_full_attention_mask="bbox_blocks"))
        for name in ("modeling_valen.py", "tokenizer.json", "processor_config.json", "model.safetensors"):
            (base/name).write_text("test fixture", encoding="utf8")
        args = Namespace(repo=repo, base=base, data=data, out=out, smoke=False, execute_training=False,
                         rank=8, epochs=1, tokens=8192, seed=42)
        with self.assertRaisesRegex(ValueError, "演示集"):
            training.train(args)
        args.smoke = True
        # Calling the real CLI without --run must not import any upstream library.
        self.cli("train", "--repo", str(repo), "--base", str(base), "--data", str(data),
                 "--out", str(out), "--smoke")
        with patch.object(training, "execute") as execute:
            training.train(args)
            execute.assert_not_called()
        self.assertEqual(read_json(out / "config.json")["training"]["max_steps"], 1)
        self.assertEqual(read_json(out / "config.json")["training"]["lora_rank"], 8)
        for line in (out / "val-decisions.jsonl").read_text(encoding="utf8").splitlines():
            rec = json.loads(line)
            self.assertNotIn("region", rec["targets"])
            self.assertTrue(Path(rec["assets"][0]["path"]).is_file())
        self.assertIn('"region": {"bbox":', (data / "val.jsonl").read_text(encoding="utf8"))
        with self.assertRaisesRegex(ValueError, "单步"):
            training.merge(Namespace(job=out, out=out / "merged"))
        args.out = self.work / "full"
        args.smoke = False
        # Unit fixture for command construction only, no optimizer or external model.
        with patch.object(training, "check", return_value={"demo": False}):
            training.train(args)
        self.assertNotIn("max_steps", read_json(args.out/"config.json")["training"])
        self.assertEqual(read_json(args.out/"job.json")["commands"][0][:2], ["-m", "valen.train"])
        (args.out/"run/latest").mkdir(parents=True)
        (args.out/"run/latest/checkpoint.pt").write_bytes(b"fixture")
        (args.out/"run/metrics.jsonl").write_text('{"epoch_fraction":0.5}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "epoch"):
            training.merge(Namespace(job=args.out, out=args.out/"merged"))

    def test_score_counts_and_grid(self):
        from falhv2.valen_scene.application import iou, summarize
        self.assertEqual(iou([0, 0, .5, 1], [0, 0, 1, 1]), .5)
        r = dict(stage="inspect", positive=True, present=.65, bbox_confidence=.50,
                 valid_box=True, choice="match", iou=.5)
        rows = [r, dict(r, iou=.3), dict(r, present=.45), dict(r, positive=False, iou=None),
                dict(r, positive=False, iou=None, choice="other"),
                dict(stage="verify", expected="other", choice="uncertain")]
        report = summarize(rows, .65, .5)
        self.assertEqual(report["correct_localization"]["rate"], 1/3)
        self.assertEqual(report["false_alarm"]["rate"], .5)
        self.assertEqual(report["wrong_instance_or_box"], 1)
        self.assertEqual(report["crop_accuracy"]["rate"], 0)
        self.assertEqual(summarize(rows, .4, .5)["correct_localization"]["count"], 2)
        self.assertIsNone(summarize([r], .65, .5)["false_alarm"]["rate"])

    def test_jetson_pipeline_for_rejected_box(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("requires the robot OpenCV environment")
        from falhv2.valen_scene.application import predict
        class Client:
            def inspect(self, frame, q):
                return dict(bbox=[.1,.2,.6,.8], present=.3, bbox_confidence=.6, visibility=1)
            def verify(self, crop, q):
                return "other"
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        rec = dict(group_id="one", meta=dict(query="杯子",stage="inspect"), targets={})
        row = predict(Client(), rec, frame, .65, .5, False)
        self.assertIsNone(row["choice"])
        self.assertEqual(row["bbox_xyxy_px"], [10, 20, 60, 80])
        row = predict(Client(), rec, frame, .65, .5, True)
        self.assertEqual(row["choice"], "other")
        self.assertFalse(row["verified_in_pipeline"])

    def test_zip_import(self):
        import zipfile
        frame = self.raw / "f.npz"
        np.savez_compressed(frame, timestamp_ns=123, rgb=np.zeros((16,32,3), np.uint8),
                            depth_mm=np.full((16,32),1000,np.uint16),
                            intrinsics=np.eye(3), T_map_camera=np.eye(4))
        archive = self.work/"bag.zip"
        with zipfile.ZipFile(archive,"w") as z:
            z.write(frame, "000000005.npz")
        self.cli("ingest", "--source", str(archive), "--session", "run", "--group", "one",
                 "--split", "train", "--queries", "水杯")
        frame = read_json(self.directory/"session.json")["frames"][0]
        self.assertEqual(frame["timestamp_ns"], "123")
        self.assertEqual(frame["width"], 32)
        self.assertTrue((self.directory/frame["geometry"]).exists())
