from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.config import RerunOptions, ViewOptions
from falhv2.map_maintainer.object_map.instance_mapping.storage.snapshot import write_snapshot
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import Update
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import SnapshotSearch, TOP_TWO_COSINE


class ReplayTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch") and find_spec("rerun"), "Requires optional PyTorch and Rerun")
    def test_promotion_and_absence_clear_live_layers(self):
        from falhv2.map_maintainer.object_map.instance_mapping.debug.live_rerun import LiveRerun

        xyz = np.asarray([[1.2, -0.2, 0.4], [1.2, 0.2, 0.7]], dtype=np.float32)
        colors = np.asarray([[160, 90, 180], [110, 140, 100]], dtype=np.uint8)
        partial = Box(np.asarray([1.2, 0, 0.55]), np.asarray([0.2, 0.4, 0.3]), 0.3, True)
        observation = Observation(1, "chair", 0.8, partial, xyz, colors, np.asarray([12, 13]), (4, 3, 17, 13))
        pose = np.asarray([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1], [0, 0, 0, 1]])
        frame = Frame(5, 105, 1_662_841_000_000_000_000, np.asarray([[20, 0, 10], [0, 20, 8], [0, 0, 1]]),
                      pose, np.zeros((16, 20, 3), dtype=np.uint8), np.full((16, 20), 1.2, dtype=np.float32),
                      None, [observation])
        track = SimpleNamespace(key="C1", global_id=None, state="candidate", label="chair", hits=1,
                                box=partial, xyz=xyz, colors=colors, geometry_revision=1, features=[],
                                feature_confidences=[], last_seen_ns=frame.stamp_ns, presence={})
        tracker = SimpleNamespace(tracks={1: track})
        depth_cloud = SimpleNamespace(xyz=xyz, rgb=colors, pixel_indices=np.asarray([12, 13]), depth_m=frame.raw_depth)
        result = SimpleNamespace(rgb=frame.rgb, clouds={"repaired": depth_cloud}, proposals=[],
                                 sam2_masks=np.empty((0, *frame.raw_depth.shape), dtype=bool))

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            path = output / "scene.rrd"
            visualizer = LiveRerun(path, options=RerunOptions(mode="save", diagnostics=True), views=ViewOptions())
            with visualizer as writer, mock.patch.object(writer.stream, "log", wraps=writer.stream.log) as log:
                timings = {"frame_before_rerun": 530.0, "frontend_wall": 400.0, "yolo": 60.0,
                           "sam2_encoder": 100.0, "sam2_decoder": 50.0,
                           "lingbot": 160.0, "lingbot_wait": 15.0,
                           "instance_geometry": 80.0, "tracking": 30.0}
                with mock.patch.object(writer.rr, "TextDocument", wraps=writer.rr.TextDocument) as document:
                    writer.log_live(frame, result, Update(assignments={1: "C1"}), tracker, timings)
                    status = document.call_args.args[0]
                for label in ("Frame before Rerun 530.0 ms", "Front end 400.0 ms", "Rerun enqueue",
                              "YOLOE 60.0 ms", "SAM2 encoder 100.0 ms", "SAM2 decoder 50.0 ms",
                              "LingBot GPU (overlapped) 160.0 ms", "LingBot wait 15.0 ms",
                              "3D geometry 80.0 ms", "Tracking 30.0 ms"):
                    self.assertIn(label, status)
                self.assertNotIn("TextRegion detail", status)
                self.assertTrue(any(call.args[0] == "/map/candidates/C1/dashes" for call in log.call_args_list))
                self.assertTrue(any(call.args[0] == "/camera/raw_depth" for call in log.call_args_list))

                track.key, track.global_id, track.state = "G1", 1, "present"
                track.features.append(np.asarray([0.0, 1.0], dtype=np.float32))
                track.feature_confidences.append(0.75)
                frame = replace(frame, index=10, stamp_ns=frame.stamp_ns + 200_000_000)
                writer.log_live(frame, result, Update(assignments={1: "G1"}), tracker, {})
                self.assertTrue(any(call.args[0] == "/map/candidates/C1" for call in log.call_args_list))
                surfaces = sum(call.args[0] == "/map/globals/G1/surface" for call in log.call_args_list)
                self.assertEqual(surfaces, 1)

                track.box = replace(track.box, partial=False)
                track.geometry_revision += 1
                frame = replace(frame, index=15, stamp_ns=frame.stamp_ns + 200_000_000)
                writer.log_live(frame, result, Update(assignments={1: "G1"}), tracker, {})
                surfaces = sum(call.args[0] == "/map/globals/G1/surface" for call in log.call_args_list)
                self.assertEqual(surfaces, 1)
                self.assertTrue(any(call.args[0] == "/map/globals/G1/box" for call in log.call_args_list))

                track.state = "absent"
                frame = replace(frame, index=20, stamp_ns=frame.stamp_ns + 200_000_000, observations=[])
                writer.log_live(frame, result, Update(events=[{"type": "state", "track": "G1", "state": "absent"}]),
                                tracker, {})
                self.assertTrue(any(call.args[0] == "/map/globals/G1" for call in log.call_args_list))
                self.assertTrue(any(call.args[0] == "/map/history/G1/surface" for call in log.call_args_list))

            self.assertGreater(path.stat().st_size, 1_000)
            write_snapshot(output, tracker)
            saved = json.loads((output / "map.json").read_text(encoding="utf-8"))
            record = saved["instances"][0]
            self.assertEqual(record["state"], "absent")
            with np.load(output / saved["arrays"]) as arrays:
                np.testing.assert_array_equal(arrays[record["xyz"]], xyz)
                np.testing.assert_array_equal(arrays[record["rgb"]], colors)
                np.testing.assert_array_equal(arrays[record["features"]], [[0.0, 1.0]])
                np.testing.assert_array_equal(arrays[record["feature_confidences"]], [0.75])

            del track.feature_confidences
            legacy_copy = output / "without_confidence"
            legacy_copy.mkdir()
            record = write_snapshot(legacy_copy, tracker)["instances"][0]
            self.assertNotIn("feature_confidences", record)
            legacy_search = SnapshotSearch(legacy_copy)
            self.assertEqual(legacy_search.text_method, TOP_TWO_COSINE)
            np.testing.assert_array_equal(legacy_search.index.features[1], [[0, 1]])

            with LiveRerun(output / "compact.rrd", options=RerunOptions(mode="save"), views=ViewOptions()) as writer:
                with mock.patch.object(writer.stream, "log", wraps=writer.stream.log) as log:
                    writer.log_live(frame, result, Update(), tracker, {})
                    paths = {call.args[0] for call in log.call_args_list}
                self.assertTrue({"/camera/rgb", "/camera/raw_depth", "/status/update"}.issubset(paths))
                self.assertFalse(any(path.startswith("/map/history") for path in paths))
                self.assertNotIn("/status/evidence", paths)


if __name__ == "__main__":
    unittest.main()
