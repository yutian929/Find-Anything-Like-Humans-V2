"""Exercise the actual snapshot and drawing paths without an SDK session or a viewer."""

from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.config import RerunOptions, ViewOptions
from falhv2.map_maintainer.object_map.instance_mapping.debug.async_rerun import AsyncRerun, _snapshot
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, project_depth
from falhv2.map_maintainer.object_map.instance_mapping.mapping.planar_motion import published_cloud
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Update
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame


class SnapshotTests(TestCase):
    def setUp(self):
        raw = np.ones((4, 5), dtype=np.float32)
        self.rgb = np.full((*raw.shape, 3), 70, dtype=np.uint8)
        self.frame = Frame(0, 10, 1000, np.eye(3), np.eye(4), self.rgb, raw, None, [], raw + 0.25)
        self.camera = Camera(self.frame.K, self.frame.T_map_camera, "map")
        self.result = SimpleNamespace(rgb=self.rgb, sam2_masks=np.empty((0, *raw.shape), dtype=bool),
                                      proposals=[], clouds={"raw": self.cloud(raw)}, summary={},
                                      depth_hint=self.frame.depth_hint)
        self.tracker = SimpleNamespace(tracks={}, measured_surface=None, config=SimpleNamespace(review_large_boxes=True))

    def cloud(self, depth):
        return project_depth(depth, self.rgb, np.zeros_like(depth, dtype=int), self.camera, (0.1, 7.0))

    def packet(self):
        return _snapshot(self.frame, self.result, Update(), self.tracker, {})

    def opening(self):
        body = np.array([[0., 0., 1.], [1., 0., 1.]])
        colors = np.full((2, 3), 20, dtype=np.uint8)
        part = dict(center_m=[0., 0., 1.], size_m=[1., 1., 1.], yaw_rad=0.4)
        motion = SimpleNamespace(side=1, angle=0.4, interior=(body + 1., colors + 10),
                                 as_dict=lambda: {"geometry": part})
        t = SimpleNamespace(key="G1", label="cabinet", state="present", global_id=1, hits=4,
                            geometry_revision=2, box=Box(np.zeros(3), np.ones(3), 0.),
                            xyz=body, colors=colors, articulation=motion,
                            presence={"evidence": "seen"}, box_review_reason=None)
        self.tracker.tracks[1] = t
        return t

    def test_fusion_keeps_raw_cloud_and_one_independent_hint(self):
        p = self.packet()
        self.assertEqual(set(p.images.clouds), {"raw"})
        self.assertIs(p.images.depth_hint, p.frame.depth_hint)
        self.assertIs(p.images.clouds["raw"].depth_m, p.frame.raw_depth)
        self.frame.depth_hint.fill(88)
        self.frame.raw_depth.fill(99)
        np.testing.assert_array_equal(p.frame.depth_hint, 1.25)
        np.testing.assert_array_equal(p.frame.raw_depth, 1.)

    def test_open_interior_is_copied_once_and_closing_drops_it(self):
        # Exercise the independent track bug even on the legacy depth path.
        self.result.clouds["repaired"] = self.cloud(self.frame.depth_hint)
        t = self.opening()
        expected = published_cloud(t)
        p = self.packet()
        t.articulation.interior[0].fill(42)
        t.articulation.interior[1].fill(43)
        t.articulation.angle = 0
        t.presence.clear()
        track = p.scene.tracks[1]
        self.assertEqual((track.label, track.presence["evidence"]), ("cabinet", "seen"))
        self.assertFalse(hasattr(track, "articulation"))
        for got, want in zip(published_cloud(track), expected):
            np.testing.assert_array_equal(got, want)
        self.assertEqual(len(self.packet().scene.tracks[1].xyz), len(t.xyz))

    def test_legacy_repaired_cloud_is_preferred_when_both_projected(self):
        self.result.clouds["repaired"] = self.cloud(self.frame.raw_depth + 2)
        p = self.packet()
        self.assertEqual(set(p.images.clouds), {"repaired"})
        np.testing.assert_array_equal(p.images.clouds["repaired"].depth_m, 3.)

    def test_connect_shutdown_reports_lost_viewer_and_releases_stream(self):
        from falhv2.map_maintainer.object_map.instance_mapping.debug.rerun_visualizer import RerunVisualizer

        writer = RerunVisualizer("unused.rrd", options=RerunOptions(mode="connect"))
        writer.stream = Mock()
        writer.stream.flush.side_effect = RuntimeError("gRPC connection gracefully disconnected")
        with self.assertLogs(RerunVisualizer.__module__, level="WARNING") as logs:
            writer.__exit__(None, None, None)
        self.assertIn("before final flush", logs.output[0])
        writer.stream.disconnect.assert_called_once_with()
        writer.stream.flush.side_effect = RuntimeError("unexpected SDK failure")
        with self.assertRaisesRegex(RuntimeError, "unexpected SDK failure"):
            writer.__exit__(None, None, None)
        self.assertEqual(writer.stream.disconnect.call_count, 2)

    def writer(self):
        # Skip construction of a real RecordingStream. Only SDK primitives are mocked.
        from falhv2.map_maintainer.object_map.instance_mapping.debug.live_rerun import LiveRerun
        w = LiveRerun.__new__(LiveRerun)
        w.options = RerunOptions(mode="off", diagnostics=True, scene_every=1, scene_stride=1)
        w.views = ViewOptions(rgb=False, sam2=False, yoloe=False)
        w.frame_count, w.logged, w.point_radius_m = 0, {}, w.views.point_radius_m
        w.rr, w.stream = Mock(), Mock()
        w.rr.DepthImage.side_effect = lambda z, **kw: ("depth", z)
        w.rr.Points3D.side_effect = lambda xyz, **kw: ("points", xyz)
        w.rr.Clear.side_effect = lambda **kw: ("clear", None)
        return w

    @skipUnless(find_spec("torch"), "Live image utilities require PyTorch")
    def test_worker_renders_fused_depth_interior_and_diagnostics(self):
        t = self.opening()
        w = self.writer()
        with AsyncRerun(nullcontext(w)) as sender:
            sender.log_live(self.frame, self.result, Update(), self.tracker, {})
        self.assertEqual(sender.sent, 1)
        self.assertFalse(sender._thread.is_alive())
        logs = {c.args[0]: c.args[1] for c in w.stream.log.call_args_list}
        np.testing.assert_array_equal(logs["/camera/repaired_depth"][1], self.frame.depth_hint)
        np.testing.assert_array_equal(logs["/map/context"][1], self.result.clouds["raw"].xyz)
        np.testing.assert_array_equal(logs["/map/globals/G1/surface"][1], published_cloud(t)[0])
        self.assertIn("/map/globals/G1/part", logs)
        self.assertIn("/status/evidence", logs)
        self.assertTrue(any("cabinet" in c.args[0] for c in w.rr.TextDocument.call_args_list))

    @skipUnless(find_spec("torch"), "Live image utilities require PyTorch")
    def test_same_writer_replaces_open_surface_on_closure(self):
        w = self.writer()
        t = self.opening()
        for opened in (True, False):
            if not opened:
                t.articulation.angle = 0
                t.articulation.side = 0
                t.geometry_revision += 1
                self.frame = replace(self.frame, index=1)
            p = self.packet()
            w.stream.reset_mock()
            w.log_live(p.frame, p.images, p.update, p.scene, p.timings)
            logs = {c.args[0]: c.args[1] for c in w.stream.log.call_args_list}
            np.testing.assert_array_equal(logs["/map/globals/G1/surface"][1], published_cloud(t)[0])
            if not opened:
                self.assertEqual(logs["/map/globals/G1/part"][0], "clear")

    @skipUnless(find_spec("torch"), "Live image utilities require PyTorch")
    def test_transition_to_raw_or_rejected_depth_clears_old_image(self):
        w = self.writer()
        raw = self.result.clouds["raw"]
        repaired = self.cloud(self.frame.raw_depth + 2.)
        self.frame = replace(self.frame, depth_hint=None)
        self.result.depth_hint = None
        for clouds, fallback, expected in [
            ({"repaired": repaired}, False, "depth"),
            ({"raw": raw}, False, "clear"),
            ({"repaired": repaired}, True, "clear"),
            ({"raw": raw}, True, "clear"),
            ({}, False, "clear"),
        ]:
            with self.subTest(keys=list(clouds), fallback=fallback):
                self.result.clouds = clouds
                self.result.summary = {"depth_sensor_fallback": fallback}
                p = self.packet()
                w.stream.reset_mock()
                w.log_live(p.frame, p.images, p.update, p.scene, p.timings)
                logs = {c.args[0]: c.args[1] for c in w.stream.log.call_args_list}
                self.assertEqual(logs["/camera/repaired_depth"][0], expected)
                self.assertEqual(logs["/map/context"][0], "points" if clouds else "clear")
                if expected == "depth":
                    np.testing.assert_array_equal(logs["/camera/repaired_depth"][1], repaired.depth_m)
