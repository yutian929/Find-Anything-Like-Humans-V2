"""RGB-only preload, resolution-specific refinement, and complete async frames."""

from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.debug.async_rerun import AsyncRerun
from falhv2.map_maintainer.object_map.instance_mapping.semantics.session import EncoderSession


class StartupTests(TestCase):
    def test_semantic_warmup_respects_detail_switch(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                session = EncoderSession(Mock(), SimpleNamespace(enabled=enabled))
                with patch.object(session, "_create_encoder") as create:
                    session.warmup(np.zeros((16, 20, 3), np.uint8))
                    self.assertEqual(create.call_count, 1 + enabled)
                    self.assertEqual(create.return_value.encode.call_count, 1 + enabled)
                    self.assertTrue(create.return_value.encode.call_args.args[1].any())

    @skipUnless(all(find_spec(x) for x in ("torch", "ultralytics", "transformers")), "Inference dependencies")
    def test_depth_waits_for_real_shape_and_reuses_each_engine(self):
        from falhv2.map_maintainer.object_map.instance_mapping.frontend import pipeline

        with TemporaryDirectory() as tmp:
            engines = {size: str(Path(tmp) / size) for size in ("640x480", "848x480")}
            for path in engines.values():
                Path(path).touch()
            opts = dict(depth=dict(min_m=.1, max_m=7, repaired=True, lingbot_engines=engines),
                        yolo={}, runtime={}, sam2=dict(model_path=tmp),
                        person=dict(enabled=False, overlap_threshold=.2))
            encoder = Mock()
            with patch.object(pipeline, "YOLOEPFDetector") as detector, \
                    patch.object(pipeline, "Sam2BoxSegmenter") as sam, \
                    patch.object(pipeline, "TensorRTDepthRefiner", side_effect=lambda p: object()) as engine:
                detector.return_value.device.type = "cpu"
                front = pipeline.InstancePipeline.prepare(opts, encoder)
                detector.return_value.predict.assert_called_once()
                sam.return_value.predict.assert_called_once()
                encoder.warmup.assert_called_once()
                engine.assert_not_called()
                self.assertEqual(front.refiners, {})
                first = front._depth_refiner(np.empty((480, 848)))
                self.assertIsNot(first, front._depth_refiner(np.empty((480, 640))))
                self.assertIs(first, front._depth_refiner(np.empty((480, 848))))
                with self.assertRaisesRegex(ValueError, "320x240"):
                    front._depth_refiner(np.empty((240, 320)))
                self.assertEqual([c.args[0] for c in engine.call_args_list],
                                 [engines["848x480"], engines["640x480"]])

    @skipUnless(find_spec("torch") and find_spec("open_clip"), "OpenCLIP dependencies")
    def test_incompatible_meta_loader_uses_standard_pretrained_model(self):
        from falhv2.map_maintainer.object_map.instance_mapping.semantics import encoder
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "ViT-B-16-SigLIP2-256"
            directory.mkdir()
            (directory / "open_clip_model.safetensors").touch()
            cfg = dict(custom_text=True, vision_cfg=dict(timm_model_name="vit_base_patch16_siglip_256"))
            with patch.object(encoder, "_bind_siglip2", side_effect=RuntimeError("bad weights")), \
                    patch("open_clip.create_model") as create, self.assertLogs(encoder.__name__, "WARNING"):
                model = encoder._build_clip("model", directory, encoder.torch.device("cuda"), cfg)
            create.assert_called_once_with("model", require_pretrained=True)
            self.assertIs(model, create.return_value)


class AsyncRerunTests(TestCase):
    def test_blocked_writer_skips_whole_frames_and_drains_latest_snapshot(self):
        started, resume = Event(), Event()
        seen = []
        writer = Mock()

        def consume(frame, images, update, scene, timings):
            if not seen:
                started.set()
                if not resume.wait(5):
                    raise TimeoutError("sender was not released")
            t = scene.tracks[1]
            seen.append((frame.index, frame.stamp_ns, int(images.rgb[0]), int(frame.raw_depth[0]),
                         int(images.clouds['repaired'].depth_m[0]), int(images.sam2_masks[0]),
                         int(t.xyz[0]), t.state, t.presence["i"], scene.measured_surface.rgb[0],
                         update.events[0]["i"], timings["rerun_replaced"], current_thread().name))

        writer.log_live.side_effect = consume
        data = np.zeros(1, dtype=np.int32)
        frame = SimpleNamespace(raw_depth=data)
        result = SimpleNamespace(rgb=data, sam2_masks=data, proposals=[],
                                 clouds={"repaired": SimpleNamespace(depth_m=data)})
        track = SimpleNamespace(key="C1", global_id=None, hits=1, geometry_revision=1, box=None,
                                xyz=data, colors=data, presence={}, box_review_reason=None)
        tracker = SimpleNamespace(config=None, tracks={1: track}, measured_surface=SimpleNamespace(xyz=data, rgb=data))
        update = SimpleNamespace(events=[{}])

        def submit(i):
            frame.index, frame.stamp_ns = i, i * 100
            data[:] = i
            track.state = str(i)
            track.presence["i"] = update.events[0]["i"] = i
            sender.log_live(frame, result, update, tracker, {})

        with AsyncRerun(nullcontext(writer)) as sender:
            try:
                submit(1)
                self.assertTrue(started.wait(2))
                submit(2)
                submit(3)
                data[:] = -1
                tracker.tracks.clear()
            finally:
                resume.set()
        self.assertEqual(seen, [(i, i * 100, i, i, i, i, i, str(i), i, i, i, n, "rerun-connect")
                                for i, n in [(1, 0), (3, 1)]])
        self.assertEqual((sender.sent, sender.replaced), (2, 1))
        self.assertFalse(sender._thread.is_alive())
