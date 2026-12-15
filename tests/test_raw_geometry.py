"""Raw sensor geometry, including guards for empty pixels and independent objects."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from test_planar_motion import new_face
from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
from falhv2.map_maintainer.object_map.instance_mapping.frontend.observations import select_measured_plane
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, Capture
from falhv2.map_maintainer.object_map.instance_mapping.mapping import planar_motion
from falhv2.map_maintainer.object_map.instance_mapping.mapping.presence import appearance_clearance, clear_after_turn
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import TrackerConfig
from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Observation


def upright():
    rng = np.random.default_rng(91)
    h, v = np.meshgrid(np.linspace(-.5, .5, 32), np.linspace(.2, 1.8, 32))
    xyz = np.column_stack((h.ravel(), rng.normal(4.8, .05, h.size), v.ravel())).astype('f')
    box = Box(xyz.mean(axis=0), np.ptp(xyz, axis=0), 0.)
    return Observation(1, "unknown", .82, box, xyz, rng.integers(0, 256, (len(xyz), 3), dtype=np.uint8),
                       np.arange(len(xyz)), (20, 10, 126, 209))


class RawGeometryTests(unittest.TestCase):
    def test_clearance_after_turn_needs_a_visible_neighborhood(self):
        frame = SimpleNamespace(raw_depth=np.full((64,64),3.,np.float32),person_mask=None,
                                K=np.diag([240.,240.,1.]),T_map_camera=np.eye(4))
        track = SimpleNamespace(last_view=SimpleNamespace(forward=np.array([1.,0.,0.]), observer=np.zeros(3)))
        p = SimpleNamespace(pixels=np.arange(20,44)*64+32, depth=np.full(24,2.))
        def clear():
            return clear_after_turn(track,p,frame,np.ones(24,bool),24,TrackerConfig(protect_distinct_views=True))
        self.assertTrue(clear())
        for z in (2.,0.,np.nan):
            frame.raw_depth[:,34] = z
            self.assertFalse(clear())
        frame.raw_depth.fill(3.)
        frame.person_mask = np.ones((64,64),bool)
        self.assertFalse(clear())
        frame.person_mask = None
        frame.raw_depth[:,34]=2.
        track.last_view.forward = np.array([0.,0.,1.])
        self.assertTrue(clear())
        frame.T_map_camera[0,3] = .6
        self.assertFalse(clear())

    def test_raw_does_not_require_depth_weights(self):
        values = deepcopy(system_config().l3["object_map"])
        values["frontend"]["depth"].update(raw=True, repaired=False)
        values["weights"].pop("lingbot_depth", None)
        self.assertEqual(load_config(values).frontend["depth"]["lingbot_engines"], {})
        for raw, repaired in [(False, False), (True, "false"), (False, True)]:
            values["frontend"]["depth"].update(raw=raw, repaired=repaired)
            with self.assertRaises(ValueError):
                load_config(values)

    def test_select_only_existing_samples(self):
        obs = upright()
        result = select_measured_plane(obs, np.zeros(3))
        self.assertLess(result.box.size[1], .10)
        self.assertGreater(result.box.size[2], 1.55)
        self.assertLess(len(result.xyz), len(obs.xyz))
        np.testing.assert_array_equal(result.colors, obs.colors[result.pixels])
        np.testing.assert_array_equal(result.xyz, obs.xyz[result.pixels])
        self.assertIs(select_measured_plane(obs, [0, 3, 1]), obs)

    def test_raw_pipeline_skips_engine_and_keeps_holes(self):
        from falhv2.map_maintainer.object_map.instance_mapping.frontend import pipeline
        frontend = load_config(system_config().l3["object_map"]).frontend
        frontend["person"]["enabled"] = False
        frontend["depth"].update(raw=True, repaired=False, overlap_inference=True)
        frontend["instance_refinement"]["enabled"] = False
        depth = np.full((60, 80), 2., np.float32)
        depth[24:32, 31:35] = 0.
        depth[32:37, 34:39] = np.nan
        before = depth.copy()
        camera = Camera(np.array([[100.,0.,40.],[0.,100.,30.],[0.,0.,1.]]), np.eye(4), "map")
        capture = Capture(np.zeros((60,80,3), np.uint8), 1, camera, depth)
        mask = np.zeros((1,60,80), bool)
        mask[0,15:47,20:60] = True
        with patch.object(pipeline, "YOLOEPFDetector") as detector, patch.object(pipeline, "Sam2BoxSegmenter") as segmenter:
            detector.return_value.predict.return_value = ([dict(xyxy=[20,15,60,47], score=.9,label='item')], None)
            segmenter.return_value.predict.return_value = (mask, np.array([.9]), {})
            pipe = pipeline.InstancePipeline(frontend)
            with patch.object(pipe, "_submit_refinement", side_effect=AssertionError):
                result = pipe.process(capture, "test")
        self.assertEqual(set(result.clouds), {"raw"})
        self.assertEqual(result.summary["geometry_depth"], "raw")
        self.assertTrue(len(result.cleaned[0].xyz))
        np.testing.assert_array_equal(result.clouds["raw"].pixel_indices, np.flatnonzero(depth > .1))
        np.testing.assert_array_equal(depth,before)

    def test_weak_stationary_rows_do_not_lock_a_partial_turn(self):
        _, motion = new_face()
        residual = np.full((10, 10), .35)
        residual[:3, :5] = 0.
        frame = SimpleNamespace(T_map_camera=np.eye(4))
        with patch.object(planar_motion, "depth_residual", return_value=residual), \
                patch.object(planar_motion, "_sample", return_value=np.ones((80,3))), \
                patch.object(planar_motion, "_score_hinge", return_value=np.eye(1,len(planar_motion._ANGLES),10)[0]):
            reading = planar_motion.measure(motion.face, frame)
            self.assertFalse(reading.stable_remainder)

    def test_small_surface_needs_spread_color_and_depth(self):
        frame = SimpleNamespace(raw_depth=np.full((32,32), 2.),rgb=np.full((32,32,3),140),
                                stamp_ns=1_000_000_000,T_map_camera=np.eye(4))
        track = SimpleNamespace(box=Box(np.zeros(3), np.full(3,.16),0.),support=None,articulation=None,
                                surface=SimpleNamespace(measured_count=36),last_seen_ns=500_000_000,
                                first_negative_ns=None,colors=np.zeros((36,3),np.uint8),
                                last_view=SimpleNamespace(forward=np.array([0.,0.,1.]), observer=np.zeros(3)))
        x,y = np.meshgrid(np.arange(6)*4,np.arange(6)*4)
        proj=SimpleNamespace(rows=np.arange(36),pixels=(y*32+x).ravel(),depth=np.ones(36)*2,
                             cells=(x//8+4*(y//8)).ravel())
        def test(valid, delta):
            return appearance_clearance(track,proj,frame,valid,valid & (delta>.14),delta,TrackerConfig(fast_clearance=True))
        clear = np.full(36,.24)
        clear[::3]=.10
        self.assertIsNotNone(test(np.ones(36,bool), clear))
        self.assertIsNone(test(np.arange(36)<21, clear))
        self.assertIsNone(test(np.ones(36,bool), np.zeros(36)))
        frame.rgb.fill(0)
        self.assertIsNone(test(np.ones(36,bool), clear))

    def test_keep_volume_and_disjoint_layers(self):
        obs = upright()
        for gap in (.20, .50):
            xyz = obs.xyz.copy()
            xyz[::2, 1] += gap
            multi = replace(obs, xyz=xyz)
            self.assertIs(select_measured_plane(multi, np.zeros(3)), multi)

    def test_keep_independent_contents(self):
        sample, motion = new_face()
        motion.side, motion.bands, motion.angle = 1, (5, 10), np.pi/2
        h,z = np.meshgrid(np.linspace(-.47,.47,16),np.linspace(1.03,1.76,16))
        back = np.column_stack((h.ravel(), np.full(z.size,.4), z.ravel()))
        panel = np.column_stack((np.full(z.size,.5),h.ravel()-.5,z.ravel()))
        def composite(points):
            return motion.explains_panel(SimpleNamespace(surface=SimpleNamespace(measured_xyz=points),
                                                        observation=SimpleNamespace(box=sample.box)))
        combined = np.vstack([back,panel])
        self.assertFalse(composite(combined))
        motion.verified = True
        self.assertTrue(composite(combined))
        self.assertFalse(composite(back))
        self.assertFalse(composite(panel))
        self.assertFalse(composite(np.vstack([panel,back[:10]])))
        motion.angle = 0.
        self.assertFalse(composite(combined))
