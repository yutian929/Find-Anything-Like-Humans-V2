"""Independent checks of guidance, provenance and motion protection."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from falhv2.config import load_config as system_config
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
from falhv2.map_maintainer.object_map.instance_mapping.frontend import pipeline
from falhv2.map_maintainer.object_map.instance_mapping.frontend.fusion import fuse_observation
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_geometry import GeometrySettings, clean_instances
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, Capture, project_depth
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.presence import confirmed_background
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import TrackerConfig
from falhv2.map_maintainer.object_map.instance_mapping.models import Observation, Box, Frame


class DualDepthTest(TestCase):
    def setUp(self):
        self.K = np.array([[200., 0, 50.], [0, 200., 40.], [0, 0, 1.]])
        self.pose = np.array([[1.,0,0,0], [0,0,1.,0], [0,-1.,0,1.], [0,0,0,1.]])
        self.raw = np.zeros((80,100), dtype='f')
        self.mask = np.zeros(self.raw.shape, bool)
        self.mask[10:66,20:80] = True
        self.rgb = np.full((*self.raw.shape,3),128,np.uint8)
        self.people = np.zeros(self.raw.shape,bool)
        self.hint = np.full_like(self.raw,3.92)
        y,x = np.mgrid[22:66:2,20:80:2].reshape(2,-1)
        z = (4 + np.random.default_rng(7).uniform(-.035,.035,len(x))).astype('f')
        self.raw[y,x] = z
        xyz = np.column_stack(((x-50)*z/200,z,1-(y-40)*z/200)).astype('f')
        self.obs = Observation(1,'unseen',.90,Box(np.array([0,4,.95],'f'),np.array([1.18,.08,.86],'f'),0.),
                               xyz,self.rgb[y,x],100*y+x,(20,10,80,66))

    def fuse(self):
        return fuse_observation(self.obs,self.raw,self.hint,self.mask,self.people,
                                self.rgb,self.K,self.pose,(.1,7.))

    def test_blind_band_never_becomes_measured_evidence(self):
        raw = self.raw.copy()
        o = self.fuse()
        self.assertGreater(len(o.xyz),len(self.obs.xyz))
        self.assertGreater(o.box.size[2],1.)
        np.testing.assert_array_equal(self.raw,raw)
        extra = o.pixels[len(self.obs.xyz):]
        self.assertTrue(np.all(self.mask.ravel()[extra] & (raw.ravel()[extra]==0)))
        f = Frame(0,0,10,self.K,self.pose,self.rgb,self.raw,self.people,[o],self.hint)
        surface = _views(f,TrackerConfig())[0].surface
        self.assertGreater(surface.measured_count,100)
        self.assertLess(surface.measured_count,len(surface.xyz))

    def test_known_local_offset_does_not_drag_plane(self):
        o = self.fuse()
        self.assertLess(abs(np.median(o.xyz[:,1])-4),.01)
        self.assertLess(np.std(o.xyz[:,1]),np.std(self.obs.xyz[:,1]))
        self.assertLessEqual(np.max(abs(o.xyz[:len(self.obs.xyz),1]-self.obs.xyz[:,1])),.03201)

    def test_protect_person_or_visible_background(self):
        self.people[12,28] = True
        self.assertEqual(len(self.fuse().xyz),len(self.obs.xyz))
        self.people[:] = False
        self.raw[10:22] = 5.
        self.assertEqual(len(self.fuse().xyz),len(self.obs.xyz))

    def test_bad_model_or_discontinuous_band(self):
        self.hint[10:22] = 5.8
        self.assertEqual(len(self.fuse().xyz),len(self.obs.xyz))
        for value in (0.,1.5,6.,np.nan):
            self.hint.fill(value)
            self.assertIs(self.fuse(),self.obs)

    def test_fragmented_mask(self):
        self.mask[10:17] = False
        self.assertEqual(len(self.fuse().xyz),len(self.obs.xyz))

    def test_small_shape_never_changes_raw_samples(self):
        o=self.obs
        self.obs=Observation(1,'unseen',.9,Box(o.box.center,np.array([.15,.10,.13]),.8),
                             o.xyz[:33],o.colors[:33],o.pixels[:33],(20,10,45,35))
        self.hint[:] = self.raw
        result=self.fuse()
        self.assertIsNot(result,self.obs)
        self.assertIs(result.xyz,self.obs.xyz)
        self.people.ravel()[self.obs.pixels[0]]=True
        self.assertIs(self.fuse(),self.obs)
        self.people[:] = False
        self.hint.fill(1.)
        self.assertIs(self.fuse(),self.obs)

    def test_raw_fast_path_and_general_geometry_agree(self):
        rng = np.random.default_rng(55)
        ids=self.mask.astype(np.uint16)
        ids[35:65,45:78]=2
        depth=rng.normal(2.,.012,ids.shape).astype('f')
        depth[35:65,45:78] += .65
        depth[::7,::5] = np.nan
        cam=Camera(self.K,self.pose,'map')
        cloud=project_depth(depth,self.rgb,ids,cam,(.1,7.))
        a,b=[clean_instances(cloud,ids,GeometrySettings(),camera=cam,raw_depth_m=d)
             for d in (depth,depth.copy())]
        self.assertEqual(len(a),2)
        self.assertEqual(len(a),len(b))
        for i,j in zip(a,b):
            np.testing.assert_array_equal(i.xyz,j.xyz)
            self.assertEqual(i.box,j.box)

    def test_partial_then_full_background(self):
        y,x=np.mgrid[20:44:4,20:44:4].reshape(2,-1)
        n=len(x)
        proj=SimpleNamespace(rows=np.arange(n),pixels=100*y+x,depth=np.full(n,2.),
                             cells=x//8+13*(y//8))
        frame=SimpleNamespace(stamp_ns=2_000_000_000,rgb=self.rgb,depth_hint=np.full_like(self.raw,3.))
        old=SimpleNamespace(stamp_ns=1_000_000_000,raw_depth=np.full_like(self.raw,3.),K=self.K,
                            T_map_camera=np.eye(4),person_mask=self.people)
        track=SimpleNamespace(articulation=None,last_seen_ns=0,box=Box(np.zeros(3),np.full(3,.12),0.),
                              xyz=np.column_stack(((x-50)*.01,(y-40)*.01,np.full(n,2.))),
                              presence={'evidence':'insufficient_depth'},colors=np.zeros((n,3),np.uint8))
        def check():
            return confirmed_background(track,proj,frame,old,np.ones(n,bool),np.ones(n),
                                        dict(valid=n,passed=n,changed=n,evidence='color_depth_clearance'),
                                        TrackerConfig(removal_evidence_window_s=6.5))
        self.assertTrue(check())
        old.person_mask[:]=True
        self.assertFalse(check())
        old.person_mask[:]=False
        track.articulation=object()
        self.assertFalse(check())
        track.articulation=None
        old.raw_depth.fill(0)
        self.assertFalse(check())
        old.raw_depth.fill(3.)
        frame.depth_hint.fill(2.)
        self.assertFalse(check())

    def test_frontend_projects_once_and_rejects_invalid_frame(self):
        config=load_config(deepcopy(system_config().l3['object_map'])).frontend
        self.assertTrue(config['depth']['fuse_observations'])
        config['person']['enabled']=False
        config['instance_refinement']['enabled']=False
        raw=np.full_like(self.raw,3.)
        capture=Capture(self.rgb,1,Camera(self.K,self.pose,'map'),raw)
        with patch.object(pipeline,'YOLOEPFDetector') as detector, patch.object(pipeline,'Sam2BoxSegmenter') as segmenter:
            detector.return_value.predict.return_value=([dict(xyxy=[20,10,80,66],score=.9,label='item')],None)
            segmenter.return_value.predict.return_value=(self.mask[None],np.array([.9]),{})
            pipe=pipeline.InstancePipeline(config)
            for z,ok in [(3.01,True),(1.,False)]:
                refiner=SimpleNamespace(finish=lambda _: (np.full_like(raw,z),10.))
                with patch.object(pipe,'_submit_refinement',return_value=(refiner,None)):
                    result=pipe.process(capture,'test')
                self.assertEqual(set(result.clouds),{'raw'})
                self.assertIs(result.clouds['raw'].depth_m,raw)
                self.assertEqual(result.depth_hint is not None,ok)
                self.assertEqual(result.summary['depth_sensor_fallback'],not ok)
