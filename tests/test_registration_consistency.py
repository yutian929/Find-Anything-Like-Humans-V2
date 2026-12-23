"""Geometry updates are stricter than association after a viewpoint change."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.registration_consistency import (
    coarser_repeat, inconsistent_registration, local_reference,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.surface_fusion import SurfaceFusion
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import (
    Track, TrackerConfig, _Surface, _View,
)


def measurement(xyz, observer, partial=False):
    s = _Surface(xyz, np.full(xyz.shape, 100, np.uint8), np.ones(len(xyz), bool))
    return _View(SimpleNamespace(box=_fit_box(s, 0., partial)), s, np.ones(640*480, bool),
                 np.array([1., 0.]), np.array(observer, float), np.array([0., 0., 1.]))


def confirmed(v):
    box = v.observation.box
    return Track(1, box, v.surface, 0, 100, v, state='present', global_id=1,
                 anchor=box, hits=13, semantic_feature=v.feature)


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        x,y = np.meshgrid(np.linspace(-.40,.40,25), np.linspace(-.55,.55,35))
        xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 2.)))
        self.old = measurement(xyz, [0,0,0])
        self.shifted = measurement(xyz + [.11,.21,.15], [1,0,0])
        self.track = confirmed(self.old)
        self.frame = SimpleNamespace(stamp_ns=120, K=np.array([[250.,0,320],[0,250,240],[0,0,1]]),
                                     T_map_camera=np.eye(4), raw_depth=np.ones((480,640)))

    def test_disputed_surface_only_carries_identity_until_overlap_recovers(self):
        t, v = self.track, self.shifted
        fusion = SurfaceFusion(TrackerConfig(refresh_surfaces=True))
        t.free_cells[(5,4,1)] = 2
        self.assertEqual(fusion.fuse_surface(t, v, self.frame), "registration_conflict")
        self.assertIs(t.surface, self.old.surface)
        self.assertIsNone(t.recent_geometry)
        self.assertFalse(t.free_cells)
        t.last_view = v
        self.assertIsNotNone(local_reference(t, v, self.frame, .085))
        self.assertTrue(inconsistent_registration(t, v, .025))
        self.assertFalse(inconsistent_registration(t, self.old, .025))
        fusion.seed_surface(t, self.old)
        self.assertFalse(t.registration_pending)

    def test_unrelated_images_and_stale_local_matches(self):
        t, v = self.track, self.shifted
        t.last_view = v
        t.registration_pending = True
        for other in (replace(v, feature=np.array([0.,1.])), replace(v, cell_support=np.zeros_like(v.cell_support)),
                      self.old):
            self.assertIsNone(local_reference(t, other, self.frame, .085))
        self.frame.stamp_ns = 5_000_000_000
        self.assertIsNone(local_reference(t, v, self.frame, .085))

    def test_overlap_in_either_direction_and_movement(self):
        t = self.track
        for pts in (t.xyz[:140], np.vstack((t.xyz, self.shifted.surface.xyz))):
            self.assertFalse(inconsistent_registration(t, measurement(pts, [1,0,0]), .025))
        for other in (replace(t, settling_geometry=True), replace(t, anchor=replace(t.anchor,partial=True)),
                      replace(t, pending_move=(self.shifted,3)), replace(t,last_view=None)):
            self.assertFalse(inconsistent_registration(other,self.shifted,.025))

    def test_coarser_measurements_do_not_displace_clearer_views_or_block_growth(self):
        points = self.track.xyz*.16
        points[:,2] += np.linspace(-.04,.04,len(points))
        t = confirmed(measurement(points, [-1.,0.,.32]))
        t.reference_views = [(0,0,0,0,.9)]*4
        self.assertTrue(coarser_repeat(t,measurement(points + [.08,0.,0.], [-2.,0.,.32])))
        self.assertFalse(coarser_repeat(t,measurement(points, [-1.,0.,.32])))
        self.assertFalse(coarser_repeat(t,measurement(points, [0.,-2.,.32])))
        self.assertFalse(coarser_repeat(t,measurement(points*[1.,1.5,1.], [-2.,0.,.32])))
        self.assertFalse(coarser_repeat(replace(t,last_motion_ns=5),measurement(points, [-2.,0.,.32])))


class DisputedTests(unittest.TestCase):
    def setUp(self):
        from falhv2.map_maintainer.object_map.instance_mapping.mapping.registration_consistency import DisputedViews
        rng = np.random.default_rng(31)
        pts = rng.uniform((-.42,-.27,1.5), (.42,.27,2.5), size=(600,3))
        v = measurement(pts, [0.,0.,0.])
        v.observation.mask_cells = np.ones(640*480, bool)
        self.body = replace(confirmed(v), registration_pending=True, first_seen_ns=1, last_seen_ns=9)
        self.piece = replace(confirmed(v), first_seen_ns=3, last_seen_ns=8, hits=4, global_id=2,
                             local_track_id=2,state='unknown')
        self.frame = SimpleNamespace(stamp_ns=9, K=np.array([[250.,0,320],[0,250,240],[0,0,1]]),
                                     T_map_camera=np.eye(4), raw_depth=np.ones((480,640)))
        self.review = DisputedViews()

    def run_review(self, separate=False):
        withheld = {}
        self.review.review([self.body, self.piece],self.frame,lambda *_:separate,withheld)
        return set(withheld)

    def test_dispute_must_resolve_and_can_reopen(self):
        self.assertFalse(self.run_review())
        self.body.registration_pending = False
        self.assertEqual(self.run_review(), {2})
        self.piece.last_seen_ns = 11
        self.assertFalse(self.run_review())
        self.body.last_seen_ns = 12
        self.assertFalse(self.run_review())

    def test_proposed_motion_suspends_review_but_confirmed_motion_invalidates_it(self):
        self.run_review()
        self.body.registration_pending = False
        self.assertEqual(self.run_review(), {2})
        self.body.pending_move = (self.body.last_view, 12)
        self.assertFalse(self.run_review())
        self.body.pending_move = None
        self.assertEqual(self.run_review(), {2})
        self.body.last_motion_ns = 14
        self.assertFalse(self.run_review())
        self.assertFalse(self.review.evidence)

    def test_never_collapse_independent_or_transient_tracks(self):
        for change in (dict(last_motion_ns=4),dict(negative_hits=2),dict(pending_move=(None, 10)),
                       dict(hits=18),dict(resume_pending=True)):
            self.setUp()
            self.piece = replace(self.piece, **change)
            self.assertFalse(self.run_review())
            self.body.registration_pending = False
            self.assertFalse(self.run_review())
        self.setUp()
        self.run_review()
        self.body.registration_pending = False
        self.assertFalse(self.run_review(True))
        self.assertFalse(self.run_review())

    def test_no_link_without_same_mask_and_depth(self):
        self.body.last_view.observation.mask_cells[:] = False
        self.run_review()
        self.body.registration_pending = False
        self.assertFalse(self.run_review())
        self.setUp()
        v = self.piece.last_view
        self.piece.last_view = measurement(self.piece.xyz + [0,0,1.2],v.observer)
        self.run_review()
        self.body.registration_pending = False
        self.assertFalse(self.run_review())
