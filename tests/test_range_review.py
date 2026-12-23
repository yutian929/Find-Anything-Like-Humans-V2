"""Close passes and clipped planes need independent surface and viewpoint evidence."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _fit_box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.publication import FRAGMENT_REASON
from falhv2.map_maintainer.object_map.instance_mapping.mapping.range_review import review_range_fragments
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, _Surface, _View


def surface(offset, plane=False):
    depth = [0.] if plane else np.linspace(-.15, .15, 9)
    grid = np.meshgrid(np.linspace(-.20, .20, 15), np.linspace(-.18, .18, 12), depth)
    xyz = np.array(grid).reshape(3, -1).T + offset
    return _Surface(xyz, np.full_like(xyz, 128, dtype=np.uint8), np.ones(len(xyz), bool))


def track(key, points, observer, first, last, partial=False, clipped=None):
    box = _fit_box(points, 0., partial)
    feature = np.array([1., 0.])
    view = _View(cell_support=np.ones(1, bool), observer=np.array(observer), feature=feature,
                           surface=clipped or points,
                           observation=SimpleNamespace(box=_fit_box(clipped or points, 0., clipped is not None)))
    return Track(key, box, points, first, last, view, global_id=key, hits=12,
                 state="out_of_view", semantic_feature=feature, reference_views=[(1, 0, 2, 5, .8)] * 3)


def review(*tracks, separate=lambda *_: False, masks=None):
    withheld = {}
    review_range_fragments(tracks, 7_000_000_000, separate, withheld, masks)
    return withheld


class RangeReview(unittest.TestCase):
    def setUp(self):
        self.far = track(1, surface((0., .10, .4)), (0., 6., 1.5), 1, 5_000_000_000)
        self.near = track(2, surface((0., 0., .4)), (0., 2., 1.5), 100, 2_000_000_000)

    def test_unique_nested_pass_is_reversible(self):
        a, b = self.far, self.near
        self.assertEqual(review(a, b), {2: FRAGMENT_REASON})
        self.assertEqual(review(a, b, masks={(1, 2)}), {})
        self.assertEqual(review(a, b, separate=lambda *_: True), {})
        self.assertEqual(review(a, b, replace(a, global_id=3, local_track_id=3)), {})
        b.box_review_reason = FRAGMENT_REASON
        self.assertEqual(review(a, b), {2: FRAGMENT_REASON})
        b.state = "present"
        self.assertEqual(review(a, b), {})

    def test_vertical_overlap_is_stable_when_far_view_misses_the_base(self):
        for z in (.514, .516):
            patch = surface((0., .16, z))
            patch.xyz[:, 2] = z + (patch.xyz[:, 2] - z) * (.23 / .30)
            far = track(1, _Surface(patch.xyz, patch.colors, patch.measured), (0., 6., 1.5), 1, 5_000_000_000)
            self.assertEqual(review(far, self.near), {2: FRAGMENT_REASON})

    def test_reject_side_by_side_stacked_and_contact_only_volumes(self):
        for offset in ((.12, 0., .4), (0., .10, .61), (0., .36, .4)):
            far = track(1, surface(offset), (0., 6., 1.5), 1, 5_000_000_000)
            self.assertFalse(review(far, self.near))

    def test_missing_observation_or_motion_vetoes_suppression(self):
        a, b = self.far, self.near
        for bad in (replace(b, last_motion_ns=100), replace(b, first_seen_ns=1),
                    replace(b, semantic_feature=np.array([0., 1.])), replace(b, reference_views=[]),
                    replace(b, support=object()), replace(b, resume_pending=True), replace(b, last_view=a.last_view)):
            self.assertFalse(review(a, bad))


class ClippedPlane(unittest.TestCase):
    def setUp(self):
        bridge = surface((0., .20, 2.3), True)
        self.full = track(1, surface((0., 0., 2.3), True), (0., -3., 1.4), 1, 2_000_000_000,
                          clipped=bridge)
        patch = surface((0., .34, 2.3), True)
        self.end = track(2, patch, (0., -2.6, 1.4), 3_000_000_000, 5_000_000_000,
                         partial=True, clipped=patch)
        self.end.hits = 4

    def test_last_clipped_view_links_disjoint_halves(self):
        self.assertEqual(review(self.full, self.end), {2: FRAGMENT_REASON})

    def test_keep_separate_panels_without_a_continuous_measured_bridge(self):
        a, b = self.full, self.end
        for bad in (replace(a, surface=surface((0., -.50, 2.3), True)),
                    replace(a, last_view=replace(a.last_view, surface=surface((0., -.13, 2.3), True))),
                    replace(a, last_view=replace(a.last_view, observer=np.array([0., -3., 3.]))),
                    replace(a, last_seen_ns=100), replace(a, last_seen_ns=b.first_seen_ns)):
            self.assertFalse(review(bad, b))
        self.assertFalse(review(a, replace(b, box=replace(b.box, partial=False))))
        self.assertFalse(review(a, b, separate=lambda *_: True))


if __name__ == "__main__":
    unittest.main()
