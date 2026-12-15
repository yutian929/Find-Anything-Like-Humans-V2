from dataclasses import replace
import unittest

import numpy as np

from test_instance_tracking import capture, front_view, observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.observed_geometry import _views
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import _Surface
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig


class SurfaceRefresh(unittest.TestCase):
    def patch(self, hidden=None):
        """A newly recessed part of an otherwise stationary object."""
        tracker = MapTracker(TrackerConfig(refresh_surfaces=True))
        for i in range(4):
            frame = front_view(i, (-.36, .36), (.05, .74))
            tracker.update(frame)
        track = tracker.tracks[1]
        before = track.xyz.copy()
        view = _views(frame, tracker.config)[0]
        xyz = view.surface.xyz.copy()
        changed = xyz[:, 1] < -.05
        observer = frame.T_map_camera[:3, 3]
        xyz[changed] = observer + 1.09 * (xyz[changed] - observer)
        view = replace(view, surface=_Surface(xyz, view.surface.colors, view.surface.measured))
        raw = np.full_like(frame.raw_depth, 2.)
        raw[:, 104:] = 2.18
        hint = raw.copy()
        person = np.zeros_like(raw, bool)
        if hidden == 'person':
            person[:, 104:] = True
        if hidden == 'unknown':
            raw[:, 104:] = 0.
        if hidden == 'near':
            raw[:, 104:] = 1.2
        if hidden == 'disagree':
            hint[:, 104:] = 2.
        frame = replace(frame, stamp_ns=frame.stamp_ns+500_000_000, raw_depth=raw, depth_hint=hint,
                        person_mask=person)
        tracker._fusion.fuse_surface(track, view, frame)
        return before, track.xyz

    def test_recessed_patch_replaces_only_changed_surface(self):
        before, after = self.patch()
        self.assertGreater(np.mean(before[:, 1] < -.08), .30)
        self.assertGreater(np.mean(after[:, 0] > 2.15), .30)
        self.assertFalse(np.any((after[:, 1] < -.11) & (after[:, 0] < 2.05)))
        self.assertTrue(np.allclose(after[after[:, 1] > 0, 0], 2.))

    def test_missing_or_occluded_ranges_cannot_replace_surface(self):
        for case in ('person', 'near', 'unknown', 'disagree'):
            with self.subTest(case=case):
                before, after = self.patch(case)
                np.testing.assert_allclose(np.sort(before, axis=0), np.sort(after, axis=0))

    def test_compact_vacancy_after_full_occlusion(self):
        for mode in ('empty', 'person', 'unchanged', 'hint_only', 'raw_only', 'view_changed'):
            with self.subTest(mode=mode):
                tracker = MapTracker(TrackerConfig(fast_clearance=True, refresh_surfaces=True, check_thin_removal=False))
                item = observation(1, 0., width=.20)
                for i in range(3):
                    tracker.update(capture(i, [item], 2))
                hidden = capture(3, [], 1.)
                mask = np.ones(hidden.raw_depth.shape, bool)
                tracker.update(replace(hidden, person_mask=mask))
                self.assertEqual(tracker.tracks[1].state, 'occluded')
                frame = capture(4, [], 2. if mode in ('unchanged', 'hint_only') else 3.)
                pose = frame.T_map_camera.copy()
                if mode == 'view_changed':
                    pose[0, 3] += .2
                filled = np.full_like(frame.raw_depth, 2. if mode == 'raw_only' else 3.)
                result = tracker.update(replace(frame, T_map_camera=pose, depth_hint=filled,
                                                person_mask=mask if mode == 'person' else None,
                                                rgb=np.full_like(frame.rgb, 160)))
                self.assertEqual(tracker.tracks[1].state == 'absent', mode == 'empty')
                self.assertEqual(any(e.get('decisive_clearance') for e in result.events), mode == 'empty')
