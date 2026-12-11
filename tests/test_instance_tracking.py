from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.box_review import large_clear_volume, weak_box_support
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import box_corners
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import (
    MapTracker, TrackerConfig, Update, _Surface, _projections, _views,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.support import support_cleared, support_footprint


K = np.array([[150, 0, 100], [0, 150, 100], [0, 0, 1]], dtype=np.float32)
CAMERA = np.eye(4)
RGB = np.zeros((200, 200, 3), dtype=np.uint8)
FRONT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.83], [0, 0, 0, 1]], dtype=float)


def observation(local_id, center_x, *, z=2.0, width=0.4, partial=False, feature=None):
    axis = np.linspace(-width / 2, width / 2, 16)
    grid_x, grid_y = np.meshgrid(axis, axis)
    xyz = np.column_stack((grid_x.ravel() + center_x, grid_y.ravel(), np.full(grid_x.size, z)))
    pixels = np.rint(xyz @ K[:2].T / xyz[:, 2, None]).astype(int)
    left, top = pixels.min(axis=0)
    right, bottom = pixels.max(axis=0) + 1
    box = Box(np.array([center_x, 0, z]), np.array([width, width, 0.01]), 0.0, partial)
    return Observation(local_id, "object", 1.0, box, xyz, np.zeros_like(xyz, dtype=np.uint8),
                       pixels[:, 1] * RGB.shape[1] + pixels[:, 0],
                       (left, top, right, bottom), feature)


def capture(index, observations, depth, pose=CAMERA):
    raw = np.full(RGB.shape[:2], depth, dtype=np.float32)
    return Frame(index, index, (index + 1) * 200_000_000, K, pose, RGB, raw, None, observations)


def with_extension(item, left, right, height):
    x, y = np.meshgrid(np.linspace(left, right, 11), np.linspace(-height / 2, height / 2, 7))
    xyz = np.vstack((item.xyz, np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 2.0)))))
    uv = np.rint(xyz @ K[:2].T / xyz[:, 2, None]).astype(int)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0) + 1
    return replace(item, xyz=xyz, colors=np.zeros_like(xyz, dtype=np.uint8),
                   box=Box((lo + hi) / 2, np.maximum(hi - lo, 0.01), 0.0),
                   pixels=uv[:, 1] * RGB.shape[1] + uv[:, 0], mask_bbox=(u0, v0, u1, v1))


def with_depth_layer(first, second):
    xyz = np.concatenate((first.xyz, second.xyz))
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    a, b = first.mask_bbox, second.mask_bbox
    return replace(first, xyz=xyz, colors=np.concatenate((first.colors, second.colors)),
                   pixels=np.concatenate((first.pixels, second.pixels)),
                   box=Box((low + high) / 2, np.maximum(high - low, 0.01), first.box.yaw),
                   mask_bbox=(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))


def flat_support(local_id, width, *, partial=True, offset=0.0):
    x, y = np.meshgrid(np.linspace(-0.24, 0.24, 21), offset + np.linspace(-width / 2, width / 2, 19))
    xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 2.0)))
    uv = np.rint(xyz @ K[:2].T / xyz[:, 2, None]).astype(int)
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0) + 1
    return Observation(local_id, "support", 1.0,
                       Box(np.array([0, offset, 2]), np.array([0.48, width, 0.03]), 0.0, partial),
                       xyz, np.tile(np.array([[70, 105, 80]], dtype=np.uint8), (len(xyz), 1)),
                       uv[:, 1] * RGB.shape[1] + uv[:, 0], (u0, v0, u1, v1))


def front_view(index, width, height, *, distance=2.0, thickness=0.0, partial=False, background=3.0):
    """A standing surface with an optional top, projected from floor height."""
    y, z = np.meshgrid(np.linspace(*width, 31), np.linspace(*height, 23))
    xyz = np.column_stack((np.full(y.size, distance), y.ravel(), z.ravel()))
    if thickness:
        x, y = np.meshgrid(np.linspace(distance, distance + thickness, 9), np.linspace(*width, 31))
        xyz = np.vstack((xyz, np.column_stack((x.ravel(), y.ravel(), np.full(x.size, height[1])))))
    optical = (xyz - FRONT[:3, 3]) @ FRONT[:3, :3]
    u, v = np.rint(optical @ K[:2].T / optical[:, 2, None]).astype(np.intp).T
    pixels = v * RGB.shape[1] + u
    raw = np.full(RGB.shape[:2], background, dtype=np.float32)
    np.minimum.at(raw.ravel(), pixels, optical[:, 2])
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    box = Box((lo + hi) / 2, np.maximum((hi - lo)[[1, 0, 2]], 0.01), np.pi / 2, partial)
    colors = np.tile(np.array([[104, 121, 129]], dtype=np.uint8), (len(xyz), 1))
    view = Observation(1, "object", 1.0, box, xyz, colors, pixels,
                       (int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1))
    return Frame(index, index, (index + 1) * 250_000_000, K, FRONT, RGB, raw, None, [view])


class TrackingTests(unittest.TestCase):
    def test_two_independent_measured_views_can_confirm_after_deadline(self):
        for partial, depth, interval, deadline, published in (
                (False, 2., 1., .75, True), (False, 2., .25, .75, False),
                (True, 2., 1., .75, False), (False, 0., 1., .75, False),
                (False, 2., 1., None, False)):
            with self.subTest(partial=partial, depth=depth, interval=interval, deadline=deadline):
                tracker = MapTracker(TrackerConfig(confirm_deadline_s=deadline))
                obs = observation(1, 0., partial=partial)
                for i in range(2):
                    frame = replace(capture(i, [obs], depth), stamp_ns=int((1+i*interval)*1e9))
                    tracker.update(frame)
                self.assertEqual(any(t.global_id is not None for t in tracker.tracks.values()), published)

    def test_large_box_review_needs_repeated_free_space_and_weak_shape(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(capture(index, [observation(1, 0.)], 2.))
        track = tracker.tracks[1]
        box = Box(np.array([0., 0., 4.]), np.array([3., 2., 2.]), 0.)
        corners = box_corners(box)
        corner_clusters = np.vstack((corners - 0.01, corners + 0.01, corners))
        track.box = box
        track.surface = _Surface(corner_clusters, np.zeros_like(corner_clusters), np.ones(len(corner_clusters), bool))
        self.assertEqual(weak_box_support(box, track.xyz), "corner_supported")
        self.assertIsNone(large_clear_volume(box, capture(3, [], 0.)))
        for index, raw_depth in enumerate((7., 3.05, 7., 0., 7., 7.), start=3):
            update = Update()
            tracker.review_published_boxes(capture(index, [], raw_depth), update)
            if index < 8:
                self.assertIsNone(track.box_review_reason)
        self.assertEqual(track.box_review_reason, "corner_supported")
        self.assertIn(track.local_track_id, update.changed_tracks)
        y, z = np.meshgrid(np.linspace(-1., 1., 16), np.linspace(3., 5., 16))
        x, zz = np.meshgrid(np.linspace(-1.5, 1.5, 16), np.linspace(3., 5., 16))
        walls = np.vstack((np.column_stack((np.full(y.size, -1.5), y.ravel(), z.ravel())),
                           np.column_stack((x.ravel(), np.full(x.size, -1.), zz.ravel()))))
        self.assertEqual(weak_box_support(box, walls), "multiple_vertical_surfaces")
        # A frame with supported rails can be open throughout its interior.
        rails = np.concatenate([np.linspace(a, b, 16) for i, a in enumerate(corners)
                                for b in corners[i + 1:] if np.count_nonzero(a != b) == 1])
        self.assertIsNone(weak_box_support(box, rails))

    def test_exposed_support_distinguishes_cleared_body_from_contact_points(self):
        pose = np.diag((1., -1., -1., 1.))
        pose[2, 3] = 2.
        upper = observation(1, 0, width=0.25, z=1.84)
        xyz = upper.xyz.copy()
        xyz[xyz[:, 0] < -0.02, 2] = 1.98
        xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        item = replace(upper, xyz=xyz, box=Box(np.array([0., 0., 0.09]), np.array([0.25, 0.25, 0.14]), 0.))
        for still_present in (False, True):
            with self.subTest(still_present=still_present):
                tracker = MapTracker()
                occupied = capture(0, [item], 2., pose)
                occupied.raw_depth.flat[item.pixels] = 2. - xyz[:, 2]
                for i in range(3):
                    tracker.update(replace(occupied, index=i, stamp_ns=(i + 1) * 250_000_000))
                for i in range(3, 6):
                    scene = replace(occupied, observations=[]) if still_present else capture(i, [], 2., pose)
                    tracker.update(replace(scene, index=i, stamp_ns=(i + 1) * 250_000_000))
                track = tracker.tracks[1]
                self.assertEqual(track.state, "unknown" if still_present else "absent")
                if not still_present:
                    self.assertEqual(track.presence["evidence"], "exposed_support")

    def test_replacement_requires_changed_geometry_and_persistent_appearance(self):
        pose = np.diag((1., -1., -1., 1.))
        pose[2, 3] = 2.

        def scene(index, width, distance, feature):
            item = observation(1, 0, width=width, z=distance, feature=np.array(feature, dtype=float))
            xyz = item.xyz @ pose[:3, :3].T + pose[:3, 3]
            item = replace(item, xyz=xyz, box=replace(item.box, center=xyz.mean(axis=0)))
            frame = capture(index, [item], 2., pose)
            frame.raw_depth.flat[item.pixels] = distance
            return replace(frame, stamp_ns=(index + 1) * 2_000_000_000)

        for feature, expected in (((0, 1), "absent"), ((1, 0), "present")):
            with self.subTest(feature=feature):
                tracker = MapTracker(TrackerConfig(replacement_max_gap_s=4.0, consolidate_instances=False))
                for i in range(7):
                    tracker.update(scene(i, 0.25, 1.92, (1, 0)))
                old = tracker.tracks[1]
                self.assertGreaterEqual(len(old.features), 5)
                for i in range(7, 10):
                    update = tracker.update(scene(i, 0.105, 1.90, feature))
                self.assertEqual(old.state, expected)
                if expected == "absent":
                    self.assertEqual(update.assignments[1], "G2")
                    self.assertLess(tracker.tracks[2].box.size[:2].max(), 0.12)

    def _leave_object_behind(self, feature=(1, 0), *, config=None, width=0.4):
        tracker = MapTracker(config)
        old = observation(1, 0, feature=feature, width=width)
        for index in range(4):
            tracker.update(capture(index, [old], 2))
        away = CAMERA.copy()
        away[0, 3] = -4
        for index in range(4, 8):
            tracker.update(capture(index, [], 2, away))
        self.assertEqual(tracker.tracks[1].state, "out_of_view")
        return tracker, old

    def test_partial_and_uncoded_returns_do_not_contaminate_replaced_instance(self):
        tracker, old = self._leave_object_behind()
        track = tracker.tracks[1]
        original_xyz = track.xyz.copy()
        original_features = np.stack(track.features)
        original_stamp = track.last_seen_ns
        new = replace(old, label="replacement", feature=(0, 1))

        # Only the left half of the replacement falls inside the right image
        # border as the camera turns back. Compute its visible mask and box.
        pose = CAMERA.copy()
        pose[0, 3] = -1.31
        camera_xyz = new.xyz - pose[:3, 3]
        uv = np.rint(camera_xyz @ K[:2].T / camera_xyz[:, 2, None]).astype(int)
        rows = uv[:, 0] < RGB.shape[1]
        u, v = uv[rows].T
        xyz = new.xyz[rows]
        box = Box((xyz.max(0) + xyz.min(0)) / 2, np.maximum(.01, np.ptp(xyz, axis=0)), 0, True)
        clipped = replace(new, box=box, xyz=xyz, colors=new.colors[rows],
                          pixels=v * RGB.shape[1] + u, mask_bbox=(u.min(), v.min(), u.max()+1, v.max()+1))
        for index, item in enumerate((replace(clipped, feature=None), clipped), start=8):
            update = tracker.update(capture(index, [item], 2, pose))
            self.assertFalse(update.assignments)
            self.assertEqual(track.last_seen_ns, original_stamp)
        self.assertEqual(tracker.update(capture(10, [new], 2)).assignments, {1: "C2"})
        tracker.update(capture(11, [], 2))
        self.assertEqual(tracker.update(capture(12, [new], 2)).assignments, {1: "C2"})
        update = tracker.update(capture(13, [new], 2))
        self.assertEqual(update.assignments, {1: "G2"})
        self.assertEqual(track.state, "absent")
        self.assertEqual(track.presence, {"evidence": "replaced", "successor": "G2"})
        self.assertEqual(track.hits, 4)
        self.assertEqual(track.label, old.label)
        np.testing.assert_array_equal(track.xyz, original_xyz)
        np.testing.assert_array_equal(track.features, original_features)
        np.testing.assert_array_equal(tracker.tracks[2].semantic_feature, [0, 1])

    def test_one_bad_revisit_does_not_split_or_poison_a_returning_object(self):
        tracker, old = self._leave_object_behind()
        bad = replace(old, label="noise", feature=(0, 1))
        self.assertEqual(tracker.update(capture(8, [bad], 2)).assignments, {1: "C2"})
        self.assertEqual(tracker.update(capture(9, [old], 2)).assignments, {1: "G1"})
        self.assertEqual(list(tracker.tracks), [1])
        self.assertEqual(tracker.tracks[1].hits, 5)
        self.assertNotIn("noise", tracker.tracks[1].labels)
        np.testing.assert_array_equal(tracker.tracks[1].semantic_feature, [1, 0])

    def test_revisit_with_permanently_missing_features_resumes_geometry(self):
        tracker, old = self._leave_object_behind()
        missing = replace(old, feature=None)
        self.assertFalse(tracker.update(capture(8, [missing], 2)).assignments)
        for index in range(9, 21):
            update = tracker.update(capture(index, [missing], 2))
        self.assertEqual(update.assignments, {1: "G1"})
        geometry_only, unencoded = self._leave_object_behind(None)
        self.assertEqual(geometry_only.update(capture(8, [unencoded], 2)).assignments, {1: "G1"})

    def test_conflicting_revisit_cannot_reenter_through_range_drift_reconciliation(self):
        tracker, old = self._leave_object_behind(config=TrackerConfig(surface_distance_m=0.045), width=0.16)
        old_track = tracker.tracks[1]
        original_xyz = old_track.xyz.copy()
        shifted = observation(1, 0, width=0.166, z=2.075, feature=(0, 1))
        for index in range(8, 14):
            update = tracker.update(capture(index, [shifted], 2.075))
            self.assertNotIn("G1", update.assignments.values())
        self.assertEqual(update.assignments, {1: "G2"})
        self.assertEqual(old_track.hits, 4)
        np.testing.assert_array_equal(old_track.xyz, original_xyz)
        np.testing.assert_array_equal(old_track.semantic_feature, old.feature)

    def test_distinct_neighbor_allows_the_true_revisit_to_reconcile(self):
        tracker, _ = self._leave_object_behind(config=TrackerConfig(surface_distance_m=0.045), width=0.16)
        shifted = observation(1, 0, width=0.166, z=2.075, feature=(1, 0))
        neighbor = observation(2, 0.22, width=0.10, z=2.075, feature=(0, 1))
        for index in range(8, 12):
            update = tracker.update(capture(index, [shifted, neighbor], 2.075))
            self.assertEqual(update.assignments[1], "G1")
        self.assertEqual(update.assignments[2], "G2")

    def test_fused_box_follows_the_measured_footprint(self):
        def capture_skewed_heading(index, width):
            frame = front_view(index, width, (0.05, 0.51), thickness=0.20)
            view = frame.observations[0]
            skewed = replace(view.box, yaw=np.deg2rad(54))
            return replace(frame, observations=[replace(view, box=skewed)])

        tracker = MapTracker()
        for index in range(3):
            tracker.update(capture_skewed_heading(index, (-0.36, 0.08)))
        self.assertAlmostEqual(np.rad2deg(tracker.tracks[1].box.yaw), 54)
        for index in range(3, 7):
            frame = capture_skewed_heading(index, (-0.36, 0.36))
            view = frame.observations[0]
            _, y0, x1, y1 = view.mask_bbox
            frame = replace(frame, observations=[replace(view, mask_bbox=(0, y0, x1, y1))])
            self.assertEqual(tracker.update(frame).assignments, {1: "G1"})
            self.assertAlmostEqual(np.rad2deg(tracker.tracks[1].box.yaw), 54)
        for index in range(7, 12):
            update = tracker.update(capture_skewed_heading(index, (-0.36, 0.36)))
            self.assertEqual(update.assignments, {1: "G1"})
        track = tracker.tracks[1]
        heading_error = abs((np.rad2deg(track.box.yaw) + 45) % 90 - 45)
        self.assertLess(heading_error, 7)
        self.assertLess(min(track.box.size[:2]), 0.25)
        self.assertGreater(max(track.box.size[:2]), 0.65)

    def test_clear_broadside_observations_can_shrink_a_large_model(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(front_view(index, (-0.46, 0.68), (0.05, 0.62), background=2.0))
        self.assertGreater(tracker.tracks[1].xyz[:, 1].max(), 0.63)
        for index in range(3, 9):
            frame = front_view(index, (-0.46, 0.44), (0.05, 0.62))
            left, top, right, bottom = frame.observations[0].mask_bbox
            frame.raw_depth[top:bottom, left:right] = 2.0
            update = tracker.update(frame)
            self.assertEqual(update.assignments, {1: "G1"})
            if index == 3:
                self.assertGreater(tracker.tracks[1].xyz[:, 1].max(), 0.62)
        track = tracker.tracks[1]
        self.assertLess(track.xyz[:, 1].max(), 0.53)
        self.assertLess(max(track.box.size[:2]), 1.01)
        self.assertLess(track.xyz[:, 1].min(), -0.43)

    def test_uncropped_end_on_view_preserves_hidden_length(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(front_view(index, (-0.23, 0.23), (0.05, 0.53), thickness=0.70))
        for index in range(3, 10):
            frame = front_view(index, (-0.23, 0.23), (0.05, 0.53), thickness=0.24)
            self.assertFalse(frame.observations[0].box.partial)
            self.assertEqual(tracker.update(frame).assignments, {1: "G1"})
        self.assertGreater(np.ptp(tracker.tracks[1].xyz[:, 0]), 0.62)
        self.assertGreater(max(tracker.tracks[1].box.size[:2]), 0.62)

    def test_measured_reobservation_can_reuse_id_after_range_drift(self):
        tracker = MapTracker(TrackerConfig(surface_distance_m=0.045))
        initial = observation(1, 0, width=0.16)
        for index in range(3):
            tracker.update(capture(index, [initial], 2.0))
        shifted = observation(1, 0, width=0.166, z=2.075)
        for index in range(3, 10):
            update = tracker.update(capture(index, [shifted], 2.075))
        self.assertEqual(update.assignments, {1: "G1"})
        self.assertEqual([track.key for track in tracker.tracks.values() if track.global_id], ["G1"])

    def test_stationary_reobservation_clears_tentative_motion_after_camera_change(self):
        tracker = MapTracker()
        full = observation(1, 0, width=0.42)
        full = replace(full, colors=np.full_like(full.colors, [200, 70, 75]))
        for index in range(3):
            tracker.update(capture(index, [full], 2))
        track = tracker.tracks[1]
        original = track.xyz.copy()
        fragment = observation(1, 0, width=0.22)
        fragment = replace(fragment, colors=np.full_like(fragment.colors, [104, 122, 129]))
        reference = capture(2, [fragment], 2)
        views = _views(reference, tracker.config)
        tracker._consolidation.review(reference, views, [track], _projections([track], reference),
                                      {0: track}, tracker._move_score)
        track.motion_step = np.array([0.046, 0, 0])

        pose = CAMERA.copy()
        pose[0, 3] = 0.053
        left, top, right, bottom = fragment.mask_bbox
        shifted = replace(fragment, pixels=fragment.pixels - 4, mask_bbox=(left - 4, top, right - 4, bottom))
        result = tracker.update(capture(3, [shifted], 2, pose))
        self.assertEqual(result.assignments, {1: "G1"})
        self.assertFalse(result.associations)
        self.assertIsNone(track.motion_step)
        np.testing.assert_array_equal(track.xyz, original)

    def test_compact_interior_observation_reuses_the_old_instance(self):
        tracker = MapTracker()
        for index in range(6):
            tracker.update(front_view(index, (-0.13, 0.13), (0.10, 0.23), background=2))
        track = tracker.tracks[1]
        original = track.xyz.copy()
        for index in range(6, 10):
            result = tracker.update(front_view(index, (-0.04, 0.025), (0.12, 0.18), background=2))
            self.assertEqual(result.assignments, {1: "G1"})
        np.testing.assert_array_equal(track.xyz, original)

        for index in range(10, 13):
            result = tracker.update(front_view(index, (-0.04, 0.025), (0.12, 0.18), distance=1.78, background=2))
        self.assertEqual(result.assignments, {1: "G2"})

    def test_tentative_motion_expires_with_its_observation(self):
        tracker = MapTracker()
        item = observation(1, 0, width=0.10)
        for index in range(3):
            tracker.update(capture(index, [item], 2))
        track = tracker.tracks[1]
        track.motion_step = np.array([0.08, 0, 0])
        tracker.update(capture(3, [], 2))
        self.assertIsNotNone(track.motion_step)
        tracker.update(capture(10, [], 2))
        self.assertIsNone(track.motion_step)

    def test_compact_handoff_requires_appearance_and_visible_depth(self):
        tracker = MapTracker()
        item = observation(1, 0, width=0.12, feature=np.array([1., 0.]))
        for index in range(4):
            tracker.update(capture(index, [item], 2))
        track = tracker.tracks[1]
        verify = tracker._consolidation._same_compact_observation
        frame = capture(9, [item], 2)
        view = _views(frame, tracker.config)[0]
        self.assertTrue(verify(view, track, frame))
        self.assertFalse(verify(view, track, capture(9, [], 1)))
        other = replace(item, feature=np.array([0., 1.]))
        self.assertFalse(verify(_views(capture(9, [other], 2), tracker.config)[0], track, frame))

    def test_repeated_compact_views_retire_an_overextended_copy(self):
        tracker = MapTracker(TrackerConfig(ambiguity_margin=0.015))
        compact = observation(1, 0, width=0.10)
        overextended = with_extension(compact, -0.105, -0.052, 0.06)
        overextended = with_extension(overextended, 0.052, 0.105, 0.06)

        reference = capture(0, [overextended], 2)
        first = _views(reference, tracker.config)[0]
        stale = tracker._new_track(first, reference.stamp_ns, Update())
        stale.hits = 3
        tracker._promote(stale, reference.stamp_ns + 200_000_000, Update())
        tracker._consolidation.review(reference, [first], [stale], _projections([stale], reference),
                                      {0: stale}, tracker._move_score)

        current = capture(1, [compact], 2)
        view = _views(current, tracker.config)[0]
        keeper = tracker._new_track(view, current.stamp_ns, Update())
        keeper.hits = 3
        tracker._promote(keeper, current.stamp_ns + 200_000_000, Update())
        xyz = keeper.xyz.copy()
        for index in range(2, 5):
            result = tracker.update(capture(index, [compact], 2))
            self.assertEqual(result.assignments, {1: "G2"})
            if index < 4:
                self.assertEqual(tracker.aliases, {})
        self.assertEqual(tracker.aliases, {"G1": "G2"})
        np.testing.assert_array_equal(keeper.xyz, xyz)

        neighbor = observation(2, 0.19, width=0.08)
        for index in range(5, 8):
            result = tracker.update(capture(index, [compact, neighbor], 2))
        self.assertEqual(result.assignments, {1: "G2", 2: "G3"})

    def test_closer_partial_panel_keeps_its_height_and_corrects_its_depth(self):
        tracker = MapTracker(TrackerConfig(observation_points=330, surface_points=420))
        for index in range(3):
            tracker.update(front_view(index, (-0.66, 0.66), (0.02, 1.68), background=2))
        track = tracker.tracks[1]
        original = track.box
        upper_points = np.count_nonzero(track.xyz[:, 2] > 1.30)
        for index in range(3, 26):
            update = tracker.update(front_view(index, (-0.58, 0.43), (0.015, 0.96), distance=2.12,
                                              partial=True, background=2.12))
            self.assertEqual(update.assignments, {1: "G1"})
        self.assertEqual(len(tracker.tracks), 1)
        self.assertLessEqual(len(track.xyz), tracker.config.surface_points)
        self.assertGreaterEqual(track.box.size[2], original.size[2] - 0.03)
        self.assertGreater(np.max(track.xyz[:, 2]), 1.58)
        self.assertGreater(np.count_nonzero(track.xyz[:, 2] > 1.30), 0.65 * upper_points)
        self.assertAlmostEqual(np.median(track.xyz[:, 0]), 2.12, places=2)

    def test_repeated_partial_views_build_out_a_large_object(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(front_view(index, (-0.68, -0.24), (0.05, 0.73), thickness=0.22, partial=True))
        for index in range(3, 6):
            update = tracker.update(front_view(index, (-0.68, 0.12), (0.05, 0.73), thickness=0.22, partial=True))
            self.assertEqual(update.assignments, {1: "G1"})
        self.assertGreater(np.ptp(tracker.tracks[1].xyz[:, 1]), 0.72)
        for index in range(6, 10):
            update = tracker.update(front_view(index, (-0.68, 0.68), (0.05, 0.73), thickness=0.22))
            self.assertEqual(update.assignments, {1: "G1"})
        for index in range(10, 16):
            update = tracker.update(front_view(index, (-0.68, -0.24), (0.05, 0.61), thickness=0.22, partial=True))
            self.assertEqual(update.assignments, {1: "G1"})
        self.assertGreater(np.ptp(tracker.tracks[1].xyz[:, 1]), 1.25)
        self.assertFalse(tracker.tracks[1].box.partial)

    def test_corroborated_landing_replaces_a_pose_registered_in_air(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(front_view(index, (-0.13, 0.13), (0.20, 0.52), thickness=0.13))
        self.assertGreater(tracker.tracks[1].xyz[:, 2].min(), 0.18)
        updates = [tracker.update(front_view(i, (-0.13, 0.13), (0.02, 0.34), thickness=0.13))
                   for i in range(3, 10)]
        self.assertEqual(updates[-1].assignments, {1: "G1"})
        self.assertLess(tracker.tracks[1].xyz[:, 2].min(), 0.05)
        self.assertLess(tracker.tracks[1].xyz[:, 2].max(), 0.37)
        self.assertEqual(len(tracker.tracks), 1)

    def test_verified_translation_carries_geometry_outside_the_new_mask(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(front_view(index, (-0.52, 0.52), (0.05, 0.57),
                                      distance=1.75, thickness=0.16, background=1.75))
        for index in range(3, 11):
            update = tracker.update(front_view(index, (-0.37, 0.37), (0.05, 0.57),
                                              distance=2.23, thickness=0.16, background=2.23))
        self.assertEqual(update.assignments, {1: "G1"})
        self.assertGreater(np.ptp(tracker.tracks[1].xyz[:, 1]), 0.97)
        self.assertGreater(np.min(tracker.tracks[1].xyz[:, 0]), 2.19)
        self.assertEqual(len(tracker.tracks), 1)

    def test_candidate_requires_box_and_accepts_partial(self):
        tracker = MapTracker()
        item = observation(1, -0.4, partial=True)
        assert tracker.update(capture(0, [replace(item, box=None)], 2)).assignments == {}
        assert tracker.tracks == {}
        for index in range(1, 4):
            update = tracker.update(capture(index, [item], 2))
        assert update.assignments == {1: "G1"}
        assert tracker.tracks[1].box.partial
        pose = CAMERA.copy()
        pose[0, 3] = 12
        tracker.update(capture(4, [], 2, pose))
        assert tracker.tracks[1].state == "out_of_view"
        assert tracker.tracks[1].negative_hits == 0


    def test_occlusion_and_holes_preserve_identity_and_behind_surface_removes_position(self):
        tracker = MapTracker()
        left, right = observation(1, -0.4), observation(2, 0.4)
        tracker.update(capture(0, [left, right], 2))
        reversed_ids = [replace(right, local_id=1), replace(left, local_id=2)]
        tracker.update(capture(1, reversed_ids, 2))
        update = tracker.update(capture(2, [left, right], 2))
        assert update.assignments == {1: "G1", 2: "G2"}

        tracker.update(capture(3, [], 1.5))
        assert all(track.state == "occluded" for track in tracker.tracks.values())
        assert all(track.negative_hits == 0 for track in tracker.tracks.values())
        assert tracker.update(capture(4, reversed_ids, 2)).assignments == {1: "G2", 2: "G1"}

        tracker.update(capture(5, [], 0))
        assert all(track.state == "unknown" and track.negative_hits == 0 for track in tracker.tracks.values())
        for index in range(6, 9):
            tracker.update(capture(index, [], 3))
        assert all(track.state == "absent" for track in tracker.tracks.values())

    def test_removal_evidence_at_live_mapping_rate(self):
        for sequence, expected in (
            ([3, 0, 3, 3], ("absent", 3)),
            ([3, 1.5, 3, 3], ("unknown", 2)),
            ([3, 2, 3, 3], ("unknown", 2)),
            ([3, 0, 0, 0, 3], ("unknown", 1)),
        ):
            with self.subTest(depths=sequence):
                tracker = MapTracker(TrackerConfig(removal_evidence_window_s=6.0))
                item = observation(1, -0.4)
                for index in range(3):
                    tracker.update(capture(index, [item], 2))
                for index, depth in enumerate(sequence):
                    frame = replace(capture(index + 3, [], depth), stamp_ns=(index + 1) * 2_000_000_000)
                    tracker.update(frame)
                track = tracker.tracks[1]
                self.assertEqual((track.state, track.negative_hits), expected)

    def test_clear_rays_at_image_edge_do_not_remove_the_whole_instance(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(front_view(index, (-0.35, 0.35), (0.05, 0.80), background=2))
        track = tracker.tracks[1]
        clipped = FRONT.copy()
        clipped[:3, 3] += 1.57 * FRONT[:3, 0]
        for index in range(3, 8):
            tracker.update(capture(index, [], 3, clipped))
            self.assertEqual(track.state, "unknown")
            self.assertEqual(track.presence["evidence"], "partial_clearance")
            self.assertEqual(track.negative_hits, 0)

        for index in range(8, 10):
            tracker.update(capture(index, [], 3, FRONT))
            self.assertEqual(track.state, "unknown")
        tracker.update(capture(10, [], 3, FRONT))
        self.assertEqual(track.state, "absent")


    def test_verified_translation_keeps_global_id_without_old_surface(self):
        tracker = MapTracker()
        initial = observation(1, -0.4)
        for index in range(3):
            tracker.update(capture(index, [initial], 2))
        moved = observation(2, 0.13)
        for index in range(3, 5):
            frame = capture(index, [moved], 3)
            frame.raw_depth.flat[moved.pixels] = 2
            update = tracker.update(frame)
        assert update.assignments == {2: "G1"}
        assert any(event["type"] == "moved" for event in update.events)
        assert len(tracker.tracks) == 1
        assert np.isclose(tracker.tracks[1].box.center[0], 0.13)
        assert tracker.tracks[1].xyz[:, 0].min() >= moved.xyz[:, 0].min()


    def test_short_translation_is_confirmed_at_slower_mapping_cadence(self):
        tracker = MapTracker()
        initial = observation(1, 0.0, width=0.16)
        destination = observation(1, 0.06, width=0.16)
        for index, item in enumerate([initial] * 3 + [destination] * 2):
            frame = capture(index, [item], 2.4)
            x0, y0, x1, y1 = item.mask_bbox
            frame.raw_depth[y0:y1, x0:x1] = 2.0
            update = tracker.update(replace(frame, stamp_ns=(index + 1) * 1_200_000_000))
            if index == 3:
                self.assertAlmostEqual(tracker.tracks[1].box.center[0], 0.0)
        self.assertEqual(update.assignments, {1: "G1"})
        self.assertTrue(any(event["type"] == "moved" and event["track"] == "G1" for event in update.events))
        self.assertAlmostEqual(tracker.tracks[1].box.center[0], 0.06, delta=0.010)
        self.assertGreaterEqual(tracker.tracks[1].xyz[:, 0].min(), destination.xyz[:, 0].min() - 0.001)


    def test_mask_merge_does_not_create_or_modify_global_instances(self):
        tracker = MapTracker()
        left, right = observation(1, -0.28), observation(2, 0.28)
        for index in range(3):
            tracker.update(capture(index, [left, right], 2))
        joined = replace(left, local_id=3, box=Box(np.array([0, 0, 2]), np.array([0.96, 0.4, 0.01]), 0.0),
                         xyz=np.concatenate([left.xyz, right.xyz]), colors=np.concatenate([left.colors, right.colors]),
                         pixels=np.concatenate([left.pixels, right.pixels]))
        update = tracker.update(capture(3, [joined], 2))
        assert update.assignments == {}
        assert any(event["type"] == "merged_observation" for event in update.events)
        assert [track.hits for track in tracker.tracks.values()] == [3, 3]
        assert tracker.update(capture(4, [left, right], 2)).assignments == {1: "G1", 2: "G2"}

    def test_incremental_movement_replaces_surface_instead_of_leaving_trail(self):
        tracker = MapTracker()
        for index in range(3):
            tracker.update(capture(index, [observation(1, 0, width=0.2)], 2))
        first_step = tracker.update(capture(3, [observation(1, 0, z=2.06, width=0.2)], 2.06))
        assert first_step.assignments == {1: "G1"}
        assert np.allclose(tracker.tracks[1].xyz[:, 2], 2)
        second_step = tracker.update(capture(4, [observation(1, 0, z=2.12, width=0.2)], 2.12))
        assert second_step.assignments == {1: "G1"}
        assert np.allclose(tracker.tracks[1].xyz[:, 2], 2.12)

    def test_repeated_extensions_cannot_walk_beyond_the_reference_envelope(self):
        tracker = MapTracker()
        core = observation(1, 0.0, width=0.25)
        for index in range(3):
            tracker.update(capture(index, [core], 2))
        initial_bound = tracker.tracks[1].xyz[:, 0].max()
        for index in range(3, 13):
            observation_with_tail = with_extension(core, 0.126, 0.18 + 0.017 * (index - 3), 0.09)
            update = tracker.update(capture(index, [observation_with_tail], 2))
            assert update.assignments == {1: "G1"}
        upper = tracker.tracks[1].xyz[:, 0].max()
        assert initial_bound < upper < 0.19

    def test_unsupported_depth_layer_does_not_seed_a_long_global_instance(self):
        core = observation(1, 0, width=0.22)
        ghost = observation(1, 0.07, z=2.52, width=0.12)
        proposal = with_depth_layer(core, ghost)
        tracker = MapTracker()
        for index in range(5):
            update = tracker.update(capture(index, [proposal], 2.0))
        assert update.assignments == {1: "G1"}
        assert np.allclose(tracker.tracks[1].xyz[:, 2], 2.0)
        assert tracker.tracks[1].box.size.max() < 0.25

    def test_disconnected_horizontal_sections_cannot_seed_a_joined_instance(self):
        first = front_view(0, (-0.58, -0.19), (0.05, 0.60)).observations[0]
        second = front_view(0, (0.18, 0.64), (0.05, 0.60)).observations[0]
        second = replace(second, xyz=second.xyz[::3], colors=second.colors[::3], pixels=second.pixels[::3])
        joined = with_depth_layer(first, second)
        joined = replace(joined, box=replace(joined.box, size=joined.box.size[[1, 0, 2]]))
        tracker = MapTracker()
        for index in range(3):
            result = tracker.update(capture(index, [joined], 2, FRONT))
            self.assertEqual(result.assignments, {})
        for index in range(3, 6):
            frame = capture(index, [joined], 0, FRONT)
            frame.raw_depth.flat[first.pixels] = 2
            result = tracker.update(frame)
        self.assertEqual(result.assignments, {1: "G1"})
        self.assertLess(tracker.tracks[1].xyz[:, 1].max(), -0.18)
        self.assertLess(max(tracker.tracks[1].box.size[:2]), 0.42)

    def test_disconnected_repair_without_a_measured_layer_cannot_enter_the_map(self):
        first = observation(1, 0, width=0.14)
        second = observation(1, 0.06, z=2.48, width=0.11)
        proposal = with_depth_layer(first, second)
        tracker = MapTracker()
        for index in range(5):
            update = tracker.update(capture(index, [proposal], 0.0))
            assert not update.assignments
        assert not tracker.tracks

    def test_tiny_measured_tip_of_rejected_depth_layer_cannot_enter_the_map(self):
        first = observation(1, 0, width=0.045)
        second = observation(1, 0.06, z=2.90, width=0.035)
        proposal = replace(with_depth_layer(first, second), mask_bbox=(85, 85, 116, 116))
        tracker = MapTracker()
        for index in range(5):
            update = tracker.update(capture(index, [proposal], 2.0))
            assert not update.assignments
        assert not tracker.tracks

    def test_settling_restores_size_after_a_thin_moving_view(self):
        tracker = MapTracker()
        old = observation(1, -0.4, width=0.20)
        for index in range(3):
            tracker.update(capture(index, [old], 2))
        moving = observation(1, 0.13, width=0.20)
        for index in range(3, 5):
            frame = capture(index, [moving], 3)
            frame.raw_depth.flat[moving.pixels] = 2
            update = tracker.update(frame)
        assert update.assignments == {1: "G1"}
        assert tracker.tracks[1].box.size[0] <= 0.22
        full = observation(1, 0.13, width=0.31)
        for index in range(5, 15):
            update = tracker.update(capture(index, [full], 2))
        assert update.assignments == {1: "G1"}
        assert tracker.tracks[1].box.size[0] >= 0.28
        assert tracker.tracks[1].xyz[:, 0].min() >= full.xyz[:, 0].min()

    def test_complete_views_can_replace_a_truncated_reference(self):
        tracker = MapTracker()
        partial = observation(1, 0.0, width=0.24, partial=True)
        for index in range(3):
            tracker.update(capture(index, [partial], 2))
        assert tracker.tracks[1].box.partial
        complete = observation(1, 0.0, width=0.40)
        for index in range(3, 6):
            update = tracker.update(capture(index, [complete], 2))
        assert update.assignments == {1: "G1"}
        assert not tracker.tracks[1].box.partial
        assert tracker.tracks[1].box.size[0] > 0.35

    def test_measured_free_space_removes_old_points_after_repeat(self):
        tracker = MapTracker()
        core = observation(1, 0.0, width=0.40)
        cloud = with_extension(core, 0.28, 0.34, 0.13)
        for index in range(3):
            tracker.update(capture(index, [cloud], 2))
        assert tracker.tracks[1].xyz[:, 0].max() > 0.3
        for index in (3, 4):
            frame = capture(index, [core], 2.5)
            x0, y0, x1, y1 = core.mask_bbox
            frame.raw_depth[y0:y1, x0:x1] = 2
            assert tracker.update(frame).assignments == {1: "G1"}
            if index == 3:
                assert tracker.tracks[1].xyz[:, 0].max() > 0.3
        assert tracker.tracks[1].xyz[:, 0].max() <= 0.23

    def test_thin_support_does_not_inherit_a_standing_objects_id(self):
        tracker = MapTracker()
        support = observation(2, 0, z=2.0, width=0.2)
        side = np.column_stack((support.xyz[:, 0], np.full(len(support.xyz), -0.1),
                                2.15 + 1.5 * support.xyz[:, 1]))
        xyz = np.concatenate([support.xyz, side])
        uv = np.rint(xyz @ K[:2].T / xyz[:, 2, None]).astype(int)
        upright = replace(support, local_id=1, xyz=xyz, colors=np.zeros_like(xyz, dtype=np.uint8),
                          pixels=uv[:, 1] * RGB.shape[1] + uv[:, 0],
                          box=Box(np.array([0, 0, 2.15]), np.array([0.2, 0.2, 0.3]), 0.0))
        for index in range(3):
            tracker.update(capture(index, [upright], 2))
        update = tracker.update(capture(3, [support], 2))
        assert update.assignments == {2: "C2"}
        assert tracker.tracks[1].hits == 3

    def test_semantic_matching_is_an_optional_geometric_tie_break(self):
        first = np.array([1.0, 0.0])
        second = np.array([0.0, 1.0])
        left = observation(1, -0.23, feature=first)
        right = observation(2, 0.23, feature=second)
        center = observation(3, 0, feature=first)
        geometry = MapTracker()
        with_semantics = MapTracker(TrackerConfig(semantic_weight=0.15))
        for index in range(3):
            frame = capture(index, [left, right], 2)
            geometry.update(frame)
            with_semantics.update(frame)
        frame = capture(3, [center], 2)
        assert geometry.update(frame).assignments == {}
        assert with_semantics.update(frame).assignments == {3: "G1"}

    def test_ambiguous_geometry_needs_both_label_history_and_visual_support(self):
        for other_label, other_feature, label, feature, center, expected in (
            ("bottle", (0, 1), "cup", (1, 0), -0.01, {3: "G1"}),
            ("bottle", (0, 1), "bottle", (1, 0), -0.01, {}),
            ("bottle", (0, 1), "cup", (0, 1), -0.01, {}),
            ("cup", (0, 1), "cup", (1, 0), -0.01, {}),
            ("bottle", None, "cup", (1, 0), -0.01, {}),
            ("bottle", (0, 1), "cup", (1, 0), 0.01, {}),
        ):
            with self.subTest(other_label=other_label, feature=feature, center=center, label=label):
                tracker = MapTracker()
                left = replace(observation(1, -0.23, feature=(1, 0)), label="cup")
                right = replace(observation(2, 0.23, feature=other_feature), label=other_label)
                for index in range(4):
                    tracker.update(capture(index, [left, right], 2))
                item = replace(observation(3, center, feature=feature), label=label)
                update = tracker.update(capture(4, [item], 2))
                self.assertEqual(update.assignments, expected)
                self.assertEqual(any(e["type"] == "label_image_confirmation" for e in update.events), bool(expected))

    def test_enclosing_mask_cannot_replace_confirmed_compact_item(self):
        tracker = MapTracker()
        compact = observation(1, 0.0, width=0.19)
        for index in range(3):
            tracker.update(capture(index, [compact], 2))
        larger = observation(2, 0.0, width=0.36)
        for index in range(3, 6):
            result = tracker.update(capture(index, [larger], 2))
            assert result.assignments.get(2) != "G1"
        assert tracker.tracks[1].box.size[0] < 0.21

    def test_verified_same_object_views_keep_an_alias_and_both_surfaces(self):
        tracker = MapTracker(TrackerConfig(consolidate_instances=False))
        first, second = observation(1, -0.145), observation(2, 0.145)
        for index in range(3):
            update = tracker.update(capture(index, [first, second], 2))
        assert update.assignments == {1: "G1", 2: "G2"}
        keeper, retired = tracker.tracks[1], tracker.tracks[2]
        update = Update()
        tracker._combine_tracks(keeper, retired, update, faces=True)
        assert tracker.aliases == {"G2": "G1"}
        assert list(tracker.tracks) == [1]
        assert keeper.xyz[:, 0].min() < -0.30 and keeper.xyz[:, 0].max() > 0.30
        assert update.events[0]["combined_faces"]

    def test_independent_observations_protect_stationary_instances_after_a_gap(self):
        tracker = MapTracker()
        observations = [observation(1, -0.17, width=0.25), observation(2, 0.17, width=0.25)]
        for index in range(3):
            tracker.update(capture(index, observations, 2))
        frame = capture(3, observations, 2)
        left, right = _views(frame, tracker.config)
        first, second = tracker.tracks.values()
        consolidation = tracker._consolidation
        for index in range(3):
            stamp = frame.stamp_ns + index * 250_000_000
            consolidation._remember_independent_views(first, second, left, right, 0, stamp)
        later = stamp + 10_000_000_000
        for index in range(3):
            self.assertFalse(consolidation._vote(first, second, "surface", later + index * 250_000_000))
        second.last_motion_ns = later
        accepted = [consolidation._vote(first, second, "surface", later + index * 250_000_000)
                    for index in range(3)]
        self.assertEqual(accepted, [False, False, True])

    def test_corroborated_broad_support_can_replace_the_cropped_footprint(self):
        tracker = MapTracker(TrackerConfig(consolidate_instances=False))
        narrow = flat_support(1, 0.23)
        broad = flat_support(1, 0.39, partial=False)
        for index in range(3):
            assert tracker.update(capture(index, [narrow], 2)).assignments
        assert tracker.tracks[1].box.size[1] < 0.26
        for index in range(3, 6):
            assert tracker.update(capture(index, [broad], 2)).assignments == {1: "G1"}
        assert tracker.tracks[1].box.size[1] > 0.36

    def test_edge_observations_add_repeated_support_without_replacing_it(self):
        tracker = MapTracker(TrackerConfig(consolidate_instances=False))
        full = flat_support(1, 0.36, partial=False)
        for index in range(3):
            tracker.update(capture(index, [full], 2))
        track = tracker.tracks[1]
        original = track.xyz.copy()
        original_box = track.box
        shifted = flat_support(1, 0.51, offset=0.16, partial=False)
        x0, y0, x1, _ = shifted.mask_bbox
        cropped = replace(shifted, mask_bbox=(x0, y0, x1, RGB.shape[0]))
        self.assertEqual(tracker.update(capture(3, [cropped], 2)).assignments, {1: "G1"})
        np.testing.assert_array_equal(track.xyz, original)
        for index in range(4, 7):
            self.assertEqual(tracker.update(capture(index, [cropped], 2)).assignments, {1: "G1"})
        distances = track.surface.tree.query(original)[0]
        self.assertTrue(np.allclose(distances, 0.0))
        self.assertGreater(track.xyz[:, 1].max(), 0.36)
        self.assertGreater(track.box.size[1], original_box.size[1] + 0.14)
        self.assertEqual(track.box.yaw, original_box.yaw)
        for index in range(7, 10):
            self.assertEqual(tracker.update(capture(index, [shifted], 2)).assignments, {1: "G1"})
        self.assertLess(track.xyz[:, 1].min(), -0.15)

    def test_edge_observations_do_not_add_unmeasured_or_detached_support(self):
        full = flat_support(1, 0.36, partial=False)
        wider = flat_support(1, 0.50, offset=0.15)
        separate = with_depth_layer(full, flat_support(2, 0.15, offset=0.39))
        for observed, repaired_only in ((wider, True), (separate, False)):
            with self.subTest(repaired_only=repaired_only):
                tracker = MapTracker(TrackerConfig(consolidate_instances=False))
                for index in range(3):
                    tracker.update(capture(index, [full], 2))
                original = tracker.tracks[1].xyz.copy()
                x0, y0, x1, _ = observed.mask_bbox
                clipped = replace(observed, mask_bbox=(x0, y0, x1, RGB.shape[0]))
                for index in range(3, 7):
                    frame = capture(index, [clipped], 2)
                    if repaired_only:
                        frame.raw_depth.flat[clipped.pixels[clipped.xyz[:, 1] > 0.18]] = 0
                    self.assertEqual(tracker.update(frame).assignments, {1: "G1"})
                np.testing.assert_array_equal(tracker.tracks[1].xyz, original)

    def test_local_clearance_does_not_remove_broad_support(self):
        pad = flat_support(1, 0.39)
        footprint = support_footprint(pad.xyz, pad.colors, pad.box)
        measured = np.ones(len(pad.xyz), dtype=bool)
        patch_rows = np.flatnonzero((np.abs(pad.xyz[:, :2]) < 0.11).all(axis=1))
        assert not support_cleared(pad.xyz, measured, patch_rows, measured[patch_rows], footprint)
        assert support_cleared(pad.xyz, measured, np.arange(len(pad.xyz)), measured, footprint)
