from dataclasses import replace
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Box, Frame, Observation
from falhv2.map_maintainer.object_map.instance_mapping.mapping.presence import (
    remember_thin_observation,
    thin_removal_evidence,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, TrackerConfig


def sample_scene():
    height, width = 100, 140
    k = np.array([[180.0, 0, 70.0], [0, 180.0, 50.0], [0, 0, 1.0]])
    pose = np.eye(4)
    x, y = np.meshgrid(np.arange(59, 82, 2), np.arange(45, 55, 2))
    x, y = x.ravel(), y.ravel()
    xyz = np.column_stack(((x - 70.0) / 90.0, (y - 50.0) / 90.0, np.full(len(x), 2.0)))
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = (80, 122, 90)
    rgb[43:57, 57:84] = (30, 33, 32)
    depth = np.full((height, width), 2.035, dtype=np.float32)
    depth[43:57, 57:84] = 2.0
    box = Box(np.array((0.0, 0.0, 2.0)), np.array((0.25, 0.11, 0.027)), 0.0)
    observation = Observation(1, "item", 1.0, box, xyz, rgb[y, x], y * width + x,
                              (57, 43, 84, 57))
    frame = Frame(1, 1, 100_000_000, k, pose, rgb, depth, None, [observation])
    return frame, observation


class PresenceTests(unittest.TestCase):
    def test_thin_clearance_uses_world_projection_after_turning_in_place(self):
        frame, observation = sample_scene()
        first = remember_thin_observation(None, observation, frame)
        ref = remember_thin_observation(first, observation, replace(frame, stamp_ns=350_000_000))
        angle = np.deg2rad(15)
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = ((c, 0, s), (0, 1, 0), (-s, 0, c))
        y, x = np.indices(frame.raw_depth.shape)
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(frame.K).T
        world_z = rays @ pose[2, :3]
        turned = replace(frame, rgb=np.full_like(frame.rgb, 51), raw_depth=2.08 / world_z,
                         T_map_camera=pose, observations=[])
        self.assertEqual(thin_removal_evidence(ref, turned)["evidence"], "thin_surface_low_contrast")
        self.assertIsNone(thin_removal_evidence(ref, replace(turned, raw_depth=2.0 / world_z)))
        displaced = pose.copy()
        displaced[0, 3] = 0.15
        self.assertIsNone(thin_removal_evidence(ref, replace(turned, T_map_camera=displaced)))
        cropped = replace(ref, patch=replace(ref.patch, partial=True))
        self.assertIsNone(thin_removal_evidence(cropped, turned))

    def test_low_contrast_surface_clears_only_without_a_new_match(self):
        frame, observation = sample_scene()
        farther = np.full_like(frame.raw_depth, 2.08)
        changed = np.full_like(frame.rgb, 51)
        empty = replace(frame, rgb=changed, raw_depth=farther, observations=[])
        for match in (False, True):
            with self.subTest(match=match):
                tracker = MapTracker()
                for i in range(3):
                    tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000))
                # Depth change alone is insufficient.
                tracker.update(replace(empty, raw_depth=farther, rgb=frame.rgb, index=3, stamp_ns=1_000_000_000))
                self.assertEqual(tracker.tracks[1].negative_hits, 0)
                for i in range(4, 7):
                    update = tracker.update(replace(empty, index=i, stamp_ns=(i + 1) * 250_000_000,
                                                    observations=[observation] if match else []))
                track = tracker.tracks[1]
                if match:
                    self.assertEqual(update.assignments.get(1), "G1")
                    self.assertEqual(track.state, "present")
                else:
                    self.assertEqual(track.state, "absent")
                    self.assertEqual(track.presence["evidence"], "thin_surface_low_contrast")

    def test_depth_clearance_requires_confirmation_of_the_same_surface_rows(self):
        for alternating, expected in ((False, "absent"), (True, "unknown")):
            with self.subTest(alternating=alternating):
                tracker = MapTracker(TrackerConfig(check_thin_removal=False))
                frame, observation = sample_scene()
                y, x = np.indices(frame.raw_depth.shape)
                old_depth = 2 + 0.017 * (y - 50)
                observed_depth = old_depth.ravel()[observation.pixels]
                xyz = observation.xyz * (observed_depth[:, None] / 2)
                observation = replace(observation, xyz=xyz)
                frame = replace(frame, raw_depth=old_depth.astype(np.float32), observations=[observation])
                for i in range(3):
                    tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000))
                cells = (x // 2 + 2 * (y // 2)) % 10
                for i in range(3, 6):
                    start = (i - 3) * 3 if alternating else 0
                    free = (cells - start) % 10 < 5
                    depth = (old_depth + np.where(free, 0.36, 0.04)).astype(np.float32)
                    rgb = np.full_like(frame.rgb, (124, 32, 190))
                    update = tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000,
                                                    rgb=rgb, raw_depth=depth, observations=[]))
                track = tracker.tracks[1]
                self.assertEqual(track.state, expected)
                if expected == "absent":
                    self.assertEqual(track.presence["evidence"], "repeated_surface_clearance")
                    self.assertTrue(any(event["type"] == "removed" for event in update.events))

    def test_repaired_surface_needs_broad_current_sensor_clearance(self):
        frame, _ = sample_scene()
        repaired = replace(frame, raw_depth=np.zeros_like(frame.raw_depth))
        depth = np.full_like(frame.raw_depth, 2.30)
        blocked = depth.copy()
        blocked[:, :70] = 1.85
        for sensor, expected in ((repaired.raw_depth, "unknown"), (blocked, "occluded"), (depth, "absent")):
            with self.subTest(expected=expected):
                tracker = MapTracker()
                for i in range(3):
                    tracker.update(replace(repaired, index=i, stamp_ns=(i + 1) * 250_000_000))
                self.assertEqual(tracker.tracks[1].surface.measured.sum(), 0)
                for i in range(3, 6):
                    tracker.update(replace(repaired, raw_depth=sensor, observations=[], index=i,
                                           stamp_ns=(i + 1) * 250_000_000))
                track = tracker.tracks[1]
                self.assertEqual(track.state, expected)
                if expected == "absent":
                    self.assertEqual(track.presence["evidence"], "repaired_surface_cleared")

    def test_shallow_removal_needs_a_stable_reference_and_combined_change(self):
        frame, observation = sample_scene()
        first = remember_thin_observation(None, observation, frame)
        self.assertIs(remember_thin_observation(first, observation, frame), first)
        ref = remember_thin_observation(first, observation, replace(frame, stamp_ns=350_000_000))
        background = np.empty_like(frame.rgb)
        background[:] = (80, 122, 90)
        farther = np.full_like(frame.raw_depth, 2.035)
        empty = replace(frame, rgb=background, raw_depth=farther, observations=[])
        self.assertIsNone(thin_removal_evidence(first, empty))
        self.assertIsNone(thin_removal_evidence(ref, replace(frame, rgb=background)))
        self.assertIsNone(thin_removal_evidence(ref, replace(frame, raw_depth=farther)))
        self.assertEqual(thin_removal_evidence(ref, empty)["evidence"], "thin_surface_replaced")
        self.assertIsNone(thin_removal_evidence(ref, frame))

    def test_nearer_person_depth_holes_and_changed_pose_are_not_removal(self):
        frame, observation = sample_scene()
        first = remember_thin_observation(None, observation, frame)
        ref = remember_thin_observation(first, observation, replace(frame, stamp_ns=350_000_000))
        changed = np.full_like(frame.rgb, 142)
        cleared = replace(frame, rgb=changed, raw_depth=np.full_like(frame.raw_depth, 2.036))
        self.assertIsNotNone(thin_removal_evidence(ref, cleared))
        self.assertIsNone(thin_removal_evidence(ref, replace(cleared, raw_depth=np.full_like(frame.raw_depth, 1.8))))
        self.assertIsNone(thin_removal_evidence(ref, replace(cleared, raw_depth=np.zeros_like(frame.raw_depth))))
        self.assertIsNone(thin_removal_evidence(
            ref, replace(cleared, person_mask=np.ones(frame.raw_depth.shape, dtype=bool))
        ))
        moved = frame.T_map_camera.copy()
        moved[0, 3] += 0.10
        self.assertIsNone(thin_removal_evidence(ref, replace(cleared, T_map_camera=moved)))

    def test_nearby_observation_cannot_replace_the_same_view_reference(self):
        frame, observation = sample_scene()
        first = remember_thin_observation(None, observation, frame)
        ref = remember_thin_observation(first, observation, replace(frame, stamp_ns=350_000_000))
        offset = np.array((0.16, 0, 0))
        nearby = replace(observation, box=replace(observation.box, center=observation.box.center + offset))
        self.assertIs(remember_thin_observation(ref, nearby, replace(frame, stamp_ns=600_000_000)), ref)

    def test_exposed_support_cannot_keep_removed_objects_id(self):
        tracker = MapTracker()
        frame, observation = sample_scene()
        for i in range(3):
            update = tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000))
        self.assertEqual(update.assignments[1], "G1")

        rgb = np.empty_like(frame.rgb)
        rgb[:] = (80, 122, 90)
        depth = np.full_like(frame.raw_depth, 2.035)
        support_xyz = observation.xyz * (2.035 / 2.0)
        support = replace(observation, local_id=2, xyz=support_xyz,
                          colors=np.repeat(np.array([[80, 122, 90]], dtype=np.uint8), len(support_xyz), axis=0),
                          box=replace(observation.box, center=np.array([0., 0., 2.035])))
        for i in range(3, 6):
            update = tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000,
                                            rgb=rgb, raw_depth=depth, observations=[support]))
            self.assertNotEqual(update.assignments.get(2), "G1")
        self.assertEqual(tracker.tracks[1].state, "absent")
        self.assertTrue(any(event["type"] == "removed" and event["track"] == "G1" for event in update.events))

    def test_cropped_shallow_object_can_be_removed_from_its_visible_samples(self):
        frame, observation = sample_scene()
        bottom = 51
        visible = observation.pixels < bottom * frame.rgb.shape[1]
        cropped = replace(observation, box=replace(observation.box, partial=True),
                          xyz=observation.xyz[visible], pixels=observation.pixels[visible],
                          colors=observation.colors[visible], mask_bbox=(57, 43, 84, bottom))
        frame = replace(frame, rgb=frame.rgb[:bottom], raw_depth=frame.raw_depth[:bottom], observations=[cropped])
        tracker = MapTracker()
        for i in range(3):
            update = tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000))
        self.assertEqual(update.assignments[1], "G1")

        empty = replace(frame, rgb=np.full_like(frame.rgb, 120),
                        raw_depth=np.full_like(frame.raw_depth, 2.035), observations=[])
        for i in range(3, 6):
            update = tracker.update(replace(empty, index=i, stamp_ns=(i + 1) * 250_000_000))
        self.assertEqual(tracker.tracks[1].state, "absent")
        self.assertTrue(any(event.get("evidence") == "thin_surface_replaced" for event in update.events))

    def test_confirmed_removal_requires_new_id_when_object_returns(self):
        frame, _ = sample_scene()
        tracker = MapTracker()
        for i in range(3):
            update = tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000))
        self.assertEqual(update.assignments[1], "G1")

        empty = replace(frame, rgb=np.full_like(frame.rgb, 120),
                        raw_depth=np.full_like(frame.raw_depth, 2.035), observations=[])
        for i in range(3, 6):
            tracker.update(replace(empty, index=i, stamp_ns=(i + 1) * 250_000_000))
        self.assertEqual(tracker.tracks[1].state, "absent")

        for i in range(6, 9):
            update = tracker.update(replace(frame, index=i, stamp_ns=(i + 1) * 250_000_000))
            self.assertNotEqual(update.assignments[1], "G1")
        self.assertEqual(update.assignments[1], "G2")
        self.assertEqual(tracker.tracks[1].state, "absent")
