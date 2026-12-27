"""Local geometry and archived plan tests. No map store, robot, or ROS required."""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from falhv2.capabilities.anchor_planning.observation_model import PointCamera
from falhv2.capabilities.anchor_planning.observation_region import camera_poses
from falhv2.capabilities.anchor_planning.region_geometry import (
    DepthImage, frustum, hull_mesh, planes, render_depth, screen_boxes, station_pool,
)
from falhv2.capabilities.anchor_planning.region_planner import cluster_tree, plan_regions
from falhv2.capabilities.anchor_planning.region_scan import _floor, read_scan, run_scan
from falhv2.capabilities.anchor_planning.service import scene_from_boxes
from falhv2.capabilities.cli import main
from falhv2.config import anchor_observation_quality, load_config, validate_region_settings
from falhv2.robot_adapter.models import GridData


def box(x, y, z, size=.20):
    return np.array([x, y, z]) + size * np.array(list(product([-.5, .5], repeat=3)))


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.plan = load_config(select_maps=False, use_session=False).l4["plan-anchors"]
        self.plan["observation_workers"] = 1
        self.cfg = self.plan["region_planning"]
        self.calibration = dict(
            camera=dict(width=640, height=480, fx=400., fy=400., cx=320., cy=240.,
                        distortion_model="plumb_bob", distortion_coefficients=[0.]*5),
            mount=dict(position_in_base_m=[0., 0., 1.], roll_deg=0., pitch_deg=0., yaw_deg=0.))
        self.camera = PointCamera({**self.calibration, "observation_quality": anchor_observation_quality(self.plan)})
        self.robot = dict(robot=dict(footprint_width_m=.3, footprint_length_m=.4, safety_margin_m=.08))
        self.pose = dict(x=0., y=0., yaw_rad=0.)
        self.grid = GridData.from_ros_occupancy_grid([0], 1, 1, 1., -.5, -.5, map_id="fixture")

    def fixture(self, *items):
        return dict(grid=asdict(self.grid), map_id=self.grid.map_id, object_revision=11,
                    boxes=[dict(id=i, corners_map=c.tolist()) for i, c in enumerate(items)],
                    robot=self.robot, pose=self.pose, camera=self.calibration, station_spacing_m=.25,
                    captured="2026-12-24T18:00:00+08:00")

    def archive(self, root, *items):
        data = self.fixture(*items)
        scene = scene_from_boxes(self.grid, data)
        data["scene_sha256"] = hashlib.sha256(json.dumps(scene, sort_keys=True).encode()).hexdigest()
        blob = gzip.compress(json.dumps(data).encode())
        path = root / "plan-anchors"
        path.mkdir()
        (path / "input.json.gz").write_bytes(blob)
        (path / "input.sha256").write_text(hashlib.sha256(blob).hexdigest()+"  input.json.gz\n")
        return path

    def test_real_hull_preserves_rotated_boxes_and_outward_triangles(self):
        u = np.sqrt(.5)
        corners = box(0, 0, 0, 1.) @ np.array([[u, u, 0], [-u, u, 0], [0., 0., 1.]])
        mesh = hull_mesh([corners, corners*.2])
        self.assertAlmostEqual(mesh["volume_m3"], 1.)
        self.assertEqual([len(mesh[k]) for k in ("vertices", "triangles", "edges")], [8, 12, 12])
        for a, b, c in np.array(mesh["vertices"])[mesh["triangles"]]:
            self.assertGreater(np.cross(b-a, c-a) @ a, 0)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            hull_mesh(corners * [1, 1, 0])

    def test_calibrated_frustum_reprojects_after_mount_and_yaw(self):
        calib = deepcopy(self.camera.config)
        calib["camera"].update(cx=306.7, cy=241.2, fy=402.)
        calib["mount"].update(roll_deg=-.24, pitch_deg=13., yaw_deg=-3., position_in_base_m=[.02, .04, 1.53])
        camera = PointCamera(calib)
        xy, yaw = [[-.25, -.82]], [2.75]
        origins, rotations = camera_poses(camera, xy, yaw)
        far = frustum(camera, origins[0], rotations[0], 3., .05)
        pixels = [np.ravel(camera.project(xy, yaw, p))[:3] for p in far]
        np.testing.assert_allclose(pixels, [[32, 24, 3], [608, 24, 3], [608, 456, 3], [32, 456, 3]])

    def test_every_vertex_must_fit_and_detail_is_a_depth_gate(self):
        # Camera-frame boxes. Second center fits, but a near corner violates the margin.
        boxes = [box(0, 0, 1), box(.58, 0, 1), box(0, 0, 2.7), box(0, 0, -.5)]
        def valid(**overrides):
            return screen_boxes(self.camera, boxes, np.zeros((1, 3)), np.eye(3)[None],
                                {**self.cfg, **overrides})[0]
        self.assertEqual(valid(), [{0}, set(), set(), set()])
        self.assertEqual(valid(frame_margin=0., min_reference_px=7.), [{0}, {0}, {0}, set()])

    def test_occlusion_and_member_count_are_separate(self):
        boxes = [box(0, 0, 1.), box(0, 0, 1.3), box(-.45, 0, 1), box(.45, 0, 1)]
        _, _, rects = screen_boxes(self.camera, boxes, np.zeros((1, 3)), np.eye(3)[None], self.cfg)
        image = render_depth(self.camera, np.zeros(3), np.eye(3), [planes(b) for b in boxes],
                             list(reversed(rects[0])), 160)
        self.assertEqual(image.owner[60, 80], 0)
        self.assertEqual(image.measure((1,), self.cfg)["visible_fraction"], 0.)
        joint = image.measure((0, 1), self.cfg)
        self.assertEqual((joint["visible_fraction"], joint["visible_members"]), (1., 1))
        self.assertEqual(joint["visible_pixels"], image.counts[0]*image.pixel_area)
        self.assertFalse(image.measure((0, 1), {**self.cfg, "min_visible_member_fraction": .6})["qualified"])
        # The center box sits between the left and right boxes in projection.
        # It blocks neither one, even though it overlaps the convex envelope.
        self.assertEqual(image.measure((2, 3), self.cfg)["visible_fraction"], 1.)

    def test_merging_needs_a_shared_view_and_bounds_the_whole_chain(self):
        boxes = np.array([box(0, 0, 1), box(.3, 0, 1), box(.7, 0, 1), box(.7, 0, 1.35)])
        def clusters(views, **overrides):
            return [r.members for r in cluster_tree(boxes, views, {**self.cfg, **overrides})]
        self.assertEqual(clusters([{1}, {1, 2}, {2}, set()]), [(0, 1), (2,), (3,)])
        self.assertEqual(clusters([{2}]*4, max_xy_span_m=.5, max_z_span_m=.3), [(0, 1), (2,), (3,)])
        self.assertEqual(clusters([{2}]*4, max_link_gap_m=.01), [(0,), (1,), (2,), (3,)])
        self.assertEqual(clusters([{2}]*4), [(0, 1, 2, 3)])

    def test_stations_respect_unknown_cells_and_start_component(self):
        grid = GridData.from_ros_occupancy_grid([0, -1, 0], 3, 1, 1., -.5, -.5, map_id="fixture")
        scene = scene_from_boxes(grid, self.fixture(box(1., 0., 1.)))
        def pool(x=0., **overrides):
            return station_pool(scene, self.robot, self.camera, dict(x=x, y=0.), {**self.cfg, **overrides})[0]
        self.assertEqual([s.position for s in pool()], [(0., 0.)])
        self.assertEqual(len(pool(start_component_only=False)), 2)
        with self.assertRaisesRegex(ValueError, "safe grid"):
            pool(x=1.)

    def test_joint_view_failure_splits_and_keeps_hidden_object(self):
        self.cfg.update(min_visible_member_fraction=1., yaw_step_deg=360.)
        scene = scene_from_boxes(self.grid, self.fixture(box(1., 0, 1.), box(1.3, 0, 1.)))
        result, _ = plan_regions(scene, self.robot, self.calibration, self.pose, self.plan)
        self.assertEqual(result["statistics"]["initial_regions"], 1)
        self.assertEqual(result["region_count"], 2)
        self.assertEqual(result["covered_region_ids"], ["R01"])
        self.assertEqual(result["regions"][1]["failure_reason"], "insufficient_visibility")
        self.assertEqual(result["visible_member_ids"], ["global-0"])

    def test_empty_and_out_of_range_targets(self):
        for items, status in [((), "empty_targets"), ((box(0., 0., 6.),), "partial")]:
            scene = scene_from_boxes(self.grid, self.fixture(*items))
            result, _ = plan_regions(scene, self.robot, self.calibration, self.pose, self.plan)
            self.assertEqual((result["status"], result["photo_count"]), (status, 0))
            if items:
                self.assertEqual(result["regions"][0]["failure_reason"], "outside_range")

    def test_audit_veto_changes_view_without_losing_target(self):
        self.cfg.update(yaw_step_deg=15.)
        scene = scene_from_boxes(self.grid, self.fixture(box(1., 0., 1.)))
        original = DepthImage.measure
        rejected = []

        def veto_first_audit(image, members, cfg):
            metrics = original(image, members, cfg)
            if image.owner.shape[1] == cfg["audit_width"] and not rejected:
                rejected.append(True)
                metrics["qualified"] = False
            return metrics

        with patch.object(DepthImage, "measure", veto_first_audit):
            plan, _ = plan_regions(scene, self.robot, self.calibration, self.pose, self.plan)
        self.assertEqual(plan["status"], "complete")
        self.assertFalse(plan["audit"]["unresolved"])
        self.assertEqual(len(plan["audit"]["attempts"]), 2)
        _, bad_yaw, _ = plan["audit"]["attempts"][0]["rejected"][0]
        self.assertNotEqual(plan["anchors"][0]["observations"][0]["yaw_index"], bad_yaw)

    def test_frustum_display_includes_back_face_beyond_center_range(self):
        self.cfg.update(yaw_step_deg=360., min_reference_px=6.)
        scene = scene_from_boxes(self.grid, self.fixture(box(2.95, 0., 1., .6)))
        plan, _ = plan_regions(scene, self.robot, self.calibration, self.pose, self.plan)
        view = plan["anchors"][0]["observations"][0]
        self.assertAlmostEqual(view["frustum_depth_m"], 3.25)
        np.testing.assert_allclose(np.asarray(view["frustum_far"])[:, 0], 3.25)

    def test_full_grid_export_preserves_unknowns_and_positive_y(self):
        grid = dict(origin=[-3, -2], resolution=.1, rows=[".#?", "?.."])
        safe = np.array([[False, False, False], [False, True, True]])
        floor = _floor(grid, safe)
        self.assertEqual(floor["runs_bottom_up"], [[1, 3, 0, "s"], [0, 1, 1, "."], [1, 2, 1, "#"]])

    def test_configuration_validated_including_cli_overrides(self):
        zeros = {k: 0 for k in self.cfg["score_weights"]}
        for key, bad in (("frame_margin", .5), ("station_spacing_m", -1), ("max_link_gap_m", float("nan")),
                         ("start_component_only", 1), ("min_visible_member_fraction", 1.001),
                         ("score_weights", zeros), ("min_reference_px", 0), ("sample_width", 3.5),
                         ("audit_width", 16), ("yaw_step_deg", 0), ("detail_saturation", .5),
                         ("typo", 42)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_region_settings({**self.cfg, key: bad})
        validate_region_settings({**self.cfg, "min_visible_member_fraction": 0, "frame_margin": 0})

    def test_archive_checksum_and_no_live_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan = self.archive(Path(tmp), box(1., 0., 1.))
            (scan / "input.json.gz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                read_scan(scan)
            buf = io.StringIO()
            with patch("falhv2.capabilities.CapabilityRegistry") as registry, redirect_stdout(buf):
                code = main(["plan-anchors", "--region-scan", str(scan)])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(buf.getvalue())["published"])
            registry.assert_not_called()

    def test_archived_cli_and_standalone_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan = self.archive(root, box(1., -.15, 1.), box(1., .15, 1.))
            out = root / "result"
            before = (scan / "input.json.gz").read_bytes()
            buf = io.StringIO()
            with patch("falhv2.capabilities.CapabilityRegistry") as registry, redirect_stdout(buf):
                code = main(["plan-anchors", "--region-scan", tmp, "--yaw-step-deg", "45",
                             "--station-spacing-m", "0", "--output-dir", str(out)])
            self.assertEqual(code, 0, buf.getvalue())
            registry.assert_not_called()
            result = json.loads((out/"region_plan.json").read_text())
            summary = json.loads(buf.getvalue())
            self.assertTrue(summary["dry_run"])
            self.assertFalse(summary["published"])
            self.assertEqual((result["status"], result["region_count"], result["photo_count"]), ("complete", 1, 1))
            self.assertEqual(result["visible_member_ids"], ["global-0", "global-1"])
            self.assertEqual(result["statistics"]["yaw_count"], 8)
            self.assertEqual(result["comparison"]["region_plan"]["strict_object_count"], 2)
            self.assertEqual(result["comparison"]["object_plan"], result["comparison"]["object_plan_filtered"])
            self.assertIn("frustum_inner", result["anchors"][0]["observations"][0])
            self.assertEqual(yaml.safe_load((out/"parameters.yaml").read_text()), result["parameters"])
            html = (out/"index.html").read_text()
            self.assertNotIn("__REGION_DATA__", html)
            self.assertNotIn("<script src", html)
            self.assertIn("runs_bottom_up", html)
            self.assertIn("optical_rotation", html)
            self.assertEqual(before, (scan / "input.json.gz").read_bytes())
            no_files = run_scan(scan, self.plan, export=False, output_dir=root/"unused")
            self.assertNotIn("viewer", no_files)
            self.assertFalse((root/"unused").exists())
            with self.assertRaises(FileExistsError):
                run_scan(scan, self.plan, output_dir=out)


if __name__ == "__main__":
    unittest.main()
