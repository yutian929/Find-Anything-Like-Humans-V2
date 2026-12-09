"""Exercise the instance plugin through the actual L3 stream and SQL writers."""

from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.algorithm import InstanceMapAlgorithm
from falhv2.map_maintainer.object_map.instance_mapping.config import load_config
from falhv2.map_maintainer.object_map.instance_mapping.frontend.instance_geometry import _fit_measured_partial_box
from falhv2.map_maintainer.object_map.instance_mapping.frontend.observations import _voxel_representatives
from falhv2.map_maintainer.object_map.instance_mapping.frontend.person_filter import person_overlap
from falhv2.map_maintainer.object_map.instance_mapping.frontend.rgbd import Camera, project_depth
from falhv2.map_maintainer.object_map.instance_mapping.frontend.segmenter import instance_id_image
from falhv2.config import load_config as load_system_config
from falhv2.map_maintainer.object_map.store import ObjectMapStore
from falhv2.map_maintainer.online import run_parallel_map_daemon
from falhv2.robot_adapter.adapters.mock import MockRobotAdapter


def synthetic_detection(capture, source):
    camera = capture.camera
    height, width = capture.raw_depth_m.shape
    dx, dy = np.meshgrid(np.linspace(-0.08, 0.08, 13), np.linspace(-0.08, 0.08, 13))
    points = np.column_stack((dx.ravel(), dy.ravel(), np.full(dx.size, 1.5)))
    pose = camera.target_from_camera
    xyz = (points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)
    box = SimpleNamespace(center_xyz_m=xyz.mean(axis=0),
                          size_xyz_m=np.maximum(np.ptp(xyz, axis=0), 0.01), yaw_rad=0.0)
    item = SimpleNamespace(instance_id=1, box=box, xyz=xyz, truncated_image_edges=[])
    mask = np.zeros((height, width), dtype=bool)
    uv = points @ camera.K.T
    x, y = np.rint(uv[:, :2] / uv[:, 2:3]).astype(int).T
    x, y = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    mask[y.min():y.max() + 1, x.min():x.max() + 1] = True
    return SimpleNamespace(ids=mask, rgb=capture.bgr[:, :, ::-1], person_mask=None,
                           cleaned=[item], detections=[{"label": "test", "score": 1.0}],
                           masks=mask[np.newaxis])


class InstanceL3Tests(unittest.TestCase):
    def test_observation_voxels_keep_first_point_in_sorted_order(self):
        xyz = np.array([[0.042, 0.001, 0.021], [-0.013, 0.002, 0.099], [0.040, 0.004, 0.020],
                        [-0.010, 0.004, 0.092], [0.042, -0.001, 0.021]], dtype=np.float32)
        np.testing.assert_array_equal(_voxel_representatives(xyz), [1, 4, 0])
        self.assertEqual(len(_voxel_representatives(xyz[:0])), 0)

    def test_projection_keeps_calibrated_pixel_and_world_point_alignment(self):
        intrinsics = np.array([[2.0, 0.0, 0.5], [0.0, 4.0, 1.0], [0.0, 0.0, 1.0]])
        pose = np.array([[0.0, -1.0, 0.0, 0.25], [1.0, 0.0, 0.0, -0.5], [0.0, 0.0, 1.0, 1.5],
                         [0.0, 0.0, 0.0, 1.0]])
        depth = np.array([[1, np.nan, 0.05], [5, 2, 3]], dtype=np.float32)
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        ids = np.arange(6, dtype=np.uint16).reshape(2, 3)
        cloud = project_depth(depth, rgb, ids, Camera(intrinsics, pose, "map"), (0.1, 4.0))
        pixels = np.array([0, 4, 5])
        np.testing.assert_array_equal(cloud.pixel_indices, pixels)
        np.testing.assert_array_equal(cloud.instance_ids, ids.ravel()[pixels])
        np.testing.assert_array_equal(cloud.rgb, rgb.reshape(-1, 3)[pixels])
        np.testing.assert_array_equal(cloud.xyz, [[0.50, -0.75, 2.5], [0.25, 0.0, 3.5], [0.25, 1.75, 4.5]])

    def test_instance_pixel_priority_for_equal_and_smaller_masks(self):
        masks = np.array([[[1, 1, 0], [1, 1, 0]],
                          [[0, 1, 1], [0, 1, 1]],
                          [[0, 0, 0], [0, 1, 0]]], dtype=bool)
        ids, areas = instance_id_image(masks)
        np.testing.assert_array_equal(ids, [[1, 2, 2], [1, 3, 2]])
        np.testing.assert_array_equal(areas, [4, 4, 1])

    def test_person_overlap_keeps_zero_fractions_for_unmasked_frames(self):
        masks = np.array([[[True, True], [False, False]], [[False, False], [False, False]]])
        people = np.zeros((2, 2), dtype=bool)
        reject, fractions, pixels = person_overlap(masks, people, 0.20)
        np.testing.assert_array_equal(reject, [False, False])
        np.testing.assert_array_equal(fractions, [0.0, 0.0])
        np.testing.assert_array_equal(pixels, [0, 0])
        people[0, 0] = True
        reject, fractions, pixels = person_overlap(masks, people, 0.20)
        np.testing.assert_array_equal(reject, [True, False])
        np.testing.assert_array_equal(fractions, [0.5, 0.0])
        np.testing.assert_array_equal(pixels, [1, 0])

    def test_partial_footprint_requires_connected_measured_area(self):
        x, y = np.meshgrid(np.linspace(0.0, 1.1, 140), np.linspace(0.0, 0.75, 100))
        xyz = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.48))).astype(np.float32)
        depth = 1.25 + 1.15 * xyz[:, 0]
        fit, retained = _fit_measured_partial_box(xyz, depth, depth)
        self.assertEqual(fit.orientation_source, "measured_partial_footprint")
        self.assertGreater(np.ptp(depth), 0.60)
        self.assertGreater(len(retained), 0.8 * len(xyz))
        self.assertTrue(np.allclose(fit.size_xyz_m[:2], (1.1, 0.75), atol=0.04))
        self.assertIsNone(_fit_measured_partial_box(xyz, depth, depth + 0.20))

        corners_and_bridge = (((x.ravel() < 0.10) | (x.ravel() > 1.0))
                              & ((y.ravel() < 0.10) | (y.ravel() > 0.65)))
        corners_and_bridge |= np.abs(y.ravel() - 0.68 * x.ravel()) < 0.015
        walls = (x.ravel() < 0.06) | (y.ravel() < 0.06)
        disconnected = (x.ravel() < 0.32) | (x.ravel() > 0.78)
        for mask in (corners_and_bridge, walls, disconnected):
            self.assertIsNone(_fit_measured_partial_box(xyz[mask], depth[mask], depth[mask]))

    def test_stream_publishes_boxes_and_resume_keeps_instance_id(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = load_config(load_system_config().l3["object_map"])
            cfg = replace(cfg, tracking={**cfg.tracking, "confirm_span_s": 0.0},
                          textregion=replace(cfg.textregion, enabled=False),
                          textregion_detail=replace(cfg.textregion_detail, enabled=False),
                          rerun=replace(cfg.rerun, mode="off"),
                          search=replace(cfg.search, viser_enabled=False, http_enabled=False),
                          map_database=replace(cfg.map_database, enabled=True, path=root / "checkpoint.sqlite3",
                                               checkpoint_interval_s=60),
                          live=replace(cfg.live, output_root=root / "exports", save_snapshot=False))
            endpoint = f"ipc://{root / 'l2.ipc'}"
            object_path = root / "object.db"
            l3 = {
                "maps": {"object_db": str(object_path), "snapshot_db": str(root / "snapshot.db"),
                         "snapshots_dir": str(root / "snapshots")},
                "map_maintainer": {"reset_dual_map_on_start": False, "max_frames": 4},
                "robot_adapter": {"stream_endpoint": endpoint},
                "snapshot_maintainer": {},
                "object_map": load_system_config().l3["object_map"],
            }

            def run(options):
                algorithm = InstanceMapAlgorithm(options)
                algorithm.frontend = SimpleNamespace(process=synthetic_detection)
                process_frame = algorithm.process_frame
                received = []

                def process_with_duplicate(frame, grid, previous_boxes):
                    received.append(frame)
                    if len(received) == 2:
                        frame = received[0]
                    return process_frame(frame, grid, previous_boxes)

                with patch.object(algorithm, "process_frame", side_effect=process_with_duplicate):
                    self.assertEqual(run_parallel_map_daemon(l3, algorithm), 0)
                self.assertEqual(len(received), 5)
                return ObjectMapStore(object_path).read_boxes()

            adapter = MockRobotAdapter({"stream_endpoint": endpoint})
            adapter.start()
            try:
                first = run(cfg)
                self.assertEqual(first["revision"], 4)
                self.assertEqual([box["id"] for box in first["boxes"]], [1])
                self.assertEqual(np.shape(first["boxes"][0]["corners_map"]), (8, 3))
                self.assertFalse(cfg.live.output_root.exists())
                checkpoint = root / "checkpoint.sqlite3"
                with sqlite3.connect(checkpoint) as db:
                    self.assertEqual(db.execute("SELECT frame_index FROM map_meta").fetchone(), (3,))

                resumed = replace(cfg, live=replace(cfg.live, save_snapshot=True))
                second = run(resumed)
                self.assertEqual([box["id"] for box in second["boxes"]], [1])
                self.assertEqual(second["revision"], first["revision"] + 4)
                with sqlite3.connect(checkpoint) as db:
                    self.assertEqual(db.execute("SELECT frame_index FROM map_meta").fetchone(), (7,))
                export, = resumed.live.output_root.iterdir()
                self.assertEqual({path.name for path in export.iterdir()},
                                 {"map.json", "instances.npz", "summary.json"})
            finally:
                adapter.stop()
