"""Scene checks must preserve true surfaces sharing a label or map edge."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.models import Observation, Box
from falhv2.map_maintainer.object_map.instance_mapping.mapping.scene_geometry import check_scene
from falhv2.map_maintainer.object_map.instance_mapping.mapping.box_review import large_clear_volume, weak_box_support


class SceneGeometryTests(TestCase):
    def setUp(self):
        self.frame = SimpleNamespace(T_map_camera=np.eye(4), raw_depth=np.full((64, 64), 5.),
                                     K=np.array([[32., 0, 32], [0, 32., 32], [0, 0, 1.]]), person_mask=None)
        self.frame.T_map_camera[2, 3] = 1.5
        self.grid = SimpleNamespace(origin=(-1., -2.), width=30, height=40, resolution=.1,
                                    rows=tuple('.'*24+'##'+'....' for _ in range(40)))

    def obs(self, xyz, name="cabinet"):
        box = Box((xyz.max(0)+xyz.min(0))/2, np.maximum(.01, np.ptp(xyz, axis=0)), 0.)
        return Observation(1, name, .9, box, xyz, np.zeros_like(xyz), np.arange(len(xyz)), (0, 0, 64, 64))

    def test_occluded_map_edge_and_unbounded_extension(self):
        a = np.linspace(-.3, .3, 120)
        xyz = np.c_[np.full(120, 1.4), a, a+1]
        xyz[-30:, 0] = 3.5
        obj = self.obs(xyz)
        trimmed = check_scene(obj, self.frame, self.grid, 0.)
        self.assertEqual(len(trimmed.xyz), 90)
        np.testing.assert_array_equal(trimmed.pixels, obj.pixels[:90])
        self.assertLess(trimmed.box.size[0], .1)
        self.assertIsNone(check_scene(self.obs(xyz[-30:]), self.frame, self.grid, 0.))
        self.grid.rows = tuple('.'*30 for _ in range(40))
        self.assertIs(check_scene(obj, self.frame, self.grid, 0.), obj)

    def test_floor_and_reflections(self):
        x, y = np.meshgrid(np.linspace(-1., 1., 16), np.linspace(-.5, .5, 12))
        xyz = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        rug = self.obs(xyz, 'mat')
        self.assertIs(check_scene(rug, self.frame, None, 0.), rug)
        self.assertIsNone(check_scene(self.obs(xyz - [0, 0, .30]), self.frame, None, 0.))
        mirror = self.obs(xyz + [0, 0, 1.], 'mirror')
        self.assertIs(check_scene(mirror, self.frame, None, 0.), mirror)
        split = np.vstack([mirror.xyz, mirror.xyz + [0, 0, 1.]])
        self.assertIsNone(check_scene(self.obs(split, 'mirror'), self.frame, None, 0.))

    def test_depth_layers_need_evidence_beyond_the_detector_name(self):
        x, y = np.meshgrid(np.linspace(-.6, .6, 16), np.linspace(-.5, .5, 12))
        xyz = np.c_[x.ravel(), y.ravel(), np.where(x.ravel() < 0, 2.5, 3.5)]
        depth = xyz[:, 2] - self.frame.T_map_camera[2, 3]
        for label in ("mirror", "window screen", "cabinet", "unknown", "任意标签"):
            with self.subTest(label=label):
                obs = self.obs(xyz, label)
                self.frame.depth_hint = None
                self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
                self.frame.depth_hint = np.zeros_like(self.frame.raw_depth)
                # A consistent offset on both layers must not remove either.
                self.frame.depth_hint.ravel()[obs.pixels] = depth + .3
                self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
                self.frame.depth_hint.ravel()[obs.pixels] = 1.5
                self.assertIsNone(check_scene(obs, self.frame, None, 0.))
                self.frame.person_mask = self.frame.depth_hint > 0
                self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
                self.frame.person_mask = None

    def test_hollow_planes_and_camera_inside(self):
        x, y = np.meshgrid(np.linspace(-1., 1., 18), np.linspace(-1., 1., 18))
        base = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        wall = np.c_[x.ravel(), np.ones(y.size), y.ravel()+1.]
        obj = self.obs(np.vstack([base,wall]))
        self.assertEqual(weak_box_support(obj.box, obj.xyz), 'floor_and_wall')
        box = Box(np.array([0.,0.,2.]),np.full(3, 2.),0.)
        self.assertTrue(large_clear_volume(box,self.frame))
        self.frame.raw_depth.fill(0)
        self.assertIsNone(large_clear_volume(box,self.frame))

    def test_visible_beyond_navigation_obstacle_requires_external_raw_depth(self):
        from dataclasses import replace
        # The camera looks along map X, over an occupied band on the ground.
        self.frame.T_map_camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        v, u = np.mgrid[30:36, 30:36].reshape(2, -1)
        obj = replace(self.obs(np.c_[np.full(u.size, 3.), (32-u)*3/32, 1.5+(32-v)*3/32]),
                      pixels=64*v+u, mask_bbox=(30, 30, 36, 36))
        self.frame.raw_depth.fill(1.)
        self.frame.raw_depth[v, u] = 3.
        self.assertIsNone(check_scene(obj, self.frame, self.grid, 0.))
        self.frame.raw_depth[10:25, 10:45] = 3.4
        self.assertIs(check_scene(obj, self.frame, self.grid, 0.), obj)
        self.frame.person_mask = self.frame.raw_depth > 3.
        self.assertIsNone(check_scene(obj, self.frame, self.grid, 0.))
        self.frame.person_mask = None
        self.frame.raw_depth[v, u] = 0.
        self.assertIsNone(check_scene(obj, self.frame, self.grid, 0.))

    def test_single_occupied_cell_does_not_occlude_entire_object(self):
        self.grid.rows = tuple('.'*24+'#'+'.....' if i == 19 else '.'*30 for i in range(40))
        axis = np.linspace(0., .08, 60)
        obj = self.obs(np.c_[np.full(60, 3.5), axis, 1.5+axis])
        self.assertIs(check_scene(obj, self.frame, self.grid, 0.), obj)

    def test_keep_real_mat_and_mark_heavily_cut_observation_as_partial(self):
        x, y = np.meshgrid(np.linspace(-1., 1., 16), np.linspace(-.5, .5, 12))
        xyz = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        xyz[:48, 2] = -.35
        mat = check_scene(self.obs(xyz, 'mat'), self.frame, None, 0.)
        self.assertTrue(mat.box.partial)
        self.assertEqual(len(mat.xyz), 144)
        self.assertTrue(np.all(mat.xyz[:, 2] == 0))

    def test_volume_behind_an_opening_vs_a_door_seen_edge_on(self):
        along, width = np.meshgrid(np.linspace(2., 5., 16), np.linspace(-.6, .6, 12))
        ground = np.c_[along.ravel(), width.ravel(), np.zeros(width.size)]
        rear = np.c_[np.full(width.size, 5.), width.ravel(), (along.ravel()-2.)*.8]
        room = self.obs(np.vstack([ground, rear]), 'cabinet')
        self.assertIsNone(check_scene(room, self.frame, None, 0.))
        side = np.c_[along.ravel(), np.zeros(width.size), (width.ravel()+.6)*2]
        door = self.obs(side, 'door')
        self.assertIs(check_scene(door, self.frame, None, 0.), door)

    def test_clipped_foreground_survives_but_continuous_slopes_are_not_cut(self):
        from dataclasses import replace
        x, z = np.meshgrid(np.linspace(1., 1.5, 12), np.linspace(.4, 1.4, 16))
        face = np.c_[x.ravel(), x.ravel()*.03, z.ravel()]
        floor = np.c_[np.linspace(1.9, 2.6, 125), np.linspace(-.06, .12, 125), np.zeros(125)]

        def clipped(points):
            obs = self.obs(points)
            return replace(obs, box=replace(obs.box, partial=True))

        trimmed = check_scene(clipped(np.vstack([face, floor])), self.frame, None, 0.)
        np.testing.assert_array_equal(trimmed.xyz, face)
        self.assertTrue(trimmed.box.partial)
        slope = clipped(np.c_[np.linspace(1., 3., 150), np.zeros(150), np.linspace(.2, 1.4, 150)])
        self.assertIs(check_scene(slope, self.frame, None, 0.), slope)

    def test_curtain_folds_and_stray_depth(self):
        x, z = np.meshgrid(np.linspace(-1., 1., 16), np.linspace(.3, 2., 16))
        xyz = np.c_[x.ravel(), .07*np.sin(x.ravel()*30), z.ravel()]
        curtain = self.obs(xyz, 'curtain')
        self.assertIs(check_scene(curtain, self.frame, None, 0.), curtain)
        points = xyz.copy()
        points[::8, 1] += .7
        trimmed = check_scene(self.obs(points, 'curtain'), self.frame, None, 0.)
        self.assertLess(np.max(np.abs(trimmed.xyz[:, 1])), .08)
        self.assertGreater(len(trimmed.xyz), .8*len(xyz))

    def test_upright_surface_rejects_only_detached_sparse_background(self):
        x, z = np.meshgrid(np.linspace(-1., 1., 16), np.linspace(.3, 2., 16))
        face = np.c_[x.ravel(), 2 + .07*np.sin(x.ravel()*30), z.ravel()]
        sparse = face.copy()
        sparse[::8, 1] += .7
        for label in ("curtain", "drapes", "partition", "unknown", "隔板"):
            for angle in (0., .67, 2.2):
                with self.subTest(label=label, angle=angle):
                    c, s = np.cos(angle), np.sin(angle)
                    rotated = sparse @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                    result = check_scene(self.obs(rotated, label), self.frame, None, 0.)
                    np.testing.assert_array_equal(result.pixels, np.flatnonzero(np.arange(len(face)) % 8))

        foreground = face.copy()
        foreground[::8, 1] -= .7
        parallel = face.copy()
        parallel[::17, 1] += .7
        side = np.c_[np.ones(32), np.linspace(2., 2.7, 32), np.linspace(.3, 2., 32)]
        for xyz in (foreground, parallel, np.vstack([face, side]), np.vstack([face, face + [0., .7, 0.]])):
            item = self.obs(xyz, "curtain")
            self.assertIs(check_scene(item, self.frame, None, 0.), item)

    def test_background_volume_requires_a_nearby_rim_across_the_mask_height(self):
        from dataclasses import replace
        x, y = np.meshgrid(np.arange(16, 48), np.arange(16, 48))
        depth = 3. + .9 * np.cos(x/4) * np.sin(y/5)
        points = np.stack(((x-32)*depth/32, (y-32)*depth/32, 1.5+depth), axis=-1)
        cells = np.zeros((8, 8), bool)
        cells[2:6, 2:6] = True
        obs = replace(self.obs(points.reshape(-1, 3), "unknown"), pixels=(64*y+x).ravel(),
                      mask_cells=cells.ravel(), mask_bbox=(16, 16, 48, 48))
        self.frame.raw_depth[y, x] = depth
        self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
        self.frame.raw_depth[:8] = 1.
        self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
        self.frame.raw_depth.fill(1.)
        self.frame.raw_depth[y, x] = depth
        self.assertIsNone(check_scene(obs, self.frame, None, 0.))
        self.frame.person_mask = self.frame.raw_depth == 1.
        self.assertIs(check_scene(obs, self.frame, None, 0.), obs)

    def test_spread_on_vertical_sheet_requires_independent_depth_support(self):
        from dataclasses import replace
        self.frame.T_map_camera[:3, :3] = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        x, y = np.meshgrid(np.arange(20, 44), np.arange(20, 44))
        depth = 3. + np.random.default_rng(51).normal(0, .125, size=x.shape)
        points = np.stack(((x-32)*depth/32, depth, 1.5+(32-y)*depth/32), axis=-1)
        obs = replace(self.obs(points.reshape(-1, 3), "unknown"), pixels=(64*y+x).ravel())
        self.frame.raw_depth[y, x] = depth
        self.frame.depth_hint = self.frame.raw_depth.copy()
        self.assertIs(check_scene(obs, self.frame, None, 0.), obs)
        self.frame.depth_hint.fill(3.)
        trimmed = check_scene(obs, self.frame, None, 0.)
        self.assertLess(len(trimmed.xyz), len(obs.xyz))
        self.assertGreater(len(trimmed.xyz), .75 * len(obs.xyz))
        self.assertLess(np.ptp(trimmed.xyz[:, 1]), .40)
        # A wide unsupported interval between two fragments must not become
        # the interior of a solid panel on the strength of completion alone.
        separated = obs.xyz.copy()
        separated[separated[:, 0] > 0, 0] += 1.
        split = replace(self.obs(separated), pixels=obs.pixels)
        self.assertIsNone(check_scene(split, self.frame, None, 0.))
        # A small number of high-residual points is insufficient for a refit.
        sparse = obs.xyz.copy()
        sparse[:, 1] = 3. + np.clip(sparse[:, 1] - 3., -.14, .14)
        sparse[::30, 1] += .23
        sparse[1::30, 1] -= .23
        uncertain = replace(self.obs(sparse), pixels=obs.pixels)
        self.assertIs(check_scene(uncertain, self.frame, None, 0.), uncertain)
        self.frame.depth_hint.fill(0.)
        self.assertIs(check_scene(obs, self.frame, None, 0.), obs)

    def test_clipped_whites_must_be_flush_with_measured_floor(self):
        from dataclasses import replace
        self.frame.T_map_camera[:3, :3] = np.diag([1., -1., -1.])
        self.frame.raw_depth.fill(1.5)
        x,y = np.meshgrid(np.arange(24, 40), np.arange(24, 40))
        xyz = np.c_[(x.ravel()-32)*1.5/32, (32-y.ravel())*1.5/32, np.zeros(x.size)]
        cells = np.zeros((8, 8), dtype=bool)
        cells[3:5, 3:5] = True
        patch = replace(self.obs(xyz, 'mat'), pixels=(64*y+x).ravel(), mask_cells=cells.ravel(),
                        colors=np.full(xyz.shape, 255, np.uint8))
        self.assertIsNone(check_scene(patch, self.frame, None, 0.))
        for light in [replace(patch, colors=patch.colors-20),
                      replace(patch, xyz=xyz+[0.,0.,.06]),
                      replace(patch, mask_cells=None)]:
            self.assertIs(check_scene(light, self.frame, None, 0.), light)
        self.frame.person_mask = np.ones((64, 64), bool)
        self.assertIs(check_scene(patch, self.frame, None, 0.), patch)
        self.frame.person_mask = None
        self.frame.raw_depth.fill(0.)
        self.assertIs(check_scene(patch, self.frame, None, 0.), patch)
