"""Join opposing observations only across a genuinely shared two-face patch."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.complementary_edges import complementary_edges
from falhv2.map_maintainer.object_map.instance_mapping.mapping.shape import axes
from falhv2.map_maintainer.object_map.instance_mapping.mapping.track_state import Track, TrackerConfig, _Surface
from falhv2.map_maintainer.object_map.instance_mapping.models import Box


STAMP = 12_000_000_000
CONFIG = TrackerConfig(refresh_surfaces=True, complement_views=True)


def pair(yaw=.42, mirrored=1.):
    rng = np.random.default_rng(81)
    origin, rotation = np.array([2., -1., .48]), axes(yaw)
    rotation[:, 1] *= mirrored

    def track(number, center, size, patches, observer):
        xyz = np.vstack([rng.uniform(low, high, (n, 3)) for n, low, high in patches])
        xyz = xyz @ rotation.T + origin
        # An exposure difference should not hide the same measured faces.
        surface = _Surface(xyz, np.full(xyz.shape, 115 * number, np.uint8), np.ones(len(xyz), bool))
        box = Box(origin + rotation @ center, np.array(size), yaw, number == 1)
        view = SimpleNamespace(observer=origin + rotation @ observer)
        return Track(number, box, surface, number * 10**9, STAMP if number == 1 else STAMP//2, view,
                     global_id=number, hits=24 if number == 1 else 7, anchor=box,
                     semantic_feature=np.array([1., 0.]) if number == 1 else np.array([.8, .6]),
                     state="present" if number == 1 else "occluded")

    body = track(1, [0., 0., 0.], [.60, .90, .30], [
        (800, [-.30, -.45, .14], [.30, .45, .16]),
        (360, [-.31, -.45, -.15], [-.29, .45, .15]),
        (300, [-.30, .44, -.15], [.30, .46, .15]),
    ], [-1.2, 0., 1.])
    edge = track(2, [.40, .33, 0.], [1.1, .24, .30], [
        (320, [-.15, .21, .14], [.95, .45, .16]),
        (680, [-.15, .44, -.15], [.95, .46, .15]),
    ], [1.8, .90, 1.])
    return body, edge


def matches(*tracks, separate=False):
    return list(complementary_edges(tracks, STAMP, lambda a, b: separate, CONFIG))


class ComplementaryEdgeTests(TestCase):
    def test_union_keeps_clipped_heading_and_only_original_measured_samples(self):
        for angle, sign in [(.42, 1.), (-1.27, 1.), (2.81, -1.)]:
            with self.subTest(angle=angle, sign=sign):
                body, edge = pair(angle, sign)
                edge.surface.measured[-20:] = False
                (a, b, (merged, box, _)), = matches(edge, body)
                self.assertIs(a, body)
                self.assertIs(b, edge)
                self.assertEqual(box.yaw, body.box.yaw)
                self.assertTrue(box.partial)
                self.assertGreater(box.size[0], 1.15)
                self.assertLess(box.size[1], .95)
                self.assertTrue(merged.measured.all())
                source = set(map(tuple, np.vstack([body.xyz, edge.surface.measured_xyz])))
                self.assertTrue(all(tuple(point) in source for point in merged.xyz))
                self.assertLessEqual(len(merged.xyz), CONFIG.surface_points)

    def test_closed_reading_is_not_pending_motion(self):
        body, edge = pair()
        hinge = SimpleNamespace(verified=False, side=0, angle=0., pending=SimpleNamespace(side=0))
        edge.articulation = hinge
        self.assertTrue(matches(body, edge))
        hinge.pending = SimpleNamespace(side=1)
        self.assertFalse(matches(body, edge))

    def test_stationary_plane_needs_an_independently_supported_measured_corner(self):
        body, original = pair(yaw=0.)
        body.labels = Counter({"bench": 8})
        hinge = dict(verified=True, whole=True, angle=0., side=0, pending=None,
                     moving_points=None, point_surface=None, interior=None)
        planes = original.xyz[320:] + [0., .04, 0.]
        thin = _Surface(planes, original.colors[320:], np.ones(len(planes), bool))
        view = SimpleNamespace(observer=original.last_view.observer,
                               surface=original.surface, feature=original.semantic_feature)
        box = replace(original.box, center=body.box.center + [.4, .49, 0.],
                      size=np.array([1.1, .055, .30]))
        edge = replace(original, surface=thin, box=box, last_view=view,
                       labels=Counter({"garden bench": 4}), articulation=SimpleNamespace(**hinge),
                       semantic_feature=np.array([.745, .667]))
        (a, b, (merged, _, _)), = matches(body, edge)
        self.assertIs(b, edge)
        source = set(map(tuple, np.vstack([body.xyz, original.xyz])))
        self.assertTrue(all(tuple(point) in source for point in merged.xyz))
        self.assertFalse(matches(body, edge, separate=True))
        for changes in [dict(angle=.3), dict(side=1), dict(pending=object()),
                        dict(point_surface=thin), dict(moving_points=np.arange(40)), dict(whole=False)]:
            motion = SimpleNamespace(**(hinge | changes))
            self.assertFalse(matches(body, replace(edge, articulation=motion)))
        self.assertFalse(matches(body, replace(edge, labels=Counter({"garden chair": 5}))))
        self.assertFalse(matches(body, replace(edge, surface=replace(thin, xyz=planes + [0., .1, 0.]))))
        for patch in [thin, replace(original.surface, xyz=original.xyz + [0., 0., .09]),
                      replace(original.surface, measured=np.arange(len(original.xyz)) > 250)]:
            bad = SimpleNamespace(**(vars(view) | dict(surface=patch)))
            self.assertFalse(matches(body, replace(edge, last_view=bad)))

    def test_stationary_reference_requires_two_faces_in_both_surfaces(self):
        for angle, sign in [(.33, -1.), (-1.28, 1.)]:
            body, edge = pair(angle, sign)
            body.labels = Counter({"surface": 9})
            edge.labels = Counter({"unrelated name": 7})
            # Differing sample densities, independent of class or global ID.
            patch = _Surface(edge.xyz[::2], edge.colors[::2], edge.surface.measured[::2])
            view = SimpleNamespace(observer=edge.last_view.observer, surface=patch,
                                   feature=edge.semantic_feature)
            hinge = dict(verified=True, whole=True, angle=0., side=0, pending=None,
                         moving_points=None, point_surface=None, interior=None)
            edge = replace(edge, last_view=view, articulation=SimpleNamespace(**hinge))
            self.assertEqual(len(matches(body, edge)), 1)
            self.assertFalse(matches(body, edge, separate=True))
            for changes in (dict(side=1), dict(angle=.3), dict(pending=SimpleNamespace(side=1)),
                            dict(whole=False), dict(moving_points=np.array([1])), dict(interior=patch)):
                changed = SimpleNamespace(**(hinge | changes))
                self.assertFalse(matches(body, replace(edge, articulation=changed)))
            plane = _Surface(patch.xyz[160:], patch.colors[160:], patch.measured[160:])
            for other in (None, plane, edge.surface, replace(patch, xyz=patch.xyz + [0., 0., .25])):
                bad = SimpleNamespace(**(vars(view) | dict(surface=other)))
                self.assertFalse(matches(body, replace(edge, last_view=bad)))
            self.assertFalse(matches(body, replace(edge, motion_origin=edge.box)))

    def test_narrow_top_needs_distinct_corroborating_samples_inside_the_inset(self):
        body, edge = pair(yaw=0.)
        origin = body.box.center

        def measured(track, points):
            n = len(points)
            return replace(track, surface=_Surface(points, track.colors[:n], np.ones(n, bool)))

        # Only nine top samples are fully inside the 7 cm inset. The rest
        # sit 6 cm in from the side, too close to count on their own.
        x = np.linspace(-.12, .26, 9)
        direct = np.column_stack([x, np.full(9, .35), np.full(9, .15)]) + origin
        rim = direct + [0., .04, 0.]
        witness = rim - [0., .025, 0.]
        body_xyz = body.xyz.copy()
        body_xyz[:9] = witness
        body = measured(body, body_xyz)

        def strip(extra):
            return measured(edge, np.vstack([direct, extra, edge.xyz[320:]]))

        self.assertEqual(len(matches(body, strip(rim))), 1)
        self.assertFalse(matches(body, strip(np.empty((0, 3)))))
        self.assertFalse(matches(body, strip(np.repeat(rim[:1], 9, axis=0))))
        self.assertFalse(matches(body, strip(rim - [0., 0., .07])))

    def test_one_face_or_an_abutting_edge_is_not_shared_geometry(self):
        a, b = pair()
        for subset in (slice(0, 320), slice(320, None)):
            points = b.xyz[subset]
            one = _Surface(points, b.colors[subset], np.ones(len(points), bool))
            self.assertFalse(matches(a, replace(b, surface=one)))
        offset = .46 * axes(a.box.yaw)[:, 0]
        neighbour = replace(b, box=replace(b.box, center=b.box.center + offset),
                            surface=replace(b.surface, xyz=b.xyz + offset))
        self.assertFalse(matches(a, neighbour))

    def test_ambiguous_owner_or_independent_observations_are_vetoes(self):
        a, b = pair()
        self.assertFalse(matches(a, b, separate=True))
        self.assertFalse(matches(a, b, replace(a, global_id=3)))
        self.assertFalse(matches(a, b, replace(b, global_id=3)))
        self.assertFalse(matches(a, replace(b, last_seen_ns=STAMP)))

    def test_no_join_on_motion_same_view_or_insufficient_measured_support(self):
        body, piece = pair()
        for changes in (dict(state="moving"), dict(pending_move=object()),
                        dict(articulation=SimpleNamespace(verified=True)),
                        dict(last_motion_ns=1), dict(negative_hits=1), dict(last_view=body.last_view),
                        dict(semantic_feature=np.array([0., 1.])),
                        dict(surface=replace(piece.surface, measured=np.arange(len(piece.xyz)) < 250))):
            self.assertFalse(matches(body, replace(piece, **changes)))
