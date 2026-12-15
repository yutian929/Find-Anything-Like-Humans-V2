"""Checks for bounded view history and evidence-gated retrieval."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.mapping.reference_features import (
    _keep_reference, _merge_features, _remember_feature,
)
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker
from falhv2.map_maintainer.object_map.instance_mapping.semantics import crop_check
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import _view_score
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import (
    decode_arrays, encode_arrays, restore_track, track_arrays, track_record,
)
from test_instance_tracking import capture, observation


def empty_track():
    return SimpleNamespace(features=[], feature_priorities=[], feature_sum=None, detail_features={})


class ReferenceTest(TestCase):
    def test_stationary_run_keeps_clear_views_without_freezing_centroid(self):
        track = empty_track()
        for stamp in range(1000):
            clear = stamp in (0, 500)
            obs = SimpleNamespace(local_id=1, confidence=.9 if clear else .6,
                                  mask_bbox=(0, 0, 100, 100) if clear else (0, 0, 20, 20),
                                  box=SimpleNamespace(center=np.array([1., 0., 0.]), partial=not clear))
            view = SimpleNamespace(observer=np.zeros(3), forward=np.array([1., 0., 0.]), observation=obs,
                                   feature=np.array([1., 0.]) if clear else np.array([0., 1.]))
            _remember_feature(track, view, stamp)
        self.assertEqual(len(track.features), 12)
        self.assertEqual(track.feature_confidences.count(.9), 2)
        self.assertGreater(track.semantic_feature[1], .99)
        view.observer[0] = .6
        _remember_feature(track, view, 1001)
        view.forward = np.array([0., 1., 0.])
        _remember_feature(track, view, 1002)
        self.assertEqual(len(track.features), 14)

    def test_merge_keeps_distinct_angles_and_aligned_detail(self):
        first, second = empty_track(), empty_track()
        for j in range(200):
            feature = np.array([j, 1.])
            bank = first if j < 100 else second
            bank.feature_sum = feature.copy()
            _keep_reference(bank, feature, 1 / (j+1), j / 200,
                            feature.copy() if j % 2 else None, (j // 20, 0, 0, 0, 1.))
        _merge_features(first, second)
        counts = Counter(v[0] for v in first.reference_views)
        self.assertEqual(len(first.features), 64)
        self.assertEqual(set(counts), set(range(10)))
        self.assertLessEqual(max(counts.values()), 12)
        for i, f in enumerate(first.features):
            self.assertEqual(first.feature_confidences[i], f[0] / 200)
            self.assertEqual(first.reference_views[i][0], f[0] // 20)
            self.assertEqual(i in first.detail_features, bool(f[0] % 2))
            if i in first.detail_features:
                np.testing.assert_array_equal(first.detail_features[i], f)

    def test_checkpoint_round_trip_and_legacy_resume(self):
        tracker = MapTracker()
        for n in range(5):
            tracker.update(capture(n, [observation(1, 0., feature=(1., 0.))], 2))
        track = tracker.tracks[1]
        arrays = decode_arrays(encode_arrays(track_arrays(track)))
        self.assertIn("reference_views", arrays)
        saved = restore_track(1, 1, track_record(track), arrays)
        self.assertEqual(saved.reference_views, track.reference_views)
        del arrays["reference_views"]
        legacy = restore_track(1, 1, track_record(track), arrays)
        _keep_reference(legacy, np.array([0., 1.]), 1., .9, view=(1, 0, 0, 0, 1.))
        self.assertEqual(len(legacy.reference_views), len(legacy.features))
        self.assertEqual(legacy.reference_views[0][-1], 0.)
        self.assertEqual(legacy.reference_views[-1][-1], 1.)

    def test_only_isolated_peaks_in_long_generic_histories_are_discounted(self):
        values = np.array([.04] * 6 + [.11, .13], dtype=np.float32)
        self.assertAlmostEqual(_view_score(values, 2), .12)
        self.assertAlmostEqual(_view_score(values, 2, robust=True), .08)
        self.assertAlmostEqual(_view_score(values[-7:], 2, robust=True), .12)
        self.assertAlmostEqual(_view_score(values, 1, robust=True), .13)
        values[4] = .105
        self.assertAlmostEqual(_view_score(values, 2, robust=True), .12)


def candidate(gid, score, label="bottle"):
    return dict(id=gid, label=label, score=score, state="present", box={"size": [.1, .1, .1]},
                view_mean=.080, supported_score=.090, visual_score=.095, adjustments={})


class EvidenceTest(TestCase):
    def setUp(self):
        self.check = crop_check.CropCheck(Mock(), Mock(), verify_objects=True)
        self.check._embeddings = Mock()
        self.check.encoder.encode_text.return_value = np.array([[1., 0.]] * 4 + [[0., 1.]])
        self.index = SimpleNamespace(features={1: np.tile([.11, .04], (12, 1)), 2: np.tile([.08, .06], (12, 1))},
                                     feature_confidences={1: np.full(12, .8), 2: np.full(12, .4)})
        bank = patch.object(crop_check, "_translations", return_value={
            "果汁": "juice", "桌子": "table", "纸杯": "paper cup", "暖水瓶": "thermos bottle",
            "暖水": "warm water"})
        bank.start()
        self.addCleanup(bank.stop)

    def review(self, rows, text, other=None):
        return self.check.rerank(rows, text, np.array([1., 0.]), self.index, Mock(return_value=other))

    def test_aliases_preserve_an_existing_two_form_match_on_ambiguous_crops(self):
        self.check._embeddings.return_value = {1: np.tile([.085, .07], (3, 1)), 2: np.tile([.086, .07], (3, 1))}
        for text in ("果汁瓶", "瓶装果汁"):
            rows = [candidate(1, .11), candidate(2, .07)]
            other = [candidate(1, .11), candidate(2, .07)]
            self.assertGreater(self.review(rows, text, other)[0]["score"], .10)
        rows = [candidate(1, .09), candidate(2, .07)]
        other = [candidate(1, .09), candidate(2, .07)]
        self.assertLess(self.review(rows, "果汁瓶", other)[0]["score"], .10)
        self.assertIsNone(crop_check._bottle_forms("暖水瓶"))

    def test_aliases_accept_clear_crop_with_independent_content_support(self):
        self.check._embeddings.return_value = {1: np.tile([.065, .05], (3, 1)), 2: np.tile([.115, .09], (3, 1))}
        for text in ("果汁瓶", "瓶装果汁"):
            rows = [candidate(1, .12), candidate(2, .07)]
            other = [candidate(2, .08), candidate(1, .06)]
            result = self.review(rows, text, other)
            self.assertEqual([r["id"] for r in result if r["score"] > .1], [2])

    def test_package_cannot_promote_a_conflicting_contents_match(self):
        for score in (.102, .115):
            self.check._embeddings.return_value = {
                1: np.tile([score, .06], (3, 1)), 2: np.tile([.08, .08], (3, 1))}
            rows = [candidate(1, .08), candidate(2, .07)]
            other = [candidate(1, .09), candidate(2, .06)]
            self.assertLess(self.review(rows, "瓶装果汁", other)[0]["score"], .10)

    def test_translated_evidence_from_padding_alone_does_not_promote_a_bottle(self):
        self.check._embeddings.return_value = {
            1: np.array([[.08, .09], [.11, .09], [.12, .09]]), 2: np.tile([.07, .055], (3, 1))}
        rows = [candidate(1, .08), candidate(2, .07)]
        other = [candidate(1, .09), candidate(2, .06)]
        self.assertLess(self.review(rows, "瓶装果汁", other)[0]["score"], .10)

    def test_missing_images_and_disabled_checks_preserve_the_requested_form(self):
        self.check._embeddings.return_value = {}
        rows = [candidate(1, .12), candidate(2, .06)]
        other = [candidate(2, .13), candidate(1, .07)]
        self.assertIs(self.review(rows, "果汁瓶", other), rows)
        self.check.verify_bottles = False
        self.assertIs(self.review(rows, "瓶装果汁"), rows)
        self.check._embeddings.assert_called_once()

    def test_low_confidence_only_loses_label_bonus_when_local_evidence_is_weak(self):
        for evidence, expected in [(.065, [1]), (.115, [1, 2])]:
            self.check._embeddings.return_value = {2: np.tile([evidence, .0], (3, 1))}
            rows = [candidate(1, .21, "table"), candidate(2, .20, "coffee table")]
            result = self.review(rows, "桌子")
            self.assertEqual([r["id"] for r in result if r["score"] > .1], expected)

    def test_local_subtype_needs_foreground_and_detector_support(self):
        for tight, expected in [(.12, [1]), (.08, [])]:
            self.check._embeddings.return_value = {1: np.array([[tight], [.120], [.125]]) @ [[1., 0.]]}
            rows = [candidate(1, .065, "cup"), candidate(2, .06, "cup")]
            result = self.review(rows, "纸杯")
            self.assertEqual([r["id"] for r in result if r["score"] > .1], expected)
            self.assertEqual([r["id"] for r in self.check._embeddings.call_args.args[0]], [1])
