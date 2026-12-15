"""Regression cases for the contributions of labels and stored views."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.semantics import verify


def candidate(gid, score, label="toy", state="present"):
    return dict(id=gid, score=score, label=label, state=state, box={})


def history(similarity, count=8):
    return np.tile(np.asarray([similarity, np.sqrt(1. - similarity**2)], dtype=np.float32), (count, 1))


class ConsensusTests(TestCase):
    def setUp(self):
        self.q = np.array([1., 0.], dtype=np.float32)

    def test_weak_views_keep_order_and_ties(self):
        rows = [candidate(i, v) for i, v in enumerate([.2, .18, .12, .12, .04, 0., -.03, None])]
        verify._consensus(rows, {0: history(.15)}, self.q)
        self.assertEqual([r["id"] for r in rows], list(range(8)))
        self.assertEqual([r["score"] for r in rows[:2]], [.2, .18])
        self.assertAlmostEqual(rows[2]["score"], .096)
        self.assertEqual(rows[2]["score"], rows[3]["score"])
        self.assertGreater(rows[4]["score"], 0.)
        self.assertLess(rows[4]["score"], .04)
        self.assertEqual([r["score"] for r in rows[5:]], [0., -.03, None])

    def test_short_history_or_absent_best_is_not_a_reference(self):
        for state, count in (("present", 7), ("absent", 8)):
            rows = [candidate(1, .2, state=state), candidate(2, .11)]
            verify._consensus(rows, {1: history(.17, count)}, self.q)
            self.assertEqual(rows[1]["score"], .11)

    def test_only_one_weak_instance_per_label_can_rely_on_label_alone(self):
        rows = [candidate(1, .085), candidate(2, .082), candidate(3, .080)]
        bank = {1: history(.078), 2: history(.065), 3: history(.077)}
        with patch.object(verify, "affinities", return_value={"toy": .64}):
            ranked = verify.rerank(rows, self.q, {}, verify.parse("toy"), views=bank)
        first, supported, weak = ranked
        self.assertEqual([r["id"] for r in ranked], [1, 3, 2])
        self.assertGreater(first["score"], .10)
        self.assertLessEqual(supported["adjustments"]["agreement"], .013)
        self.assertNotIn("agreement", weak["adjustments"])

    def test_contradictory_color_prevents_rescuing_a_weak_label(self):
        row = candidate(1, .085)
        samples = {1: (np.tile(np.uint8([255, 10, 10]), (128, 1)), np.arange(128))}
        with patch.object(verify, "affinities", return_value={"toy": .64}):
            verify.rerank([row], self.q, samples, verify.parse("blue toy"), views={1: history(.08)})
        self.assertNotIn("agreement", row["adjustments"])
        self.assertLess(row["score"], .085)
