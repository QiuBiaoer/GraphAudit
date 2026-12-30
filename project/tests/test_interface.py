import sys
from pathlib import Path
_P = str(Path(__file__).resolve().parents[1])
if _P not in sys.path:
    sys.path.insert(0, _P)
"""No-training checks for standalone functions and the archived scalar-score example."""

from itertools import product
import os
import unittest

import numpy as np

from graphaudit import (
    DriftGate, Request, auc, cutoff, draw_request, graph_macro, keep_masks,
    offset_bounds, outcomes, rankings, score_candidate,
)
from graphaudit.__main__ import DEFAULT, primary


class ProtocolTest(unittest.TestCase):
    def test_nested_orders(self):
        job = draw_request(60, np.arange(48), np.random.default_rng(1))
        self.assertEqual(len(job.requested), 6)
        self.assertEqual(job.executed(0), job.requested)
        self.assertEqual(job.executed(1), job.substitutes)
        previous = set()
        for rho, count in zip((0, .25, .5, .75, 1), (0, 2, 3, 5, 6)):
            executed = set(job.executed(rho))
            missed = set(job.requested) - executed
            self.assertEqual(len(executed), 6)
            self.assertEqual(len(missed), count)
            self.assertTrue(previous <= missed)
            previous = missed

    def test_invalid_draws(self):
        with self.assertRaises(ValueError):
            Request((1, 2), (1, 3))
        with self.assertRaises(ValueError):
            draw_request(10, [0, 1], np.random.default_rng(2), size=2)
        with self.assertRaises(ValueError):
            Request((1,), (2,)).executed(1.1)

    def test_keep_masks(self):
        arcs = [[0, 1, 2, 3, 1], [1, 2, 3, 0, 1]]
        for loss, edge in product((True, False), repeat=2):
            train, arc = keep_masks(4, [0, 1, 2], arcs, [1], supervision=loss, edges=edge)
            np.testing.assert_array_equal(train, [True, not loss, True, False])
            np.testing.assert_array_equal(arc, [not edge, not edge, True, True, not edge])
        with self.assertRaises(ValueError):
            keep_masks(4, [0, 2], arcs, [1])


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.base = np.full((6, 2), .5)
        self.q = self.base.copy()
        self.q[0] = [1., 0.]
        self.q[1] = [0., 1.]
        self.inputs = dict(requested=[0, 1], train_ids=[0, 1, 2], test_ids=[5, 3, 4])

    def test_aligned(self):
        scores = score_candidate(self.base, self.q, self.q, self.q, **self.inputs)
        self.assertEqual(len(scores), 22)
        self.assertAlmostEqual(scores["cos_S"], 1.)
        self.assertAlmostEqual(scores["drift"], .5**.5)
        self.assertEqual(scores["floor_fraction"], 0.)
        self.assertEqual(scores["gap_near"], -.5)
        self.assertEqual(scores["centered_l1_S"], 1.)
        self.assertEqual(scores["centered_sq_S"], .5)
        self.assertEqual(scores["centered_disagree_S"], .5)
        self.assertEqual(scores["l1_test"], 0.)

    def test_frozen(self):
        scores = score_candidate(self.base, self.base, self.q, self.q, **self.inputs)
        self.assertEqual(scores["cos_S"], 0.)
        self.assertEqual(scores["floor_fraction"], 1.)
        self.assertEqual(scores["gap_near"], 0.)
        self.assertTrue(all(v == 0 for k, v in scores.items() if k.startswith("centered_")))

    def test_opposite_references(self):
        scores = score_candidate(self.base, self.base, self.q, 1 - self.q, **self.inputs)
        self.assertEqual(scores["l1_S"], -1.)
        self.assertEqual(scores["cos_S"], 0.)
        self.assertEqual(scores["floor_fraction"], 1.)

    def test_reject_missing_or_bad_nodes(self):
        with self.assertRaises(ValueError):
            score_candidate(self.base, np.zeros_like(self.q), self.q, self.q, **self.inputs)
        with self.assertRaises(ValueError):
            score_candidate(self.base, self.q[:-1], self.q, self.q, **self.inputs)
        with self.assertRaises(ValueError):
            score_candidate(self.base, self.q, self.q, self.q, **dict(self.inputs, test_ids=[1, 3]))


class MetricsTest(unittest.TestCase):
    def test_ties_and_weights(self):
        self.assertEqual(auc([1, 1], [1, 1, 0, 2]), .5)
        self.assertEqual(rankings([0, 1], [0, 1]), dict(auc=.5, within=.5, across=.5))
        self.assertEqual(graph_macro([rankings([1, 2], [0, 0]),
                                      rankings([0] * 10, [1] * 10)])["auc"], .5)
        with self.assertRaises(ValueError):
            rankings([0, 1], [1])
        with self.assertRaises(ValueError):
            auc([0, float("nan")], [1])

    def test_sharp_example(self):
        a, b, c = np.ones(40), np.zeros(40), 2 * np.arange(1, 41)
        bounds = offset_bounds(a, b)
        self.assertAlmostEqual(auc(a, b) - auc(a - c, b - c), bounds["max_change"])
        self.assertAlmostEqual(bounds["max_change"], .4875)

    def test_bounds_with_ties(self):
        for row in product((-1, 0, 1), repeat=6):
            a, b = np.array(row[:3]), np.array(row[3:])
            d = a - b
            sums = [d[0] + d[1], d[0] + d[2], d[1] + d[2]]
            diag = np.sum(d > 0) + .5 * np.sum(d == 0)
            bound = offset_bounds(a, b)
            self.assertEqual(bound["lower"], (diag + sum(x >= 0 for x in sums)) / 9)
            self.assertEqual(bound["upper"], (diag + 3 + sum(x > 0 for x in sums)) / 9)
            for c in (0, np.array([1, -5, 2])):
                shifted = auc(a - c, b - c)
                self.assertLessEqual(bound["lower"], shifted)
                self.assertLessEqual(shifted, bound["upper"])

    def test_gate(self):
        self.assertEqual(cutoff([8, 2, 7]), 7)
        gate = DriftGate.fit([8, 2, 7], [0, 1, 2])
        np.testing.assert_array_equal(gate.accepts([7, 6, 8], [1, 2, 0]), [True, False, False])
        table = outcomes([True, True, False, False], [False, True, False, True])
        self.assertEqual(table["correct_only_pass"], 1)
        self.assertEqual(table["wrong_only_pass"], 1)
        self.assertEqual((table["far"], table["frr"]), (.5, .5))
        with self.assertRaises(ValueError):
            outcomes([1, 0], [1, 1])
        with self.assertRaises(ValueError):
            cutoff([.5], order=2)


class ArchiveTest(unittest.TestCase):
    def test_scores(self):
        data = primary(os.environ.get("GRAPHAUDIT_SCORES", DEFAULT))
        main = data["primary"]
        self.assertAlmostEqual(main["cos_S"]["auc"] - main["l1_test"]["auc"], .093125)
        self.assertAlmostEqual(data["graphs"]["photo"]["cos_S"]["upper"], .7125)
        self.assertAlmostEqual(main["centered_l1_test"]["auc"], .8404166666666667)
        for name, fa, fr, clean in [
            ("cos_S", 58, 5, 58), ("l1_test", 101, 9, 10),
            ("centered_l1_test", 35, 10, 75), ("centered_l1_S", 43, 6, 71),
            ("gate_1", 63, 7, 52), ("gate_2", 57, 12, 55),
        ]:
            row = main[name]
            self.assertEqual((row["false_accept"], row["false_reject"], row["correct_only_pass"]),
                             (fa, fr, clean))
            if name.startswith("gate_"):
                self.assertEqual(row["unchanged_pass"], 0)


if __name__ == "__main__":
    unittest.main()
