from math import log2
import unittest

import pandas as pd

from ranking.metrics import ndcg_at_10_by_search


class NdcgAt10Test(unittest.TestCase):
    def evaluate(self, rows):
        frame = pd.DataFrame(rows, columns=["search_id", "item_id", "target", "score"])
        return ndcg_at_10_by_search(frame)

    def test_linear_gain_and_discount_on_short_search(self):
        result = self.evaluate([("a", "1", 1, 0.9), ("a", "2", 3, 0.1)])
        expected = (1 + 3 / log2(3)) / (3 + 1 / log2(3))
        self.assertAlmostEqual(result["a"], expected)

    def test_tied_scores_use_lexicographic_item_id(self):
        result = self.evaluate([("a", "2", 3, 0.5), ("a", "10", 0, 0.5)])
        self.assertAlmostEqual(result["a"], 1 / log2(3))

    def test_tenth_position_counts_and_eleventh_does_not(self):
        for relevant_position, expected in [(10, 1 / log2(11)), (11, 0.0)]:
            with self.subTest(relevant_position=relevant_position):
                rows = [
                    ("a", str(position), int(position == relevant_position), -position)
                    for position in range(1, 12)
                ]
                self.assertAlmostEqual(self.evaluate(rows)["a"], expected)

    def test_averages_equally_over_searches_with_actions(self):
        result = self.evaluate([
            ("a", "1", 0, 0.8), ("b", "1", 3, 0.9), ("a", "2", 1, 0.1),
            ("c", "1", 0, 0.8), ("b", "2", 0, 0.2), ("b", "3", 0, 0.1),
        ])
        self.assertEqual(set(result.index), {"a", "b"})
        self.assertAlmostEqual(result.mean(), (1 / log2(3) + 1) / 2)

    def test_all_zero_targets_produce_no_evaluated_searches(self):
        self.assertTrue(self.evaluate([("a", "1", 0, 0.5)]).empty)

    def test_non_finite_scores_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "score must be finite"):
            self.evaluate([("a", "1", 1, float("inf"))])
