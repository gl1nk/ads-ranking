import unittest

import numpy as np
import pandas as pd

from ranking.ensemble import ENSEMBLE_WEIGHTS, blend_scores, normalize_within_search


class EnsembleTest(unittest.TestCase):
    def test_normalization_is_per_search_and_preserves_input_order(self):
        searches = pd.Series(["a", "b", "a", "b", "c"], index=[5, 1, 7, 2, 8])
        scores = np.array([10.0, 100.0, 20.0, 100.0, 4.0])
        normalized = normalize_within_search(searches, scores)
        np.testing.assert_array_equal(normalized, [-1.0, 0.0, 1.0, 0.0, 0.0])
        scaled = np.array([30.0, 200.0, 60.0, 200.0, 8.0])
        np.testing.assert_array_equal(normalize_within_search(searches, scaled), normalized)

    def test_weighted_scores_and_weight_grid(self):
        normalized = {"a": np.array([1.0, -1.0]), "b": np.array([-1.0, 1.0])}
        np.testing.assert_array_equal(blend_scores(normalized, {"a": 0.75, "b": 0.25}), [0.5, -0.5])
        self.assertEqual(len(ENSEMBLE_WEIGHTS), 10)
        for weights in ENSEMBLE_WEIGHTS.values():
            self.assertAlmostEqual(sum(weights.values()), 1.0)
            self.assertTrue(all(weight > 0 for weight in weights.values()))

    def test_invalid_predictions_and_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            normalize_within_search(pd.Series(["a", "b"]), np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            normalize_within_search(pd.Series(["a"]), np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            blend_scores({"a": np.array([1.0])}, {"a": 0.5})
        with self.assertRaises(ValueError):
            blend_scores({"a": np.array([1.0])}, {"a": 0.5, "b": 0.5})
