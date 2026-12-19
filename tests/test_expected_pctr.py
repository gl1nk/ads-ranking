import unittest

import numpy as np
import pandas as pd

from ranking.expected_pctr import EXPECTED_PCTR_FEATURES, expected_pctr_features, logit_pctr, pctr_input_features, search_folds


class ExpectedPctrTest(unittest.TestCase):
    def test_auxiliary_excludes_pctr_and_target_fields(self):
        features = ["price", "pctr", "pctr_rank", "item_past_mean_pctr", "target", "query_title_bm25", "day"]
        self.assertEqual(pctr_input_features(features), ["price", "query_title_bm25"])

    def test_search_folds_keep_complete_groups(self):
        searches = pd.Series(["a", "b", "a", "c", "b"], index=[5, 2, 4, 9, 1])
        folds = search_folds(searches)
        self.assertEqual(folds[0], folds[2])
        self.assertEqual(folds[1], folds[4])
        np.testing.assert_array_equal(search_folds(searches.iloc[::-1])[::-1], folds)

    def test_expected_pctr_residuals_and_group_ranks(self):
        data = pd.DataFrame({"search_id": ["s1", "s2", "s1"], "pctr": [0.4, 0.0, 0.2]}, index=[4, 8, 1])
        features = expected_pctr_features(data, logit_pctr(np.array([0.2, 0.1, 0.4])))
        self.assertEqual(list(features.columns), EXPECTED_PCTR_FEATURES)
        self.assertEqual(features.index.tolist(), [4, 8, 1])
        self.assertAlmostEqual(features.loc[4, "pctr_expected_difference"], 0.2)
        self.assertAlmostEqual(features.loc[1, "pctr_expected_difference"], -0.2)
        self.assertEqual(features.loc[4, "pctr_expected_rank_delta"], 0.5)
        self.assertEqual(features.loc[1, "pctr_expected_rank_delta"], -0.5)
        self.assertEqual(features.loc[4, "pctr_residual_zscore"], 1)
        self.assertEqual(features.loc[1, "pctr_residual_zscore"], -1)
        self.assertEqual(features.loc[8, "pctr_residual_zscore"], 0)
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_invalid_probabilities_are_rejected(self):
        with self.assertRaises(ValueError):
            logit_pctr(np.array([1.1]))
        self.assertTrue(np.isfinite(logit_pctr(np.array([0.0, 1.0]))).all())
