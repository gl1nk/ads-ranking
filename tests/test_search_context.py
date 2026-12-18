import unittest

import pandas as pd

from ranking.search_context import SEARCH_CONTEXT_FEATURES, search_context_features


class SearchContextFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "search_id": ["a", "a", "a", "b", "b"],
            "pctr": [0.1, 0.3, 0.5, 0.4, 0.4],
            "price": [10.0, 20.0, 60.0, 0.0, float("nan")],
            "item_age_days": [1, 3, 2, 10, 10],
            "category": ["x", "x", "y", "x", "x"],
            "location_id": ["m", "n", "m", "n", "n"],
            "query_title_bm25": [2.0, 4.0, 4.0, float("nan"), float("nan")],
            "query_title_trigram_overlap": [0.5, 0.0, 1.0, 0.0, 0.0],
        }, index=[3, 9, 6, 8, 1])

    def test_relative_features_use_own_search(self):
        result = search_context_features(self.data)
        self.assertEqual(list(result.columns), SEARCH_CONTEXT_FEATURES)
        self.assertEqual(result.index.tolist(), self.data.index.tolist())
        self.assertEqual(result["search_size"].tolist(), [3, 3, 3, 2, 2])
        self.assertAlmostEqual(result.loc[3, "pctr_gap_to_best"], 0.4)
        self.assertAlmostEqual(result.loc[9, "price_to_search_category_median"], 20 / 15)
        self.assertAlmostEqual(result.loc[3, "category_search_share"], 2 / 3)
        self.assertAlmostEqual(result.loc[6, "location_search_share"], 2 / 3)
        self.assertAlmostEqual(result.loc[6, "item_age_percentile"], 2 / 3, places=6)

    def test_ties_and_missing_values(self):
        result = search_context_features(self.data)
        self.assertEqual(result.loc[8, "pctr_percentile"], 0.75)
        self.assertTrue(pd.isna(result.loc[8, "pctr_zscore"]))
        self.assertTrue(pd.isna(result.loc[1, "price_percentile"]))
        self.assertTrue(pd.isna(result.loc[8, "price_to_search_median"]))
        self.assertTrue(pd.isna(result.loc[8, "bm25_gap_to_best"]))
        self.assertAlmostEqual(result.loc[9, "bm25_percentile"], 2.5 / 3)

    def test_candidate_order_does_not_change_features(self):
        original = search_context_features(self.data)
        shuffled = search_context_features(self.data.iloc[::-1]).reindex(original.index)
        pd.testing.assert_frame_equal(original, shuffled)
