import unittest

import pandas as pd

from ranking.features import pctr_rank, price_to_search_median


class SearchContextTest(unittest.TestCase):
    def test_pctr_rank_restarts_per_search_and_keeps_equal_scores_tied(self):
        frame = pd.DataFrame({
            "search_id": ["a", "b", "a", "b", "a", "a"],
            "pctr": [0.2, 0.1, 0.9, 0.3, 0.2, 0.05],
        }, index=[10, 4, 20, 1, 13, 30])
        result = pctr_rank(frame)
        self.assertTrue(result.index.equals(frame.index))
        self.assertEqual(result.tolist(), [2, 2, 1, 1, 2, 4])

    def test_price_uses_local_median_and_ignores_missing_prices(self):
        frame = pd.DataFrame({
            "search_id": ["a", "b", "a", "b", "a"],
            "price": [50.0, 100.0, 150.0, 100.0, None],
        })
        result = price_to_search_median(frame)
        self.assertEqual(result.iloc[:4].tolist(), [0.5, 1.0, 1.5, 1.0])
        self.assertTrue(pd.isna(result.iloc[4]))

    def test_zero_or_missing_median_yields_missing_ratios(self):
        frame = pd.DataFrame({
            "search_id": ["a", "b", "a", "a"],
            "price": [0.0, None, 25.0, 0.0],
        })
        self.assertTrue(price_to_search_median(frame).isna().all())
