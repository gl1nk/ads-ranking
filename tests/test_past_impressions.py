import unittest

import pandas as pd

from ranking.past_impressions import PAST_IMPRESSION_FEATURES, past_impression_features


class PastImpressionFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame([
            (0, "s0", "i1", "Phone 13", "Apple phone", "c", "l", 0.2, 100, 1),
            (0, "s0", "i2", "Phone 13", "Other", "d", "m", 0.4, 50, 0),
            (1, "s1", "i1", "phone-13", "APPLE PHONE", "c", "l", 0.4, 200, 3),
            (1, "s2", "i3", "phone 13", "Apple phone", "c", "m", 0.6, 300, 0),
            (2, "gap", "i1", "phone 13", "Apple phone", "c", "l", 0.9, 900, 3),
            (3, "s4", "i1", "phone 13", "Apple phone", "c", "l", 0.5, 150, 0),
            (3, "s4", "i4", "phone 13", "Other new", "e", "n", 0.1, 100, 1),
        ], columns=["day", "search_id", "item_id", "query", "title", "category", "location_id", "pctr", "price", "target"])

    def test_strictly_past_training_days_and_group_statistics(self):
        features = past_impression_features(self.data, (0, 1))
        self.assertEqual(list(features.columns), PAST_IMPRESSION_FEATURES)
        self.assertEqual(features.index.tolist(), self.data.index.tolist())
        self.assertEqual(features.loc[0, "item_past_impressions"], 0)
        self.assertTrue(pd.isna(features.loc[0, "item_past_mean_pctr"]))
        self.assertEqual(features.loc[2, "item_past_impressions"], 1)
        self.assertEqual(features.loc[3, "title_past_impressions"], 1)
        row = features.loc[5]
        self.assertEqual(row["item_past_impressions"], 2)
        self.assertEqual(row["item_days_since_last_impression"], 2)
        self.assertAlmostEqual(row["item_past_mean_pctr"], 0.3)
        self.assertAlmostEqual(row["item_pctr_delta"], 0.2)
        self.assertEqual(row["title_past_impressions"], 3)
        self.assertAlmostEqual(row["title_past_mean_pctr"], 0.4)
        self.assertEqual(row["query_item_past_impressions"], 2)
        self.assertEqual(row["query_past_searches"], 3)
        self.assertEqual(row["query_category_past_share"], 0.75)
        self.assertAlmostEqual(row["query_category_past_mean_pctr"], 0.4)
        self.assertEqual(row["price_to_query_category_past_median"], 0.75)
        self.assertEqual(row["query_location_past_share"], 0.5)
        self.assertEqual(row["category_location_past_impressions"], 2)
        self.assertAlmostEqual(row["category_location_past_mean_pctr"], 0.3)
        self.assertEqual(features.loc[6, "item_past_impressions"], 0)
        self.assertEqual(features.loc[6, "query_category_past_share"], 0)

    def test_target_gap_and_current_day_never_affect_another_row(self):
        expected = past_impression_features(self.data, (0, 1))
        changed = self.data.assign(target=3)
        changed.loc[4, ["pctr", "price"]] = [0.01, 1]
        changed.loc[6, ["pctr", "price"]] = [0.99, 9999]
        actual = past_impression_features(changed, (0, 1))
        pd.testing.assert_series_equal(expected.loc[5], actual.loc[5])
        pd.testing.assert_frame_equal(expected, past_impression_features(self.data.iloc[::-1], (0, 1)).reindex(expected.index))

    def test_redacted_keys_and_nonpositive_price_medians(self):
        data = self.data.iloc[[0, 2]].copy()
        data.loc[0, "price"] = 0
        data.loc[2, "title"] = "[скрыто]"
        features = past_impression_features(data, (0, 1))
        self.assertTrue(pd.isna(features.loc[2, "title_past_impressions"]))
        self.assertTrue(pd.isna(features.loc[2, "price_to_query_category_past_median"]))
