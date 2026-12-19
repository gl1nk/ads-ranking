import unittest

import numpy as np
import pandas as pd

from ranking.neighbors import NEIGHBOR_FEATURES, neighbor_features


class ExampleEncoder:
    def encode(self, sentences, *, max_length, normalize):
        vectors = {"phone": [1, 0], "mobile": [1, 0], "sofa": [0, 1]}
        return np.array([vectors.get(sentence, [0, 0]) for sentence in sentences], dtype=np.float32)


class NeighborFeaturesTest(unittest.TestCase):
    def test_only_similar_candidates_in_own_search_and_category(self):
        data = pd.DataFrame({
            "search_id": ["s1", "s2", "s1", "s1", "s1", "s1"],
            "item_id": ["a", "b", "c", "d", "e", "f"],
            "title": ["phone", "phone", "mobile", "sofa", "phone", ""],
            "category": ["1", "1", "1", "1", "2", "1"],
            "pctr": [0.4, 0.9, 0.2, 0.7, 0.8, 0.6],
            "price": [200, 400, 100, 300, 500, 600],
            "query_title_pretrained_cosine": [0.8, 1, 0.6, 0, 0.9, np.nan],
            "target": [3, 0, 1, 0, 0, 0],
        }, index=[4, 8, 1, 2, 9, 3])
        result = neighbor_features(data, ExampleEncoder())
        self.assertEqual(list(result.columns), NEIGHBOR_FEATURES)
        self.assertEqual(result.index.tolist(), data.index.tolist())
        self.assertEqual(result["neighbor_count"].tolist(), [1, 0, 1, 0, 0, 0])
        self.assertAlmostEqual(result.loc[4, "pctr_delta_to_neighbors"], 0.2)
        self.assertAlmostEqual(result.loc[1, "pctr_delta_to_best_neighbor"], -0.2)
        self.assertEqual(result.loc[4, "pctr_neighbor_percentile"], 1)
        self.assertEqual(result.loc[1, "pctr_neighbor_percentile"], 0)
        self.assertEqual(result.loc[4, "price_to_neighbor_median"], 2)
        self.assertAlmostEqual(result.loc[4, "query_cosine_delta_to_neighbors"], 0.2)
        self.assertTrue(result.loc[8, NEIGHBOR_FEATURES[1:]].isna().all())
        shuffled = data.iloc[::-1].assign(target=0)
        pd.testing.assert_frame_equal(neighbor_features(shuffled, ExampleEncoder()).loc[data.index], result)

    def test_top_five_ties_and_missing_prices(self):
        data = pd.DataFrame({
            "search_id": ["s"] * 7,
            "item_id": list("abcdefg"),
            "title": ["phone"] * 7,
            "category": ["1"] * 7,
            "pctr": [0.4, 0.1, 0.2, 0.3, 0.4, 0.5, 0.9],
            "price": [20, 0, np.nan, -5, 10, 30, 200],
            "query_title_pretrained_cosine": [1, 1, 1, np.nan, 1, 1, 1],
        })
        result = neighbor_features(data, ExampleEncoder())
        self.assertEqual(result.loc[0, "neighbor_count"], 5)
        self.assertAlmostEqual(result.loc[0, "neighbor_mean_pctr"], 0.3)
        self.assertAlmostEqual(result.loc[0, "pctr_neighbor_percentile"], 0.7)
        self.assertEqual(result.loc[0, "price_to_neighbor_median"], 1)
        self.assertEqual(result.loc[0, "query_cosine_delta_to_neighbors"], 0)
        self.assertTrue(np.isnan(result.loc[1, "price_to_neighbor_median"]))
        pd.testing.assert_frame_equal(neighbor_features(data.iloc[::-1], ExampleEncoder()).loc[data.index], result)
