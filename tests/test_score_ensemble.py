import unittest

import numpy as np
import pandas as pd

from ranking.ensemble import normalize_within_search
from ranking.features import tabular_feature_dtypes
from ranking.lexical import fit_title_statistics
from ranking.past_impressions import PAST_IMPRESSION_FEATURES
from ranking.score_ensemble import FEATURES44, FEATURES58, FEATURES67, combine_selected_scores, prepare_day


class ExampleEncoder:
    def encode(self, sentences, *, max_length, normalize):
        return np.array([[1., 0.] if text == "phone" else [0., 1.] for text in sentences], dtype=np.float32)


class FullEnsembleTest(unittest.TestCase):
    def test_feature_order_and_unlabeled_day(self):
        self.assertEqual((len(FEATURES44), len(FEATURES58), len(FEATURES67)), (44, 58, 67))
        data = pd.DataFrame({name: [1., 2.] for name in tabular_feature_dtypes()})
        data = data.assign(search_id=["s", "s"], item_id=["a", "b"], day=8, category="c", location_id="l",
                           query="phone", title=["phone", "phone"], pctr=[0.1, 0.2])
        history = pd.DataFrame(np.nan, index=data.index, columns=PAST_IMPRESSION_FEATURES, dtype="float32")
        result = prepare_day(data, history, fit_title_statistics(pd.Series(["phone"])), ExampleEncoder())
        self.assertEqual(list(result.columns), ["search_id", "item_id", "day", *FEATURES67])
        self.assertEqual(result["item_id"].tolist(), ["a", "b"])
        self.assertEqual(result["neighbor_count"].tolist(), [1., 1.])

    def test_repeated_normalization_at_each_blend_stage(self):
        search_ids = pd.Series(["s", "s", "s", "t", "t"])
        scores = {
            "YetiRank44": np.array([3., 1., 2., 2., 0.]),
            "YetiRank58": np.array([0., 2., 3., 1., 3.]),
            "QuerySoftMax58": np.array([2., 3., 1., 0., 1.]),
            "QuerySoftMax67": np.array([1., 0., 4., 3., 2.]),
            "PairLogit67": np.array([2., 0., 1., 1., 0.]),
            "YetiRankClassic67": np.array([1., 2., 0., 3., 2.]),
        }
        z = {name: normalize_within_search(search_ids, score) for name, score in scores.items()}
        yeti = (z["YetiRank44"] + z["YetiRank58"]) / 2
        prev = (normalize_within_search(search_ids, yeti) + z["QuerySoftMax58"]) / 2
        q67 = (1 - 0.55) * normalize_within_search(search_ids, prev) + 0.55 * z["QuerySoftMax67"]
        pair = (1 - 0.275) * normalize_within_search(search_ids, q67) + 0.275 * z["PairLogit67"]
        np.testing.assert_array_equal(combine_selected_scores(search_ids, scores), pair)
        np.testing.assert_array_equal(combine_selected_scores(search_ids, scores, 0.25), 0.75 * normalize_within_search(search_ids, pair) + 0.25 * z["YetiRankClassic67"])
