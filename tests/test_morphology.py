import unittest

import pandas as pd

from ranking.lexical import fit_title_statistics
from ranking.morphology import MORPHOLOGY_FEATURES, morphology_features, stem_words


class MorphologyFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.statistics = fit_title_statistics(
            pd.Series(["новые кроссовки", "кроссовками", "iphone 13"]), tokenize=stem_words
        )

    def test_russian_stems_and_model_numbers(self):
        self.assertEqual(stem_words("кроссовками"), stem_words("кроссовки"))
        self.assertEqual(stem_words("Ёлки"), stem_words("елка"))
        self.assertEqual(stem_words("iphone13 13"), ["iphone13", "13"])
        frame = pd.DataFrame({"query": ["кроссовки"], "title": ["кроссовками"]}, index=[7])
        result = morphology_features(frame, self.statistics)
        self.assertEqual(result.index.tolist(), [7])
        self.assertEqual(list(result.columns), MORPHOLOGY_FEATURES)
        self.assertEqual(result.loc[7, "query_title_stem_coverage"], 1)
        self.assertEqual(result.loc[7, "query_title_stem_tfidf_cosine"], 1)

    def test_fuzzy_matching_and_model_number_spacing(self):
        frame = pd.DataFrame({
            "query": ["iphone13", "iphone 13", "iphone 13"],
            "title": ["iphone 13", "iphone 13", "iphone 14"],
        })
        result = morphology_features(frame, self.statistics)
        self.assertEqual(result.loc[0, "query_title_fuzzy_compact_partial_ratio"], 1)
        self.assertEqual(result.loc[1, "query_title_word_edit_min"], 1)
        self.assertLess(result.loc[2, "query_title_word_edit_min"], 1)

    def test_missing_and_disjoint_text(self):
        frame = pd.DataFrame({"query": ["iphone", "диван"], "title": ["[скрыто]", "телефон"]})
        result = morphology_features(frame, self.statistics)
        self.assertTrue(result.iloc[0].isna().all())
        self.assertEqual(result.loc[1, "query_title_stem_coverage"], 0)
        self.assertEqual(result.loc[1, "query_title_stem_tfidf_cosine"], 0)
