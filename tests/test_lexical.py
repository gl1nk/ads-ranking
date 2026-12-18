import math
import unittest

import pandas as pd

from ranking.lexical import LEXICAL_FEATURES, fit_title_statistics, lexical_features


class LexicalFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.statistics = fit_title_statistics(pd.Series(["чехол телефон", "чехол", "чехол 13"]))

    def test_idf_counts_documents_not_repeated_words(self):
        statistics = fit_title_statistics(pd.Series(["чехол чехол 13", "чехол", "чехол"]))
        self.assertAlmostEqual(statistics.average_length, 5 / 3)
        self.assertAlmostEqual(statistics.idf["чехол"], math.log1p(0.5 / 3.5))
        self.assertAlmostEqual(statistics.idf["13"], math.log1p(2.5 / 1.5))
        self.assertGreater(statistics.unseen_idf, statistics.idf["13"])

    def test_rare_matching_words_have_more_weight(self):
        frame = pd.DataFrame({"query": ["чехол 13", "чехол 13"], "title": ["чехол", "13"]})
        result = lexical_features(frame, self.statistics)
        self.assertGreater(result["query_title_idf_coverage"].iloc[1],
                           result["query_title_idf_coverage"].iloc[0])
        self.assertGreater(result["query_title_bm25"].iloc[1], result["query_title_bm25"].iloc[0])

    def test_phrase_and_model_number_matching(self):
        frame = pd.DataFrame({
            "query": ["IPHONE 13 128gb", "iPhone 13 128gb", "чехол"],
            "title": ["Apple iPhone-13 128GB", "iPhone 14 128GB", "чехол для iPhone 13"],
        }, index=[3, 5, 6])
        result = lexical_features(frame, self.statistics)
        self.assertTrue(result.index.equals(frame.index))
        self.assertEqual(list(result.columns), LEXICAL_FEATURES)
        self.assertEqual(result["query_title_phrase_match"].tolist(), [1.0, 0.0, 1.0])
        self.assertEqual(result["query_title_number_coverage"].iloc[:2].tolist(), [1.0, 0.5])
        self.assertEqual(result["query_title_number_set_match"].iloc[:2].tolist(), [1.0, 0.0])
        self.assertTrue(pd.isna(result["query_title_number_coverage"].iloc[2]))

    def test_empty_text_and_present_text_without_matches(self):
        frame = pd.DataFrame({"query": ["телефон", "телефон"], "title": ["[скрыто]", "диван"]})
        result = lexical_features(frame, self.statistics)
        self.assertTrue(pd.isna(result["query_title_bm25"].iloc[0]))
        self.assertEqual(result["title_word_count"].iloc[0], 0)
        self.assertEqual(result["query_title_bm25"].iloc[1], 0)
        self.assertEqual(result["query_title_word_precision"].iloc[1], 0)
