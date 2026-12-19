import unittest

import pandas as pd

from ranking.features import (
    VIEW_RECENCY_FEATURES,
    pctr_rank,
    price_to_search_median,
    query_title_overlap,
    query_title_trigram_overlap,
    tabular_feature_dtypes,
)


class TabularFeaturesTest(unittest.TestCase):
    def test_without_view_recency_excludes_only_two_fields(self):
        full = tabular_feature_dtypes()
        reduced = tabular_feature_dtypes(without_view_recency=True)
        self.assertEqual(list(reduced), [column for column in full if column not in VIEW_RECENCY_FEATURES])
        self.assertEqual(len(reduced), 13)
        self.assertEqual(len(tabular_feature_dtypes()), 15)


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


class QueryTitleOverlapTest(unittest.TestCase):
    def test_counts_unique_words_ignoring_case_and_punctuation(self):
        frame = pd.DataFrame({
            "query": ["IPHONE, iPhone 13 128GB", "ШКАФ_угловой 3"],
            "title": ["Apple iPhone-13", "Шкаф, угловой 3"],
        }, index=[7, 2])
        result = query_title_overlap(frame)
        self.assertTrue(result.index.equals(frame.index))
        self.assertAlmostEqual(result.iloc[0], 2 / 3)
        self.assertEqual(result.iloc[1], 1.0)

    def test_returns_zero_when_present_texts_have_no_shared_words(self):
        frame = pd.DataFrame({"query": ["телефон 13"], "title": ["чехол 14"]})
        self.assertEqual(query_title_overlap(frame).iloc[0], 0.0)

    def test_ignores_redaction_markers_in_both_columns(self):
        frame = pd.DataFrame({
            "query": ["шкаф [СКРЫТО]", "шкаф [скрыто]"],
            "title": ["шкаф", "диван [СКРЫТО]"],
        })
        self.assertEqual(query_title_overlap(frame).tolist(), [1.0, 0.0])

    def test_empty_or_missing_text_produces_a_missing_value(self):
        frame = pd.DataFrame({
            "query": ["", "шкаф", "[скрыто]", None, "шкаф"],
            "title": ["шкаф", " -- ", "шкаф", "шкаф", pd.NA],
        })
        self.assertTrue(query_title_overlap(frame).isna().all())


class QueryTitleTrigramOverlapTest(unittest.TestCase):
    def test_partial_match_when_word_ending_changes(self):
        frame = pd.DataFrame({"query": ["ТЕЛЕФОН"], "title": ["Телефоны!"]}, index=[7])
        result = query_title_trigram_overlap(frame)
        self.assertTrue(result.index.equals(frame.index))
        self.assertAlmostEqual(result.iloc[0], 6 / 7)
        self.assertEqual(query_title_overlap(frame).iloc[0], 0.0)

    def test_word_boundaries_preserve_short_words_and_model_numbers(self):
        frame = pd.DataFrame({
            "query": ["13", "13", "X"],
            "title": ["iPhone 13", "iPhone 130", "x"],
        })
        self.assertEqual(query_title_trigram_overlap(frame).tolist(), [1.0, 0.5, 1.0])

    def test_trigrams_do_not_span_words_or_include_redaction_markers(self):
        frame = pd.DataFrame({
            "query": ["abc", "шкаф [скрыто]"],
            "title": ["xa bcy", "диван [СКРЫТО]"],
        })
        self.assertEqual(query_title_trigram_overlap(frame).tolist(), [0.0, 0.0])

    def test_empty_or_missing_text_produces_a_missing_value(self):
        frame = pd.DataFrame({
            "query": ["[скрыто]", "13", pd.NA],
            "title": ["шкаф", " -- ", "телефон"],
        })
        self.assertTrue(query_title_trigram_overlap(frame).isna().all())
