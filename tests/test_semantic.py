import unittest

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors

from ranking.lexical import fit_title_statistics
from ranking.semantic import QueryTitleCorpus, SEMANTIC_FEATURES, semantic_features


class SemanticFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.embeddings = KeyedVectors(vector_size=2)
        self.embeddings.add_vectors(
            ["phone", "mobile", "sofa"], np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
        )
        self.statistics = fit_title_statistics(pd.Series(["phone", "mobile", "sofa"]))

    def test_related_and_unrelated_words(self):
        frame = pd.DataFrame({"query": ["phone", "phone"], "title": ["mobile", "sofa"]}, index=[7, 9])
        result = semantic_features(frame, self.embeddings, self.statistics)
        self.assertEqual(list(result.columns), SEMANTIC_FEATURES)
        self.assertEqual(result.index.tolist(), [7, 9])
        self.assertEqual(result["query_title_embedding_cosine"].tolist(), [1.0, 0.0])
        self.assertEqual(result["query_title_embedding_query_mean"].tolist(), [1.0, 0.0])

    def test_unseen_terms_and_missing_text(self):
        frame = pd.DataFrame({"query": ["phone mystery", "mystery", ""], "title": ["mobile"] * 3})
        result = semantic_features(frame, self.embeddings, self.statistics)
        self.assertEqual(result.loc[0, "query_embedding_coverage"], 0.5)
        self.assertEqual(result.loc[1, "query_embedding_coverage"], 0.0)
        self.assertTrue(pd.isna(result.loc[1, "query_title_embedding_cosine"]))
        self.assertTrue(pd.isna(result.loc[2, "query_embedding_coverage"]))

    def test_corpus_repeats_and_ignores_target(self):
        frame = pd.DataFrame({"query": ["PHONE", ""], "title": ["Mobile 1", ""], "target": [3, 0]})
        corpus = QueryTitleCorpus(frame)
        self.assertEqual(list(corpus), [["phone", "mobile", "1"]])
        self.assertEqual(list(corpus), [["phone", "mobile", "1"]])
