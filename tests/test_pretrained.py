import unittest

import numpy as np
import pandas as pd

from ranking.lexical import fit_title_statistics
from ranking.pretrained import BLINK_FEATURES, PRETRAINED_FEATURES, pretrained_features


class ExampleEncoder:
    def encode(self, sentences, *, max_length, normalize):
        vocabulary = {"phone": [1, 0], "mobile": [1, 0], "sofa": [0, 1], "phone sofa": [1, 1]}
        return np.array([vocabulary.get(sentence, [0, 0]) for sentence in sentences], dtype=np.float32)


class PretrainedFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.encoder = ExampleEncoder()
        self.statistics = fit_title_statistics(pd.Series(["phone", "mobile", "sofa"]))

    def test_cosine_and_word_similarities(self):
        frame = pd.DataFrame({
            "query": ["phone sofa", "phone", "phone sofa"],
            "title": ["mobile", "sofa", "sofa"],
        }, index=[5, 1, 3])
        result = pretrained_features(frame, self.encoder, self.statistics)
        self.assertEqual(list(result.columns), PRETRAINED_FEATURES)
        self.assertEqual(result.index.tolist(), [5, 1, 3])
        self.assertAlmostEqual(result.loc[5, "query_title_pretrained_cosine"], 2 ** -0.5)
        self.assertEqual(result.loc[1, "query_title_pretrained_cosine"], 0)
        self.assertEqual(result.loc[5, "query_title_pretrained_word_max"], 1)
        self.assertEqual(result.loc[5, "query_title_pretrained_word_mean"], 0.5)
        self.assertEqual(result.loc[5, "query_title_pretrained_word_min"], 0)
        self.assertEqual(result.loc[3, "query_title_pretrained_word_idf_mean"], 0.5)

    def test_empty_and_unknown_text(self):
        frame = pd.DataFrame({"query": ["phone", "unknown", "[скрыто]"], "title": ["", "mobile", "mobile"]})
        result = pretrained_features(frame, self.encoder, self.statistics)
        self.assertTrue(result.isna().all().all())

    def test_second_encoder_feature_names_are_distinct(self):
        self.assertEqual(len(BLINK_FEATURES), len(PRETRAINED_FEATURES))
        self.assertTrue(set(BLINK_FEATURES).isdisjoint(PRETRAINED_FEATURES))
