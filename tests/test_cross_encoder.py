import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ranking.cross_encoder import clean_text, rank_candidates, rerank_shortlist, reuse_cached_logits, shortlist_logits
from ranking.data import read_candidate_scores


class ExampleCrossEncoder:
    def score_pairs(self, pairs, batch_size):
        return np.array([float(len(title)) for _, title in pairs])


class CrossEncoderTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "search_id": ["a", "b", "a", "a", "b", "b"],
            "item_id": ["x", "x", "z", "y", "y", "z"],
            "score": [3.0, 3.0, 2.0, 1.0, 2.0, 2.0],
            "query": ["phone"] * 6,
            "title": ["mobile", "mobile", "smartphone", "[скрыто]", "smartphone", "mobile"],
        }, index=[5, 1, 7, 2, 8, 3])

    def test_shortlist_reranking_preserves_tail_and_all_candidates(self):
        ranked = rank_candidates(self.data)
        self.assertEqual(ranked.loc[ranked["search_id"].eq("b"), "item_id"].tolist(), ["x", "y", "z"])
        logits = np.array([0.0, 1.0, 0.0, 1.0])
        scores = rerank_shortlist(ranked, 2, logits, 0.75)
        final = ranked.assign(score=scores).sort_values(["search_id", "score"], ascending=[True, False])
        self.assertEqual(final.loc[final["search_id"].eq("a"), "item_id"].tolist(), ["z", "x", "y"])
        self.assertEqual(final.loc[final["search_id"].eq("b"), "item_id"].tolist(), ["y", "x", "z"])
        self.assertEqual(set(final.index), set(self.data.index))

    def test_missing_logits_fall_back_to_initial_order(self):
        ranked = rank_candidates(self.data)
        scores = rerank_shortlist(ranked, 2, np.full(4, np.nan), 0.5)
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(scores.tolist(), (-ranked["base_rank"]).tolist())

    def test_pair_deduplication_and_redacted_text(self):
        self.assertEqual(clean_text(" [СКРЫТО] "), "")
        logits = shortlist_logits(self.data, ExampleCrossEncoder(), 4)
        self.assertEqual(logits[0], logits[1])
        self.assertEqual(logits[0], logits[5])
        self.assertGreater(logits[2], logits[0])
        self.assertTrue(np.isnan(logits[3]))

    def test_cached_logits_are_aligned_by_candidate_key(self):
        candidates = self.data.iloc[:2]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "logits.csv"
            path.write_text("search_id,item_id,logit\nb,x,\na,x,0.125\n", encoding="utf-8")
            aligned = read_candidate_scores(path, candidates, ["logit"])["logit"]
            self.assertEqual(aligned.loc[5], 0.125)
            self.assertTrue(pd.isna(aligned.loc[1]))
            path.write_text("search_id,item_id,logit\nb,x,\na,z,0.125\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_candidate_scores(path, candidates, ["logit"])

    def test_multiple_cached_model_scores_keep_key_order(self):
        candidates = self.data.iloc[:2]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            path.write_text("search_id,item_id,model1,model2\nb,x,2,20\na,x,1,10\n", encoding="utf-8")
            aligned = read_candidate_scores(path, candidates, ["model1", "model2"])
            self.assertEqual(aligned.index.tolist(), [5, 1])
            self.assertEqual(aligned["model1"].tolist(), [1.0, 2.0])
            self.assertEqual(aligned["model2"].tolist(), [10.0, 20.0])

    def test_partial_logit_cache_identifies_new_candidates(self):
        candidates = self.data.iloc[:2]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "old-shortlist.csv"
            path.write_text("search_id,item_id,logit\na,z,0.5\na,x,0.125\n", encoding="utf-8")
            logits, cached = reuse_cached_logits(candidates, path)
            self.assertEqual(cached.tolist(), [True, False])
            self.assertEqual(logits[0], 0.125)
            self.assertTrue(np.isnan(logits[1]))
            logits[~cached] = 0.75
            np.testing.assert_array_equal(logits, [0.125, 0.75])
