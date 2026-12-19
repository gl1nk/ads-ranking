from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ranking.compare import compare_models


class CompareCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "search_id": ["s0", "s0", "s1", "s1", "s3", "s3"],
            "item_id": ["a", "b"] * 3,
            "day": [0, 0, 1, 1, 3, 3],
            "target": [1, 0, 1, 0, 3, 0],
            "pctr": [0.2, 0.1] * 3,
            "price": [10, 20] * 3,
            "item_age_days": [5, 6] * 3,
            "category": ["category"] * 6,
            "location_id": ["location"] * 6,
        })

    def test_best_checkpoint_and_full_model_scores_are_saved_separately(self):
        with TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            full = Path(directory) / "full.csv"
            best = Path(directory) / "best.csv"
            checkpoints = Path(directory) / "checkpoints.csv"
            self.data.to_csv(train, index=False)
            with patch("ranking.compare.CatBoostRanker") as ranker:
                ranker.return_value.predict.side_effect = lambda pool, *, ntree_end=0, thread_count: (
                    np.array([1.0, 0.0]) if ntree_end == 2 else np.array([0.0, 1.0])
                )
                report = compare_models(
                    train, 3, 1, without_history=True, query_softmax=True, checkpoints=(1, 2, 3),
                    model_scores_output=full, best_checkpoint_scores_output=best,
                    checkpoint_scores_output=checkpoints,
                )
            self.assertEqual(report["best_checkpoint"], 2)
            self.assertEqual(report["best_checkpoint_ndcg_at_10"], 1.0)
            self.assertLess(report["results"]["QuerySoftMax"]["ndcg_at_10"], 1.0)
            self.assertEqual(pd.read_csv(best)["QuerySoftMax"].tolist(), [1.0, 0.0])
            self.assertEqual(pd.read_csv(full)["QuerySoftMax"].tolist(), [0.0, 1.0])
            self.assertEqual(report["best_checkpoint_scores_output"], str(best))
            checkpoint_scores = pd.read_csv(checkpoints)
            self.assertEqual(checkpoint_scores["QuerySoftMax-1"].tolist(), [0., 1.])
            self.assertEqual(checkpoint_scores["QuerySoftMax-2"].tolist(), [1., 0.])
            self.assertEqual(checkpoint_scores["QuerySoftMax-3"].tolist(), [0., 1.])
            self.assertEqual(report["checkpoint_scores_output"], str(checkpoints))

    def test_gpu_tuning_shares_pools_and_records_both_parameter_sets(self):
        with TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            scores = Path(directory) / "scores.csv"
            self.data.to_csv(train, index=False)
            with patch("ranking.compare.CatBoostRanker") as ranker:
                ranker.return_value.predict.side_effect = [np.array([1., 0.]), np.array([0., 1.])]
                report = compare_models(
                    train, 500, 1, without_history=True, tune_query_softmax=True,
                    learning_rate=0.05, task_type="GPU", model_scores_output=scores,
                )
                calls = [call.kwargs for call in ranker.call_args_list]
                self.assertEqual(len(calls), 2)
                self.assertEqual([(p["depth"], p["learning_rate"]) for p in calls], [(8, 0.05), (6, 0.025)])
                self.assertTrue(all(p["task_type"] == "GPU" and p["iterations"] == 500 for p in calls))
                fits = ranker.return_value.fit.call_args_list
                self.assertIs(fits[0].args[0], fits[1].args[0])
            for name, params in zip(("QuerySoftMax-depth8", "QuerySoftMax-rate0025"), calls, strict=True):
                self.assertEqual(report["results"][name]["parameters"], {k: v for k, v in params.items() if k not in {"loss_function", "verbose"}})
            self.assertEqual(pd.read_csv(scores)["QuerySoftMax-depth8"].tolist(), [1., 0.])
            self.assertEqual(pd.read_csv(scores)["QuerySoftMax-rate0025"].tolist(), [0., 1.])

    def test_pair_logit_gpu_uses_same_ranker_parameters_and_exports_scores(self):
        with TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            scores = Path(directory) / "pairlogit.csv"
            self.data.to_csv(train, index=False)
            with patch("ranking.compare.CatBoostRanker") as ranker:
                ranker.return_value.predict.return_value = np.array([1., 0.])
                report = compare_models(
                    train, 500, 1, without_history=True, pair_logit=True,
                    learning_rate=0.05, task_type="GPU", model_scores_output=scores,
                )
                params = ranker.call_args.kwargs
                self.assertEqual(params["loss_function"], "PairLogit")
                self.assertEqual((params["depth"], params["learning_rate"], params["iterations"], params["task_type"]), (6, 0.05, 500, "GPU"))
            self.assertEqual(report["results"]["PairLogit"]["ndcg_at_10"], 1.0)
            self.assertEqual(pd.read_csv(scores)["PairLogit"].tolist(), [1., 0.])

    def test_classic_yetirank_gpu_exports_scores(self):
        with TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            scores = Path(directory) / "classic.csv"
            self.data.to_csv(train, index=False)
            with patch("ranking.compare.CatBoostRanker") as ranker:
                ranker.return_value.predict.return_value = np.array([1., 0.])
                report = compare_models(
                    train, 500, 1, without_history=True, yeti_classic=True,
                    learning_rate=0.05, task_type="GPU", model_scores_output=scores,
                )
                params = ranker.call_args.kwargs
                self.assertEqual(params["loss_function"], "YetiRank:mode=Classic")
                self.assertEqual((params["depth"], params["learning_rate"], params["iterations"], params["task_type"]), (6, 0.05, 500, "GPU"))
            self.assertEqual(report["results"]["YetiRankClassic"]["ndcg_at_10"], 1.0)
            self.assertEqual(pd.read_csv(scores)["YetiRankClassic"].tolist(), [1., 0.])
