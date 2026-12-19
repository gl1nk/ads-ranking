from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ranking.compare import compare_models


class CompareCheckpointTest(unittest.TestCase):
    def test_best_checkpoint_and_full_model_scores_are_saved_separately(self):
        data = pd.DataFrame({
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
        with TemporaryDirectory() as directory:
            train = Path(directory) / "train.csv"
            full = Path(directory) / "full.csv"
            best = Path(directory) / "best.csv"
            data.to_csv(train, index=False)
            with patch("ranking.compare.CatBoostRanker") as ranker:
                ranker.return_value.predict.side_effect = lambda pool, *, ntree_end=0, thread_count: (
                    np.array([1.0, 0.0]) if ntree_end == 2 else np.array([0.0, 1.0])
                )
                report = compare_models(
                    train, 3, 1, without_history=True, query_softmax=True, checkpoints=(1, 2, 3),
                    model_scores_output=full, best_checkpoint_scores_output=best,
                )
            self.assertEqual(report["best_checkpoint"], 2)
            self.assertEqual(report["best_checkpoint_ndcg_at_10"], 1.0)
            self.assertLess(report["results"]["QuerySoftMax"]["ndcg_at_10"], 1.0)
            self.assertEqual(pd.read_csv(best)["QuerySoftMax"].tolist(), [1.0, 0.0])
            self.assertEqual(pd.read_csv(full)["QuerySoftMax"].tolist(), [0.0, 1.0])
            self.assertEqual(report["best_checkpoint_scores_output"], str(best))
