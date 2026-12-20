import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


if importlib.util.find_spec("torch") is not None:
    import torch
    from ranking.compare_neural import NUMERIC_FEATURES, Preprocessor, Ranker, SearchData, predict_scores, query_softmax_losses, train_ranker
    from ranking.features import CATEGORICAL_FEATURES


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is optional")
class NeuralRankingTest(unittest.TestCase):
    def test_loss_ignores_padding_and_zero_gain_searches(self):
        scores = torch.tensor([[0.0, 1.0, 99.0], [1.0, 2.0, 3.0]], requires_grad=True)
        target = torch.tensor([[1.0, 3.0, 3.0], [0.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        loss, active = query_softmax_losses(scores, target, mask)
        expected = torch.logsumexp(scores[0, :2], dim=0) - 0.75
        torch.testing.assert_close(loss, expected)
        self.assertEqual(active.item(), 1)
        loss.backward()
        torch.testing.assert_close(scores.grad[0, 2], torch.tensor(0.0))
        torch.testing.assert_close(scores.grad[1], torch.zeros(3))

    def test_deepsets_is_equivariant_and_masks_padding(self):
        torch.manual_seed(42)
        model = Ranker([4, 4], use_context=True).eval()
        numeric = torch.randn(2, 4, 2 * len(NUMERIC_FEATURES))
        categories = torch.randint(0, 4, (2, 4, 2))
        mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        with torch.no_grad():
            expected = model(numeric, categories, mask)
            perm = torch.tensor([2, 0, 3, 1])
            permuted = model(numeric[:, perm], categories[:, perm], mask[:, perm])
            torch.testing.assert_close(permuted[mask[:, perm]], expected[:, perm][mask[:, perm]])
            numeric[~mask] = 1000
            categories[~mask] = 3
            torch.testing.assert_close(model(numeric, categories, mask)[mask], expected[mask])

    def test_self_attention_is_equivariant_and_masks_padding(self):
        torch.manual_seed(42)
        model = Ranker([4, 4], use_context=False, attention_heads=4).eval()
        numeric = torch.randn(2, 4, 2 * len(NUMERIC_FEATURES))
        categories = torch.randint(0, 4, (2, 4, 2))
        mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        with torch.no_grad():
            expected = model(numeric, categories, mask)
            permutation = torch.tensor([2, 0, 3, 1])
            permuted = model(numeric[:, permutation], categories[:, permutation], mask[:, permutation])
            torch.testing.assert_close(permuted[mask[:, permutation]], expected[:, permutation][mask[:, permutation]])
            numeric[~mask] = 1000
            categories[~mask] = 3
            torch.testing.assert_close(model(numeric, categories, mask)[mask], expected[mask])

    def test_preprocessing_and_whole_search_batches(self):
        data = pd.DataFrame({name: [1., 2., np.nan] for name in NUMERIC_FEATURES})
        data["pctr"] = [0.1, 0.2, 0.3]
        for name in CATEGORICAL_FEATURES:
            data[name] = ["a", "b", "unknown"]
        data = data.assign(search_id=["s", "s", "t"], item_id=["a", "b", "c"], target=[0, 3, 1])
        preprocessor = Preprocessor(data.iloc[:2])
        numeric, categories = preprocessor.encode(data)
        self.assertTrue(np.isfinite(numeric).all())
        self.assertTrue((categories[-1] == 0).all())
        dataset = SearchData(data, preprocessor, torch.device("cpu"))
        _, _, target, mask = next(dataset.batches(np.array([1, 0]), 2))
        self.assertEqual(mask.tolist(), [[True, False], [True, True]])
        self.assertEqual(target[mask].tolist(), [1., 0., 3.])

    def test_fixed_epoch_evaluates_only_after_final_training_epoch(self):
        data = pd.DataFrame({name: [1., 2.] for name in NUMERIC_FEATURES})
        data["pctr"] = [0.1, 0.2]
        for name in CATEGORICAL_FEATURES:
            data[name] = ["a", "b"]
        data = data.assign(search_id=["s", "s"], item_id=["a", "b"], target=[0, 3])
        preprocessor = Preprocessor(data)
        dataset = SearchData(data, preprocessor, torch.device("cpu"))
        with TemporaryDirectory() as directory, patch(
            "ranking.compare_neural.evaluate", return_value=(np.array([0., 1.]), 1.0, 0.5),
        ) as evaluate:
            result, _ = train_ranker("MLP", dataset, dataset, preprocessor, 3, 1, 0.001,
                                    Path(directory), select_best=False, seed=73)
            checkpoint = torch.load(Path(directory) / "MLP.pt", map_location="cpu")
        evaluate.assert_called_once()
        self.assertEqual(result["seed"], 73)
        self.assertEqual(checkpoint["seed"], 73)
        self.assertEqual(result["best_epoch"], 3)
        self.assertNotIn("ndcg_at_10", result["learning_curve"][0])
        self.assertNotIn("ndcg_at_10", result["learning_curve"][1])
        self.assertEqual(result["learning_curve"][2]["ndcg_at_10"], 1.0)

    def test_fixed_full_train_and_unlabeled_prediction(self):
        data = pd.DataFrame({name: [1., 2.] for name in NUMERIC_FEATURES})
        data["pctr"] = [0.1, 0.2]
        for name in CATEGORICAL_FEATURES:
            data[name] = ["a", "b"]
        data = data.assign(search_id=["s", "s"], item_id=["a", "b"], target=[0, 3])
        preprocessor = Preprocessor(data)
        train = SearchData(data, preprocessor, torch.device("cpu"))
        test = SearchData(data.drop(columns="target"), preprocessor, torch.device("cpu"))
        with TemporaryDirectory() as directory, patch("ranking.compare_neural.evaluate") as evaluate:
            result, scores = train_ranker("MLP", train, None, preprocessor, 2, 1, 0.001,
                                          Path(directory), select_best=False)
            checkpoint = torch.load(Path(directory) / "MLP.pt", map_location="cpu")
        evaluate.assert_not_called()
        self.assertIsNone(scores)
        self.assertIsNone(result["ndcg_at_10"])
        self.assertEqual(checkpoint["best_epoch"], 2)
        model = Ranker(preprocessor.category_sizes, use_context=False, **checkpoint["architecture"])
        model.load_state_dict(checkpoint["state_dict"])
        self.assertTrue(np.isfinite(predict_scores(model, test, 1)).all())
        self.assertEqual(predict_scores(model, test, 1).shape, (2,))
