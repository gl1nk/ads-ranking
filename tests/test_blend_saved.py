from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ranking.blend_saved import NEIGHBOR_BLEND_WEIGHTS, compare_checkpoint_blends, compare_neighbor_blends
from ranking.metrics import ndcg_at_10_by_search


class SavedNeighborBlendTest(unittest.TestCase):
    def test_compare_and_save_best_with_shuffled_candidate_keys(self):
        data = pd.DataFrame({
            "search_id": ["s1", "s1", "s1", "s2", "s2"],
            "item_id": ["a", "b", "c", "a", "b"],
            "day": [3] * 5,
            "target": [3, 0, 0, 0, 0],
            "pctr": [0.1, 0.3, 0.2, 0.2, 0.1],
        })
        keys = data[["search_id", "item_id"]]
        with TemporaryDirectory() as directory:
            train, yeti, previous, neighbors, output = [Path(directory) / f"{name}.csv" for name in (
                "train", "yeti", "previous", "neighbors", "output",
            )]
            data.to_csv(train, index=False)
            keys.assign(score=[0., 2., 1., 0., 1.]).iloc[::-1].to_csv(yeti, index=False)
            keys.assign(score=[1., 2., 0., 0., 1.]).to_csv(previous, index=False)
            keys.assign(QuerySoftMax=[3., 0., 1., 1., 0.]).iloc[::-1].to_csv(neighbors, index=False)
            report = compare_neighbor_blends(train, yeti, previous, neighbors, output)
            self.assertEqual(list(report["results"]), list(NEIGHBOR_BLEND_WEIGHTS))
            self.assertEqual(report["candidates"], 5)
            self.assertEqual(report["evaluated_searches"], 1)
            best = report["results"][report["best_blend"]]
            self.assertEqual(best["ndcg_at_10"], max(row["ndcg_at_10"] for row in report["results"].values()))
            saved = pd.read_csv(output)
            pd.testing.assert_frame_equal(saved[["search_id", "item_id"]], keys)
            self.assertEqual(ndcg_at_10_by_search(data.assign(score=saved["score"])).mean(), best["ndcg_at_10"])
            tuned = compare_neighbor_blends(
                train, yeti, previous, neighbors, Path(directory) / "tuned.csv", neighbor_weights=(0.35, 0.5, 0.75),
            )
            self.assertEqual(list(tuned["results"]), ["add_neighbors_0.35", "add_neighbors_0.5", "add_neighbors_0.75"])
            self.assertEqual(tuned["results"]["add_neighbors_0.5"], report["results"]["add_neighbors_50"])
            keys.assign(QuerySoftMax=[0., 3., 1., 1., 0.], **{"QuerySoftMax-depth8": [3., 0., 1., 1., 0.]}).to_csv(neighbors, index=False)
            selected = compare_neighbor_blends(
                train, yeti, previous, neighbors, Path(directory) / "selected.csv",
                neighbor_weights=(0.5,), neighbor_score_column="QuerySoftMax-depth8",
            )
            self.assertEqual(selected["neighbor_score_column"], "QuerySoftMax-depth8")
            self.assertEqual(selected["results"]["add_neighbors_0.5"], tuned["results"]["add_neighbors_0.5"])
            keys.assign(PairLogit=[3., 0., 1., 1., 0.]).to_csv(neighbors, index=False)
            pair = compare_neighbor_blends(
                train, yeti, previous, neighbors, Path(directory) / "pair.csv", neighbor_weights=(0.5,),
                neighbor_score_column="PairLogit", neighbor_score_name="PairLogit67",
            )
            self.assertEqual(pair["results"]["add_neighbors_0.5"]["weights"], {"PreviousBlend": 0.5, "PairLogit67": 0.5})
            self.assertEqual(pair["individual_ndcg_at_10"]["PairLogit67"], 1.0)
            keys.assign(**{"PairLogit-250": [0., 3., 1., 1., 0.], "PairLogit-500": [3., 0., 1., 1., 0.]}).to_csv(neighbors, index=False)
            checkpoint_output = Path(directory) / "checkpoint-blend.csv"
            checkpoint_report = compare_checkpoint_blends(train, previous, neighbors, 0.5, checkpoint_output)
            self.assertEqual(checkpoint_report["best_checkpoint"], "PairLogit-500")
            self.assertEqual(checkpoint_report["results"]["PairLogit-500"]["ndcg_at_10"], pair["results"]["add_neighbors_0.5"]["ndcg_at_10"])
            saved_checkpoint = pd.read_csv(checkpoint_output)
            self.assertEqual(ndcg_at_10_by_search(data.assign(score=saved_checkpoint["score"])).mean(), checkpoint_report["results"]["PairLogit-500"]["ndcg_at_10"])
            for invalid in [(0.0,), (1.0,), (0.5, 0.5), (float("nan"),), ()]:
                with self.subTest(weights=invalid), self.assertRaises(ValueError):
                    compare_neighbor_blends(train, yeti, previous, neighbors, output, neighbor_weights=invalid)
