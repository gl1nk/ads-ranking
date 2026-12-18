from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ranking.data import FINAL_SPLIT, load_labeled_days, load_unlabeled_days, split_labeled_days


class LoadLabeledDaysTest(unittest.TestCase):
    def load(self, rows, days):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text(
                "search_id,item_id,day,target,pctr,price\n" + rows, encoding="utf-8"
            )
            return load_labeled_days(path, days, {"pctr": "float64", "price": "float64"})

    def test_selects_complete_searches_and_preserves_string_ids(self):
        data = self.load("02,10,3,1,0.2,\n01,1,0,0,0.3,1\n02,2,3,0,0.1,2\n", (3,))
        self.assertEqual(data["search_id"].tolist(), ["02", "02"])
        self.assertEqual(data["item_id"].tolist(), ["10", "2"])
        self.assertTrue(data["price"].isna().iloc[0])

    def test_adjacent_scores_remain_distinct(self):
        data = self.load("a,1,3,1,0.1,1\na,2,3,0,0.10000000000000002,1\n", (3,))
        self.assertEqual(data["pctr"].tolist(), [0.1, 0.10000000000000002])

    def test_rejects_a_search_shared_by_selected_and_excluded_days(self):
        with self.assertRaisesRegex(ValueError, "multiple days"):
            self.load("a,1,0,1,0.2,1\na,2,3,0,0.1,2\n", (3,))

    def test_rejects_a_search_shared_by_two_selected_days(self):
        with self.assertRaisesRegex(ValueError, "multiple days"):
            self.load("a,1,0,1,0.2,1\na,2,3,0,0.1,2\n", (0, 3))

    def test_rejects_a_requested_day_with_no_rows(self):
        with self.assertRaisesRegex(ValueError, "no candidates"):
            self.load("a,1,0,1,0.2,1\n", (0, 3))

    def test_final_split_keeps_day_four_separate_and_excludes_day_three(self):
        train_days, validation_day = FINAL_SPLIT
        data = self.load(
            "val,2,4,0,0.4,1\nb,1,1,1,0.2,1\na,2,0,0,0.1,1\n"
            "gap,1,3,3,0.3,1\na,10,0,1,0.2,1\nc,1,2,1,0.3,1\nval,1,4,3,0.2,1\n",
            (*train_days, validation_day),
        )
        train, validation = split_labeled_days(data, train_days, validation_day)
        self.assertEqual(train["day"].tolist(), [0, 0, 1, 2])
        self.assertEqual(train["item_id"].tolist(), ["10", "2", "1", "1"])
        self.assertEqual(validation["day"].tolist(), [4, 4])
        self.assertEqual(validation["item_id"].tolist(), ["2", "1"])
        self.assertEqual(set(train["search_id"]) & set(validation["search_id"]), set())

    def test_strict_training_read_rejects_unexpected_days(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text(
                "search_id,item_id,day,target,pctr\na,1,0,1,0.2\nb,2,5,0,0.1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unexpected days"):
                load_labeled_days(path, (0,), {"pctr": "float64"}, allow_extra_days=False)


class LoadUnlabeledDaysTest(unittest.TestCase):
    def load(self, rows, days):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.csv"
            path.write_text("search_id,item_id,day,pctr\n" + rows, encoding="utf-8")
            return load_unlabeled_days(path, days, {"pctr": "float64"})

    def test_preserves_string_ids_and_candidate_order_without_a_target(self):
        data = self.load("02,001,9,0.4\n01,NA,8,0.1\n02,010,9,0.2\n", (8, 9))
        self.assertEqual(data["search_id"].tolist(), ["02", "01", "02"])
        self.assertEqual(data["item_id"].tolist(), ["001", "NA", "010"])
        self.assertNotIn("target", data.columns)

    def test_rejects_test_rows_outside_expected_days(self):
        with self.assertRaisesRegex(ValueError, "unexpected days"):
            self.load("a,1,8,0.2\nb,2,7,0.1\n", (8,))
