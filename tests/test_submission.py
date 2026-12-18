from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from ranking.data import write_csv
from ranking.submission import SUBMISSION_COLUMNS, build_submission


class BuildSubmissionTest(unittest.TestCase):
    def setUp(self):
        self.template = pd.DataFrame(
            [("02", "001", "0"), ("01", "10", "0")], columns=SUBMISSION_COLUMNS
        )
        self.scores = pd.DataFrame(
            [("01", "10", "0.1"), ("02", "001", "0.10000000000000002")],
            columns=SUBMISSION_COLUMNS,
        )

    def test_aligns_to_template_and_preserves_exact_score_strings(self):
        result = build_submission(self.template, self.scores)
        self.assertEqual(list(result.columns), SUBMISSION_COLUMNS)
        self.assertEqual(
            list(result.itertuples(index=False, name=None)),
            [("02", "001", "0.10000000000000002"), ("01", "10", "0.1")],
        )

    def test_rejects_missing_or_different_candidate_keys(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            build_submission(self.template, self.scores.iloc[:1])
        different = self.scores.copy()
        different.loc[0, "item_id"] = "99"
        with self.assertRaisesRegex(ValueError, "different candidate keys"):
            build_submission(self.template, different)

    def test_rejects_duplicate_or_empty_keys_in_either_file(self):
        for invalid_side in ("template", "scores"):
            for kind in ("duplicate", "empty"):
                with self.subTest(invalid_side=invalid_side, kind=kind):
                    template, scores = self.template.copy(), self.scores.copy()
                    invalid = template if invalid_side == "template" else scores
                    if kind == "duplicate":
                        invalid.loc[1, ["search_id", "item_id"]] = invalid.loc[
                            0, ["search_id", "item_id"]
                        ].tolist()
                    else:
                        invalid.loc[0, "item_id"] = ""
                    with self.assertRaisesRegex(ValueError, "duplicate|nonempty"):
                        build_submission(template, scores)

    def test_rejects_nonfinite_or_nonnumeric_scores(self):
        for value in ("NaN", "inf", "", "invalid"):
            with self.subTest(value=value):
                scores = self.scores.copy()
                scores.loc[0, "score"] = value
                with self.assertRaisesRegex(ValueError, "finite number"):
                    build_submission(self.template, scores)

    def test_rejects_unexpected_columns(self):
        with self.assertRaisesRegex(ValueError, "exactly"):
            build_submission(self.template, self.scores.assign(day=8))


class WriteCsvTest(unittest.TestCase):
    def test_keeps_existing_files_and_removes_incomplete_new_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "submission.csv"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_csv(pd.DataFrame({"score": [0.1]}), path)
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")

            def failing_write(frame, stream, **kwargs):
                stream.write("partial")
                raise OSError("write failed")

            unfinished = Path(directory) / "unfinished.csv"
            with patch.object(pd.DataFrame, "to_csv", failing_write):
                with self.assertRaisesRegex(OSError, "write failed"):
                    write_csv(pd.DataFrame({"score": [0.1]}), unfinished)
            self.assertFalse(unfinished.exists())
