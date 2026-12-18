import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.data import CANDIDATE_KEYS, write_csv


SUBMISSION_COLUMNS = [*CANDIDATE_KEYS, "score"]


def build_submission(template: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Match scores to template keys and preserve the template's candidate order."""
    for name, frame in (("template", template), ("scores", scores)):
        if (
            len(frame.columns) != len(SUBMISSION_COLUMNS)
            or set(frame.columns) != set(SUBMISSION_COLUMNS)
        ):
            raise ValueError(f"{name} must contain exactly search_id, item_id, score")
        keys = frame[CANDIDATE_KEYS]
        if frame.empty or keys.isna().any().any() or keys.eq("").any().any():
            raise ValueError(f"{name} must contain nonempty candidate keys")
        if frame.duplicated(CANDIDATE_KEYS).any():
            raise ValueError(f"{name} contains duplicate candidate keys")

    numeric_scores = pd.to_numeric(scores["score"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if not np.isfinite(numeric_scores).all():
        raise ValueError("each score must be a finite number")
    if len(template) != len(scores):
        raise ValueError("template and scores must contain the same number of candidates")

    submission = template[CANDIDATE_KEYS].merge(
        scores[SUBMISSION_COLUMNS], on=CANDIDATE_KEYS, how="left", sort=False,
        validate="one_to_one",
    )
    if submission["score"].isna().any():
        raise ValueError("template and scores contain different candidate keys")
    return submission[SUBMISSION_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build submission.csv in the order of the provided template.")
    parser.add_argument("--template", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--scores", type=Path, default=Path("artifacts/yetirank-test-scores.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/submission.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Pass a new --output path.")

    # Keep the original decimal score strings so CSV serialization cannot introduce ties.
    dtypes = dict.fromkeys(SUBMISSION_COLUMNS, "string")
    try:
        template = pd.read_csv(args.template, dtype=dtypes, keep_default_na=False)
        scores = pd.read_csv(args.scores, dtype=dtypes, keep_default_na=False)
        submission = build_submission(template, scores)
        write_csv(submission, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {len(submission)} candidates to {args.output} in template order")


if __name__ == "__main__":
    main()
