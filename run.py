import argparse
from pathlib import Path

import pandas as pd

from ranking.data import load_labeled_days
from ranking.metrics import ndcg_at_10_by_search


def load_baseline_day(path: Path, day: int) -> pd.DataFrame:
    validation = load_labeled_days(path, (day,), {"pctr": "float64"})
    return validation.drop(columns="day").rename(columns={"pctr": "score"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the pctr baseline.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--day", type=int, default=3, help="validation day (default: 3)")
    args = parser.parse_args()

    try:
        validation = load_baseline_day(args.train, args.day)
        per_search = ndcg_at_10_by_search(validation)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if per_search.empty:
        parser.error(f"day {args.day} has no searches with a positive target")

    print(f"Validation day: {args.day}")
    print(f"Candidates: {len(validation)}")
    print(f"Searches: {validation['search_id'].nunique()}")
    print(f"Evaluated searches: {len(per_search)}")
    print(f"NDCG@10 = {per_search.mean():.8f}")


if __name__ == "__main__":
    main()
