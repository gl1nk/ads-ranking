import argparse
from pathlib import Path

import pandas as pd

from ranking.metrics import ndcg_at_10_by_search


def load_baseline_day(path: Path, day: int) -> pd.DataFrame:
    selected = []
    other_searches = set()
    columns = ["search_id", "item_id", "day", "target", "pctr"]
    dtypes = {
        "search_id": "string",
        "item_id": "string",
        "day": "int64",
        "target": "int64",
        "pctr": "float64",
    }

    with pd.read_csv(
        path, usecols=columns, dtype=dtypes, keep_default_na=False,
        float_precision="round_trip", chunksize=200_000
    ) as chunks:
        for chunk in chunks:
            in_day = chunk["day"].eq(day)
            selected.append(chunk.loc[in_day, ["search_id", "item_id", "target", "pctr"]])
            other_searches.update(chunk.loc[~in_day, "search_id"].unique())

    validation = pd.concat(selected, ignore_index=True)
    if validation.empty:
        raise ValueError(f"day {day} has no candidates")
    if other_searches.intersection(validation["search_id"].unique()):
        raise ValueError(f"some searches on day {day} also occur on other days")
    return validation.rename(columns={"pctr": "score"})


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
