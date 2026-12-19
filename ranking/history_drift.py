import argparse
import json
from pathlib import Path

import pandas as pd

from ranking.features import VIEW_RECENCY_FEATURES


HISTORY_COLUMNS = [
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d", "user_history_present",
    *VIEW_RECENCY_FEATURES,
]


def summarize_history(path: Path) -> dict:
    """Describe the supplied history fields by day without reading targets."""
    data = pd.read_csv(path, usecols=["day", *HISTORY_COLUMNS], dtype={column: "float64" for column in HISTORY_COLUMNS})
    days = {}
    for day, candidates in data.groupby("day", sort=True):
        fields = {}
        for column in HISTORY_COLUMNS:
            values = candidates[column].dropna()
            fields[column] = {
                "present_fraction": len(values) / len(candidates),
                "median": float(values.median()) if len(values) else None,
                "p90": float(values.quantile(0.9)) if len(values) else None,
            }
        days[str(day)] = {"candidates": len(candidates), "features": fields}
    return days


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare supplied viewing-history signals across train and test days.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/history-drift.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("report must be a new path")
    report = {"train": summarize_history(args.train), "test": summarize_history(args.test)}
    for split, days in report.items():
        for day, summary in days.items():
            fields = summary["features"]
            print(
                f"{split} day {day}: views median={fields['user_views_7d']['median']}; "
                f"item hours median={fields['user_item_hours_since_view']['median']} "
                f"(present {fields['user_item_hours_since_view']['present_fraction']:.2%}); "
                f"category hours median={fields['user_logcat_hours_since_view']['median']} "
                f"(present {fields['user_logcat_hours_since_view']['present_fraction']:.2%})",
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved history distributions to {args.output}")


if __name__ == "__main__":
    main()
