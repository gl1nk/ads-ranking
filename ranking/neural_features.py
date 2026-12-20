"""Cache the selected 67 features for the neural ranking development split."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ranking.data import DEVELOPMENT_SPLIT, load_labeled_days
from ranking.features import TEXT_DTYPES, tabular_feature_dtypes
from ranking.lexical import fit_title_statistics
from ranking.past_impressions import past_impression_features
from ranking.pretrained import PRETRAINED_REVISION, load_pretrained_encoder
from ranking.score_ensemble import FEATURES67, prepare_day


DEFAULT_DIRECTORY = Path("artifacts/neural-development")
FEATURE_SOURCES = (
    "data.py", "features.py", "lexical.py", "pretrained.py", "search_context.py",
    "past_impressions.py", "neighbors.py", "score_ensemble.py", "neural_features.py",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_development_cache(train_path: Path, directory: Path) -> None:
    train_days, validation_day = DEVELOPMENT_SPLIT
    days = (*train_days, validation_day)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "train_sha256": _sha256(train_path),
        "train_days": list(train_days),
        "validation_day": validation_day,
        "features": FEATURES67,
        "pretrained_revision": PRETRAINED_REVISION,
        "feature_code_sha256": {name: _sha256(Path(__file__).with_name(name)) for name in FEATURE_SOURCES},
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("cached development features differ; choose a new directory")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if all((directory / f"features-day{day}.pkl").is_file() for day in days):
        print("Using cached development features", flush=True)
        return

    data = load_labeled_days(train_path, days, tabular_feature_dtypes() | TEXT_DTYPES)
    print("Preparing impression history using days 0–1 only", flush=True)
    history = past_impression_features(data, train_days)
    statistics = fit_title_statistics(data.loc[data["day"].isin(train_days), "title"])
    encoder = load_pretrained_encoder()
    for day in days:
        path = directory / f"features-day{day}.pkl"
        if path.exists():
            continue
        candidates = data.loc[data["day"].eq(day)]
        print(f"Preparing day {day}: {len(candidates)} candidates", flush=True)
        prepared = prepare_day(candidates, history.loc[candidates.index], statistics, encoder)
        temporary = path.with_suffix(".tmp")
        prepared.to_pickle(temporary)
        temporary.replace(path)
        print(f"Saved {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_DIRECTORY)
    args = parser.parse_args()
    prepare_development_cache(args.train, args.work_dir)


if __name__ == "__main__":
    main()
