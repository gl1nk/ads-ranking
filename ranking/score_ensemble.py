"""Prepare full-train/test features and reproduce the selected ranking ensemble."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from ranking.catboost_model import YETIRANK_LOSS, catboost_parameters, prediction_pool, training_pool
from ranking.data import CANDIDATE_KEYS, SUBMISSION_TEST_DAYS, SUBMISSION_TRAIN_DAYS, load_labeled_days, load_unlabeled_days, read_candidate_scores, write_csv
from ranking.ensemble import blend_scores, normalize_within_search
from ranking.features import SELECTED_TEXT_FEATURE, TEXT_DTYPES, prepare_features, tabular_feature_dtypes
from ranking.lexical import LEXICAL_FEATURES, fit_title_statistics, lexical_features
from ranking.neighbors import NEIGHBOR_FEATURES, neighbor_features
from ranking.past_impressions import PAST_IMPRESSION_FEATURES, past_impression_features
from ranking.pretrained import PRETRAINED_FEATURES, PRETRAINED_REVISION, load_pretrained_encoder, pretrained_features
from ranking.search_context import SEARCH_CONTEXT_FEATURES, search_context_features


FEATURES44 = [
    *tabular_feature_dtypes(), "query_title_overlap", SELECTED_TEXT_FEATURE,
    *LEXICAL_FEATURES, *SEARCH_CONTEXT_FEATURES, *PRETRAINED_FEATURES,
]
FEATURES58 = [*FEATURES44, *PAST_IMPRESSION_FEATURES]
FEATURES67 = [*FEATURES58, *NEIGHBOR_FEATURES]
FEATURES_BY_COUNT = {44: FEATURES44, 58: FEATURES58, 67: FEATURES67}
MODEL_CONFIGURATIONS = {
    "YetiRank44": (YETIRANK_LOSS, 44, 250, "CPU"),
    "YetiRank58": (YETIRANK_LOSS, 58, 250, "CPU"),
    "QuerySoftMax58": ("QuerySoftMax", 58, 250, "GPU"),
    "QuerySoftMax67": ("QuerySoftMax", 67, 500, "GPU"),
    "PairLogit67": ("PairLogit", 67, 1000, "GPU"),
    "YetiRankClassic67": ("YetiRank:mode=Classic", 67, 500, "GPU"),
}
_HISTORY_FIELDS = ["day", *CANDIDATE_KEYS, "query", "title", "category", "location_id", "pctr", "price"]


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_parameters(name: str, threads: int) -> dict:
    loss, _, iterations, device = MODEL_CONFIGURATIONS[name]
    return {"loss_function": loss, **catboost_parameters(iterations, threads, learning_rate=0.05, task_type=device)}


def _check_manifest(train_path: Path, test_path: Path, directory: Path, threads: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    feature_files = ("features.py", "lexical.py", "pretrained.py", "search_context.py", "past_impressions.py", "neighbors.py")
    manifest = {
        "train_sha256": _file_hash(train_path), "test_sha256": _file_hash(test_path),
        "train_days": list(SUBMISSION_TRAIN_DAYS), "test_days": list(SUBMISSION_TEST_DAYS),
        "features": FEATURES67, "pretrained_revision": PRETRAINED_REVISION,
        "feature_code_sha256": {name: _file_hash(Path(__file__).with_name(name)) for name in feature_files},
        "models": {name: _model_parameters(name, threads) | {"feature_count": config[1]} for name, config in MODEL_CONFIGURATIONS.items()},
    }
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("cached data or model configuration differs; choose a new work directory")
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)


def _day_path(directory: Path, day: int) -> Path:
    return directory / f"features-day{day}.pkl"


def prepare_day(candidates: pd.DataFrame, history: pd.DataFrame, statistics, encoder) -> pd.DataFrame:
    """Apply the same 67 features to complete searches of a single day."""
    data = pd.concat([candidates, history, lexical_features(candidates, statistics)], axis=1)
    data = pd.concat([data, pretrained_features(data, encoder, statistics)], axis=1)
    data = pd.concat([data, neighbor_features(data, encoder)], axis=1)
    data, _ = prepare_features(data, list(tabular_feature_dtypes()), text=SELECTED_TEXT_FEATURE)
    data = pd.concat([data, search_context_features(data)], axis=1)
    keys = [*CANDIDATE_KEYS, "day"]
    if "target" in data:
        keys.append("target")
    return data[[*keys, *FEATURES67]]


def prepare_feature_cache(train_path: Path, test_path: Path, directory: Path) -> None:
    if all(_day_path(directory, day).is_file() for day in (*SUBMISSION_TRAIN_DAYS, *SUBMISSION_TEST_DAYS)):
        print("Using cached feature tables", flush=True)
        return
    dtypes = tabular_feature_dtypes() | TEXT_DTYPES
    train = load_labeled_days(train_path, SUBMISSION_TRAIN_DAYS, dtypes, allow_extra_days=False)
    test = load_unlabeled_days(test_path, SUBMISSION_TEST_DAYS, dtypes)
    if set(train["search_id"]).intersection(test["search_id"]):
        raise ValueError("train and test share search IDs")
    for data in (train, test):
        if data[CANDIDATE_KEYS].eq("").any().any() or data.duplicated(CANDIDATE_KEYS).any():
            raise ValueError("expected unique nonempty candidate keys")
    print("Preparing impression history from labeled training days only", flush=True)
    history_inputs = pd.concat([train[_HISTORY_FIELDS], test[_HISTORY_FIELDS]], ignore_index=True)
    history = past_impression_features(history_inputs, SUBMISSION_TRAIN_DAYS)
    del history_inputs
    statistics = fit_title_statistics(train["title"])
    encoder = load_pretrained_encoder()
    for data, days, offset in ((train, SUBMISSION_TRAIN_DAYS, 0), (test, SUBMISSION_TEST_DAYS, len(train))):
        for day in days:
            path = _day_path(directory, day)
            if path.exists():
                continue
            candidates = data.loc[data["day"].eq(day)]
            print(f"Preparing day {day}: {len(candidates)} candidates", flush=True)
            past = history.iloc[offset + candidates.index.to_numpy()].set_axis(candidates.index)
            prepared = prepare_day(candidates, past, statistics, encoder)
            temp = path.with_suffix(".tmp")
            prepared.to_pickle(temp)
            temp.replace(path)
            del prepared, past, candidates


def _read_days(directory: Path, days: tuple[int, ...], columns: list[str]) -> pd.DataFrame:
    return pd.concat([pd.read_pickle(_day_path(directory, day))[columns] for day in days], ignore_index=True)


def train_models(directory: Path, names: list[str], threads: int) -> None:
    for feature_count, features in FEATURES_BY_COUNT.items():
        selected = [name for name in names if MODEL_CONFIGURATIONS[name][1] == feature_count]
        if not selected:
            continue
        test = _read_days(directory, SUBMISSION_TEST_DAYS, [*CANDIDATE_KEYS, *features])
        keys = test[CANDIDATE_KEYS]
        pending = []
        for name in selected:
            output = directory / f"{name}-scores.csv"
            if output.exists():
                existing = read_candidate_scores(output, keys, ["score"])["score"].to_numpy()
                if not np.isfinite(existing).all():
                    raise ValueError(f"nonfinite cached predictions for {name}")
                print(f"Using cached scores for {name}", flush=True)
            else:
                pending.append(name)
        if not pending:
            del test, keys
            continue
        test_pool = prediction_pool(test, features, threads)
        del test
        train = _read_days(directory, SUBMISSION_TRAIN_DAYS, [*CANDIDATE_KEYS, "target", *features]).sort_values(CANDIDATE_KEYS)
        train_pool = training_pool(train, features, threads)
        del train
        for name in pending:
            print(f"Training {name}: {_model_parameters(name, threads)}", flush=True)
            model = CatBoostRanker(verbose=25, **_model_parameters(name, threads)).fit(train_pool)
            scores = model.predict(test_pool, thread_count=threads)
            if scores.shape != (len(keys),) or not np.isfinite(scores).all():
                raise ValueError(f"invalid test scores for {name}")
            write_csv(keys.assign(score=scores), directory / f"{name}-scores.csv")
            print(f"Saved {name}: {len(scores)} test scores", flush=True)
            del model, scores
        del train_pool, test_pool, keys


def combine_selected_scores(search_ids: pd.Series, predictions: dict[str, np.ndarray], classic_weight: float = 0.0) -> np.ndarray:
    if not 0 <= classic_weight < 1:
        raise ValueError("classic weight must be between zero and one")
    normalized = {name: normalize_within_search(search_ids, scores) for name, scores in predictions.items()}
    yeti = blend_scores(normalized, {"YetiRank44": 0.5, "YetiRank58": 0.5})
    combined = 0.5 * normalize_within_search(search_ids, yeti) + 0.5 * normalized["QuerySoftMax58"]
    combined = (1 - 0.55) * normalize_within_search(search_ids, combined) + 0.55 * normalized["QuerySoftMax67"]
    combined = (1 - 0.275) * normalize_within_search(search_ids, combined) + 0.275 * normalized["PairLogit67"]
    if classic_weight:
        combined = (1 - classic_weight) * normalize_within_search(search_ids, combined) + classic_weight * normalized["YetiRankClassic67"]
    return combined


def assemble(directory: Path, output: Path, classic_weight: float) -> None:
    keys = _read_days(directory, SUBMISSION_TEST_DAYS, CANDIDATE_KEYS)
    names = [name for name in MODEL_CONFIGURATIONS if name != "YetiRankClassic67" or classic_weight]
    scores = {name: read_candidate_scores(directory / f"{name}-scores.csv", keys, ["score"])["score"].to_numpy() for name in names}
    final = combine_selected_scores(keys["search_id"], scores, classic_weight)
    write_csv(keys.assign(score=final), output)
    print(f"Saved {len(keys)} final ensemble scores to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--models", nargs="+", choices=MODEL_CONFIGURATIONS)
    parser.add_argument("--assemble-output", type=Path)
    parser.add_argument("--classic-weight", type=float, default=0.0)
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.classic_weight < 1:
        parser.error("threads must be positive and classic weight must be between zero and one")
    if args.assemble_output is not None and args.assemble_output.exists():
        parser.error("ensemble output already exists; choose a new path")
    if not args.prepare_only and not args.models and args.assemble_output is None:
        parser.error("choose --prepare-only, --models, or --assemble-output")
    _check_manifest(args.train, args.test, args.work_dir, args.threads)
    prepare_feature_cache(args.train, args.test, args.work_dir)
    if args.models:
        train_models(args.work_dir, args.models, args.threads)
    if args.assemble_output is not None:
        assemble(args.work_dir, args.assemble_output, args.classic_weight)


if __name__ == "__main__":
    main()
