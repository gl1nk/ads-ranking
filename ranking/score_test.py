import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostError, CatBoostRanker

from ranking.catboost_model import (
    DEFAULT_ITERATIONS,
    YETIRANK_LOSS,
    catboost_parameters,
    prediction_pool,
    training_pool,
)
from ranking.data import (
    CANDIDATE_KEYS,
    SUBMISSION_TEST_DAYS,
    SUBMISSION_TRAIN_DAYS,
    load_labeled_days,
    load_unlabeled_days,
)
from ranking.features import (
    SELECTED_TEXT_FEATURE,
    TEXT_DTYPES,
    prepare_features,
    tabular_feature_dtypes,
)


def _fit_selected_ranker(train_path: Path, threads: int) -> CatBoostRanker:
    tabular_dtypes = tabular_feature_dtypes()
    train = load_labeled_days(
        train_path, SUBMISSION_TRAIN_DAYS, tabular_dtypes | TEXT_DTYPES, allow_extra_days=False
    )
    train, features = prepare_features(train, list(tabular_dtypes), text=SELECTED_TEXT_FEATURE)
    train = train.sort_values(CANDIDATE_KEYS)
    print(
        f"Training days: {', '.join(map(str, SUBMISSION_TRAIN_DAYS))}; "
        f"{len(train)} candidates; {train['search_id'].nunique()} searches; {len(features)} features",
        flush=True,
    )
    pool = training_pool(train, features, threads)
    del train
    model = CatBoostRanker(
        loss_function=YETIRANK_LOSS,
        verbose=25,
        **catboost_parameters(DEFAULT_ITERATIONS, threads),
    )
    return model.fit(pool)


def score_test(train_path: Path, test_path: Path, threads: int) -> pd.DataFrame:
    model = _fit_selected_ranker(train_path, threads)
    tabular_dtypes = tabular_feature_dtypes()
    candidates = load_unlabeled_days(test_path, SUBMISSION_TEST_DAYS, tabular_dtypes | TEXT_DTYPES)
    keys = candidates[CANDIDATE_KEYS]
    if keys.isna().any().any() or keys.eq("").any().any():
        raise ValueError("test search_id and item_id must be present")
    if keys.duplicated().any():
        raise ValueError("test search_id, item_id pairs must be unique")

    candidates, features = prepare_features(
        candidates, list(tabular_dtypes), text=SELECTED_TEXT_FEATURE
    )
    if features != model.feature_names_:
        raise ValueError("test features do not match the trained model")
    print(
        f"Test days: {', '.join(map(str, SUBMISSION_TEST_DAYS))}; "
        f"{len(keys)} candidates; {keys['search_id'].nunique()} searches",
        flush=True,
    )
    pool = prediction_pool(candidates, features, threads)
    scores = model.predict(pool, thread_count=threads)
    if scores.shape != (len(keys),) or not np.isfinite(scores).all():
        raise ValueError("expected one finite score per test candidate")
    return keys.assign(score=scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the selected YetiRank and score the test candidates.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/yetirank-test-scores.csv"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    for path in (args.train, args.test):
        if not path.is_file():
            parser.error(f"input file not found: {path}")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Pass a new --output path.")

    try:
        scored = score_test(args.train, args.test, args.threads)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream = args.output.open("x", encoding="utf-8", newline="")
        try:
            with stream:
                scored.to_csv(stream, index=False)
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    except (OSError, ValueError, CatBoostError) as error:
        parser.error(str(error))
    print(f"Saved {len(scored)} test scores to {args.output}")


if __name__ == "__main__":
    main()
