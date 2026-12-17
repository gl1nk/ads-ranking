import argparse
import json
from pathlib import Path

import catboost
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

from ranking.data import load_labeled_days
from ranking.features import (
    pctr_rank,
    price_to_search_median,
    query_title_overlap,
    query_title_trigram_overlap,
)
from ranking.metrics import ndcg_at_10_by_search


_TRAIN_DAYS = (0, 1)
_VALIDATION_DAY = 3
_CATEGORICAL_FEATURES = ["category", "location_id"]
_BASE_FEATURE_DTYPES = {
    "pctr": "float64",
    "price": "float64",
    "item_age_days": "float64",
    "category": "string",
    "location_id": "string",
}
_HISTORY_FEATURE_DTYPES = {
    "user_known": "float64",
    "user_history_present": "float64",
    "user_views_7d": "float64",
    "user_item_views_7d": "float64",
    "user_logcat_views_7d": "float64",
    "user_logcat_view_share_7d": "float64",
    "user_item_hours_since_view": "float64",
    "user_logcat_hours_since_view": "float64",
    "user_logcat_median_view_price_7d": "float64",
    "price_vs_user_logcat_median_7d": "float64",
}
_YETIRANK_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"
_LAMBDAMART_LOSS = "LambdaMart:metric=NDCG;top=10;type=Base;denominator=LogPosition"
_CONTEXT_FEATURES = {
    "pctr_rank": pctr_rank,
    "price_to_search_median": price_to_search_median,
}
_TEXT_FEATURES = {
    "query_title_overlap": query_title_overlap,
    "query_title_trigram_overlap": query_title_trigram_overlap,
}
_TEXT_DTYPES = {"query": "string", "title": "string"}


def compare_models(
    path: Path, iterations: int, threads: int, context: str | None = None,
    *, text: str | None = None, compare_objectives: bool = False,
    without_history: bool = False,
) -> dict:
    if context is not None and text is not None:
        raise ValueError("choose one context or text feature")
    feature_dtypes = _BASE_FEATURE_DTYPES
    if not without_history:
        feature_dtypes = feature_dtypes | _HISTORY_FEATURE_DTYPES
    features = list(feature_dtypes)
    input_dtypes = feature_dtypes | _TEXT_DTYPES if text is not None else feature_dtypes
    data = load_labeled_days(path, (*_TRAIN_DAYS, _VALIDATION_DAY), input_dtypes)
    for column in _CATEGORICAL_FEATURES:
        data[column] = data[column].replace("", "__missing__")
    if context is not None:
        data[context] = _CONTEXT_FEATURES[context](data)
        features.append(context)
    if text is not None:
        text_features = ["query_title_overlap"]
        if text != "query_title_overlap":
            text_features.append(text)
        for feature in text_features:
            data[feature] = _TEXT_FEATURES[feature](data)
        data = data.drop(columns=list(_TEXT_DTYPES))
        features.extend(text_features)

    train = data.loc[data["day"].isin(_TRAIN_DAYS)].sort_values(["search_id", "item_id"])
    validation = data.loc[data["day"].eq(_VALIDATION_DAY)]
    if not train["target"].isin([0, 1, 3]).all():
        raise ValueError("training target must be one of 0, 1, 3")

    candidates = validation[["search_id", "item_id", "target"]]
    baseline = ndcg_at_10_by_search(candidates.assign(score=validation["pctr"]))
    if baseline.empty:
        raise ValueError("no validation searches have a positive target")
    baseline_score = float(baseline.mean())
    print(f"pctr NDCG@10 = {baseline_score:.8f}", flush=True)

    train_pool = Pool(
        train[features],
        label=train["target"],
        group_id=train["search_id"],
        cat_features=_CATEGORICAL_FEATURES,
        thread_count=threads,
    )
    validation_pool = Pool(
        validation[features], cat_features=_CATEGORICAL_FEATURES, thread_count=threads
    )
    params = {
        "iterations": iterations,
        "depth": 6,
        "learning_rate": 0.1,
        "one_hot_max_size": 10,
        "random_seed": 42,
        "thread_count": threads,
        "task_type": "CPU",
        "boosting_type": "Plain",
        "allow_writing_files": False,
    }
    results = {"pctr": {"ndcg_at_10": baseline_score, "delta_vs_pctr": 0.0}}
    if compare_objectives:
        models = [
            ("YetiRank", CatBoostRanker, _YETIRANK_LOSS),
            ("LambdaMart", CatBoostRanker, _LAMBDAMART_LOSS),
        ]
    else:
        models = [("CatBoostRanker", CatBoostRanker, _YETIRANK_LOSS)]
        if context is None and text is None:
            models.insert(0, ("CatBoostRegressor", CatBoostRegressor, "RMSE"))
    for name, model_class, loss in models:
        print(f"Training {name} with {loss}", flush=True)
        model = model_class(loss_function=loss, verbose=25, **params)
        model.fit(train_pool)
        scores = model.predict(validation_pool, thread_count=threads)
        per_search = ndcg_at_10_by_search(candidates.assign(score=scores))
        if not per_search.index.equals(baseline.index):
            raise ValueError(f"{name} and pctr evaluated different searches")
        score = float(per_search.mean())
        results[name] = {
            "loss_function": loss,
            "ndcg_at_10": score,
            "delta_vs_pctr": score - baseline_score,
        }
        print(f"{name} NDCG@10 = {score:.8f} ({score - baseline_score:+.8f} vs pctr)", flush=True)

    if compare_objectives:
        delta = results["LambdaMart"]["ndcg_at_10"] - results["YetiRank"]["ndcg_at_10"]
        results["LambdaMart"]["delta_vs_yetirank"] = delta
        print(f"LambdaMart vs YetiRank: {delta:+.8f}", flush=True)

    return {
        "metric": "Stepik NDCG@10",
        "input": str(path),
        "catboost_version": catboost.__version__,
        "pandas_version": pd.__version__,
        "training": {
            "days": _TRAIN_DAYS,
            "candidates": len(train),
            "searches": train["search_id"].nunique(),
        },
        "validation": {
            "day": _VALIDATION_DAY,
            "candidates": len(validation),
            "searches": validation["search_id"].nunique(),
            "evaluated_searches": len(baseline),
        },
        "features": features,
        "categorical_features": _CATEGORICAL_FEATURES,
        "common_parameters": params,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare CatBoost models on day 3.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--threads", type=int, default=8)
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument("--context", choices=_CONTEXT_FEATURES, help="add one context feature")
    feature_group.add_argument("--text", choices=_TEXT_FEATURES, help="select a text experiment")
    parser.add_argument("--compare-objectives", action="store_true", help="compare YetiRank and LambdaMart")
    parser.add_argument("--without-history", action="store_true", help="exclude all viewing history features")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.threads < 1:
        parser.error("--iterations and --threads must be positive")
    feature = args.context or args.text
    suffix = f"-{feature}" if feature else ""
    if args.without_history:
        suffix += "-without-history"
    if args.compare_objectives:
        suffix += "-objectives"
    output = args.output or Path(f"artifacts/catboost-day3{suffix}.json")
    if output.exists():
        parser.error(f"{output} already exists. Pass a new --output path.")

    try:
        report = compare_models(
            args.train, args.iterations, args.threads, args.context,
            text=args.text, compare_objectives=args.compare_objectives,
            without_history=args.without_history,
        )
        content = json.dumps(report, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(content + "\n")
    except (OSError, ValueError, catboost.CatBoostError) as error:
        parser.error(str(error))
    print(f"Saved metrics to {output}")


if __name__ == "__main__":
    main()
