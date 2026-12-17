import argparse
import json
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

from ranking.data import DEVELOPMENT_SPLIT, FINAL_SPLIT, load_labeled_days, split_labeled_days
from ranking.features import (
    pctr_rank,
    price_to_search_median,
    query_title_overlap,
    query_title_trigram_overlap,
)
from ranking.metrics import ndcg_at_10_by_search


_DEFAULT_ITERATIONS = 150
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


def _evaluate_predictions(
    name: str, candidates: pd.DataFrame, scores: np.ndarray, baseline: pd.Series
) -> dict[str, float]:
    per_search = ndcg_at_10_by_search(candidates.assign(score=scores))
    if not per_search.index.equals(baseline.index):
        raise ValueError(f"{name} and pctr evaluated different searches")
    score = float(per_search.mean())
    delta = score - float(baseline.mean())
    print(f"{name} NDCG@10 = {score:.8f} ({delta:+.8f} vs pctr)", flush=True)
    return {"ndcg_at_10": score, "delta_vs_pctr": delta}


def compare_models(
    path: Path, iterations: int, threads: int, context: str | None = None,
    *, text: str | None = None, compare_objectives: bool = False,
    without_history: bool = False, compare_libraries: bool = False, final_check: bool = False,
) -> dict:
    if final_check:
        if (
            context is not None or text is not None or without_history
            or compare_objectives or compare_libraries
        ):
            raise ValueError("--final-check uses the selected 17-feature YetiRank configuration")
        if iterations != _DEFAULT_ITERATIONS:
            raise ValueError(f"--final-check uses {_DEFAULT_ITERATIONS} iterations")
        text = "query_title_trigram_overlap"
    if context is not None and text is not None:
        raise ValueError("choose one context or text feature")
    if compare_objectives and compare_libraries:
        raise ValueError("choose an objective comparison or a library comparison")
    if compare_libraries:
        from ranking.lightgbm_model import predict_lightgbm

    feature_dtypes = _BASE_FEATURE_DTYPES
    if not without_history:
        feature_dtypes = feature_dtypes | _HISTORY_FEATURE_DTYPES
    features = list(feature_dtypes)
    input_dtypes = feature_dtypes | _TEXT_DTYPES if text is not None else feature_dtypes
    train_days, validation_day = FINAL_SPLIT if final_check else DEVELOPMENT_SPLIT
    data = load_labeled_days(path, (*train_days, validation_day), input_dtypes)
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

    train, validation = split_labeled_days(data, train_days, validation_day)
    if not train["target"].isin([0, 1, 3]).all():
        raise ValueError("training target must be one of 0, 1, 3")

    candidates = validation[["search_id", "item_id", "target"]]
    baseline = ndcg_at_10_by_search(candidates.assign(score=validation["pctr"]))
    if baseline.empty:
        raise ValueError("no validation searches have a positive target")
    baseline_score = float(baseline.mean())
    if final_check:
        days = ", ".join(map(str, train_days))
        print(f"Training days: {days} ({len(train)} candidates)", flush=True)
        print(
            f"Validation day: {validation_day} "
            f"({len(validation)} candidates, {len(baseline)} evaluated searches)",
            flush=True,
        )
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
    elif compare_libraries or final_check:
        models = [("YetiRank", CatBoostRanker, _YETIRANK_LOSS)]
    else:
        models = [("CatBoostRanker", CatBoostRanker, _YETIRANK_LOSS)]
        if context is None and text is None:
            models.insert(0, ("CatBoostRegressor", CatBoostRegressor, "RMSE"))
    for name, model_class, loss in models:
        print(f"Training {name} with {loss}", flush=True)
        model = model_class(loss_function=loss, verbose=25, **params)
        model.fit(train_pool)
        scores = model.predict(validation_pool, thread_count=threads)
        results[name] = {
            "loss_function": loss,
            **_evaluate_predictions(name, candidates, scores, baseline),
        }

    if compare_objectives:
        delta = results["LambdaMart"]["ndcg_at_10"] - results["YetiRank"]["ndcg_at_10"]
        results["LambdaMart"]["delta_vs_yetirank"] = delta
        print(f"LambdaMart vs YetiRank: {delta:+.8f}", flush=True)

    library_metadata = {}
    if compare_libraries:
        lightgbm_params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "label_gain": [0, 1, 2, 3],
            "lambdarank_truncation_level": 10,
            "max_depth": params["depth"],
            "num_leaves": 2 ** params["depth"],
            "learning_rate": params["learning_rate"],
            "seed": params["random_seed"],
            "num_threads": threads,
            "device_type": "cpu",
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }
        print("Training LightGBM with lambdarank", flush=True)
        scores, version = predict_lightgbm(
            train, validation, features, _CATEGORICAL_FEATURES, lightgbm_params, iterations
        )
        lightgbm_result = _evaluate_predictions("LightGBM", candidates, scores, baseline)
        delta = lightgbm_result["ndcg_at_10"] - results["YetiRank"]["ndcg_at_10"]
        results["LightGBM"] = {
            "loss_function": lightgbm_params["objective"],
            **lightgbm_result,
            "delta_vs_yetirank": delta,
        }
        library_metadata = {
            "lightgbm_version": version,
            "lightgbm_parameters": {"num_boost_round": iterations, **lightgbm_params},
        }
        print(f"LightGBM vs YetiRank: {delta:+.8f}", flush=True)

    return {
        "metric": "Stepik NDCG@10",
        "input": str(path),
        "catboost_version": catboost.__version__,
        "pandas_version": pd.__version__,
        "training": {
            "days": train_days,
            "candidates": len(train),
            "searches": train["search_id"].nunique(),
        },
        "validation": {
            "day": validation_day,
            "candidates": len(validation),
            "searches": validation["search_id"].nunique(),
            "evaluated_searches": len(baseline),
        },
        "features": features,
        "categorical_features": _CATEGORICAL_FEATURES,
        "common_parameters": params,
        **library_metadata,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local ranking experiments or the final holdout check.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--iterations", type=int, default=_DEFAULT_ITERATIONS)
    parser.add_argument("--threads", type=int, default=8)
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument("--context", choices=_CONTEXT_FEATURES, help="add one context feature")
    feature_group.add_argument("--text", choices=_TEXT_FEATURES, help="select a text experiment")
    comparison_group = parser.add_mutually_exclusive_group()
    comparison_group.add_argument(
        "--compare-objectives", action="store_true", help="compare YetiRank and LambdaMart"
    )
    comparison_group.add_argument(
        "--compare-libraries", action="store_true", help="compare CatBoost YetiRank and LightGBM"
    )
    comparison_group.add_argument(
        "--final-check", action="store_true", help="evaluate the selected YetiRank on day 4"
    )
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
    if args.compare_libraries:
        suffix += "-lightgbm"
    default_output = (
        Path("artifacts/catboost-day4-final-check.json") if args.final_check
        else Path(f"artifacts/catboost-day{DEVELOPMENT_SPLIT[1]}{suffix}.json")
    )
    output = args.output or default_output
    if output.exists():
        parser.error(f"{output} already exists. Pass a new --output path.")

    try:
        report = compare_models(
            args.train, args.iterations, args.threads, args.context,
            text=args.text, compare_objectives=args.compare_objectives,
            without_history=args.without_history, compare_libraries=args.compare_libraries,
            final_check=args.final_check,
        )
        content = json.dumps(report, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(content + "\n")
    except (ImportError, OSError, ValueError, catboost.CatBoostError) as error:
        parser.error(str(error))
    print(f"Saved metrics to {output}")


if __name__ == "__main__":
    main()
