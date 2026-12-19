import argparse
import json
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor

from ranking.catboost_model import (
    DEFAULT_ITERATIONS,
    DEFAULT_LEARNING_RATE,
    YETIRANK_LOSS,
    catboost_parameters,
    prediction_pool,
    training_pool,
)
from ranking.data import CANDIDATE_KEYS, DEVELOPMENT_SPLIT, FINAL_SPLIT, load_labeled_days, split_labeled_days, write_csv
from ranking.features import (
    CATEGORICAL_FEATURES,
    CONTEXT_FEATURES,
    SELECTED_TEXT_FEATURE,
    TEXT_DTYPES,
    TEXT_FEATURES,
    prepare_features,
    tabular_feature_dtypes,
)
from ranking.lexical import LEXICAL_FEATURES, fit_title_statistics, lexical_features
from ranking.metrics import ndcg_at_10_by_search


_LAMBDAMART_LOSS = "LambdaMart:metric=NDCG;top=10;type=Base;denominator=LogPosition"
_TUNING_OVERRIDES = {
    "YetiRank-depth8": {"depth": 8},
    "YetiRank-rate005": {"learning_rate": 0.05},
}
_QUERY_SOFTMAX_TUNING_OVERRIDES = {
    "QuerySoftMax-depth8": {"depth": 8, "learning_rate": 0.05},
    "QuerySoftMax-rate0025": {"depth": 6, "learning_rate": 0.025},
}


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
    checkpoints: tuple[int, ...] = (),
    extended_text: bool = False,
    active_searches_only: bool = False,
    morphology: bool = False,
    semantic: bool = False,
    search_context: bool = False,
    pretrained: bool = False,
    blink: bool = False,
    tune_catboost: bool = False,
    compare_alternatives: bool = False,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    past_impressions: bool = False,
    compare_ensemble: bool = False,
    score_ensemble: bool = False,
    ensemble_scores_output: Path | None = None,
    compare_query_softmax: bool = False,
    model_scores_output: Path | None = None,
    task_type: str = "CPU",
    query_softmax: bool = False,
    without_view_recency: bool = False,
    expected_pctr: bool = False,
    neighbors: bool = False,
    best_checkpoint_scores_output: Path | None = None,
    tune_query_softmax: bool = False,
    pair_logit: bool = False,
    checkpoint_scores_output: Path | None = None,
    yeti_classic: bool = False,
) -> dict:
    ensemble_mode = compare_ensemble or score_ensemble
    paired_feature_mode = ensemble_mode or compare_query_softmax
    if score_ensemble and ensemble_scores_output is None:
        raise ValueError("--score-ensemble requires --ensemble-scores-output")
    if ensemble_scores_output is not None and (not ensemble_mode or ensemble_scores_output.exists()):
        raise ValueError("ensemble scores require an ensemble mode and a new output path")
    if model_scores_output is not None and (not (compare_query_softmax or query_softmax or tune_query_softmax or pair_logit or yeti_classic) or model_scores_output.exists()):
        raise ValueError("model scores require a supported ranker comparison mode and a new output path")
    if best_checkpoint_scores_output is not None:
        if not query_softmax or not checkpoints or best_checkpoint_scores_output.exists():
            raise ValueError("best checkpoint scores require --query-softmax, --checkpoints, and a new output path")
        if model_scores_output is not None and best_checkpoint_scores_output.resolve() == model_scores_output.resolve():
            raise ValueError("best checkpoint and full model scores require distinct paths")
    if checkpoint_scores_output is not None:
        if not (query_softmax or pair_logit) or not checkpoints or checkpoint_scores_output.exists():
            raise ValueError("checkpoint scores require a single QuerySoftMax or PairLogit model, checkpoints, and a new output path")
        if any(path is not None and path.resolve() == checkpoint_scores_output.resolve() for path in (model_scores_output, best_checkpoint_scores_output)):
            raise ValueError("checkpoint scores require a distinct output path")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if checkpoints != tuple(sorted(set(checkpoints))) or any(
        checkpoint < 1 or checkpoint > iterations for checkpoint in checkpoints
    ):
        raise ValueError("checkpoints must be distinct increasing iteration numbers within the training budget")
    if final_check:
        if (
            context is not None or text is not None or without_history or without_view_recency
            or compare_objectives or compare_libraries or checkpoints or extended_text or active_searches_only
            or morphology or semantic or search_context or pretrained or blink or tune_catboost
            or compare_alternatives or past_impressions or paired_feature_mode or query_softmax or expected_pctr or neighbors or tune_query_softmax or pair_logit or yeti_classic
        ):
            raise ValueError("--final-check uses the selected 17-feature YetiRank configuration")
        if iterations != DEFAULT_ITERATIONS or learning_rate != DEFAULT_LEARNING_RATE or task_type != "CPU":
            raise ValueError(f"--final-check uses {DEFAULT_ITERATIONS} iterations, learning rate {DEFAULT_LEARNING_RATE}, and CPU")
        text = SELECTED_TEXT_FEATURE
    if paired_feature_mode:
        if context is not None or text is not None or without_history or without_view_recency or active_searches_only or morphology or semantic or blink or checkpoints or expected_pctr or neighbors:
            raise ValueError("the paired comparison uses the selected 44- and 58-feature configurations")
        search_context = pretrained = past_impressions = True
    if neighbors and not pretrained:
        raise ValueError("--neighbors requires --pretrained")
    if ensemble_mode:
        from ranking.ensemble import ENSEMBLE_WEIGHTS, SELECTED_ENSEMBLE_NAME, blend_scores, normalize_within_search
    if morphology:
        from ranking.morphology import MORPHOLOGY_FEATURES, morphology_features, stem_words

        extended_text = True
    if semantic:
        import gensim
        from ranking.semantic import SEMANTIC_FEATURES, WORD2VEC_PARAMETERS, fit_word_embeddings, semantic_features

        extended_text = True
    if search_context:
        from ranking.search_context import SEARCH_CONTEXT_FEATURES, search_context_features

        extended_text = True
    if past_impressions:
        from ranking.past_impressions import PAST_IMPRESSION_FEATURES, past_impression_features

        extended_text = True
    if pretrained or blink:
        from importlib.metadata import version
        from ranking.pretrained import (
            BLINK_FEATURES, BLINK_MODEL_DIR, BLINK_MODEL_ID, BLINK_REVISION,
            PRETRAINED_FEATURES, PRETRAINED_MODEL_ID, PRETRAINED_REVISION,
            load_pretrained_encoder, pretrained_features,
        )

        extended_text = True
    if extended_text:
        if text is not None and text != SELECTED_TEXT_FEATURE:
            raise ValueError("--extended-text includes both selected text features")
        text = SELECTED_TEXT_FEATURE
    if context is not None and text is not None:
        raise ValueError("choose one context or text feature")
    if sum((compare_objectives, compare_libraries, tune_catboost, compare_alternatives, compare_ensemble, score_ensemble, compare_query_softmax, query_softmax, tune_query_softmax, pair_logit, yeti_classic)) > 1:
        raise ValueError("choose one model comparison mode")
    if tune_catboost and learning_rate != DEFAULT_LEARNING_RATE:
        raise ValueError("--tune-catboost compares predefined learning rates")
    if compare_libraries or compare_alternatives:
        from ranking.lightgbm_model import predict_lightgbm

    feature_dtypes = tabular_feature_dtypes(without_history=without_history, without_view_recency=without_view_recency)
    input_dtypes = feature_dtypes | TEXT_DTYPES if text is not None else feature_dtypes
    train_days, validation_day = FINAL_SPLIT if final_check else DEVELOPMENT_SPLIT
    data = load_labeled_days(path, (*train_days, validation_day), input_dtypes)
    in_training_days = data["day"].isin(train_days)
    past_metadata = {}
    if past_impressions:
        print("Preparing strictly earlier impression statistics", flush=True)
        additional = past_impression_features(data, train_days)
        coverage_columns = [
            "item_past_impressions", "title_past_impressions", "query_item_past_impressions",
            "query_past_searches", "category_location_past_impressions",
        ]
        coverage = additional[coverage_columns].gt(0).groupby(data["day"]).mean()
        past_metadata = {
            "past_impression_history_days": train_days,
            "past_impression_coverage_by_day": {
                str(day): row.to_dict() for day, row in coverage.iterrows()
            },
        }
        data = pd.concat([data, additional], axis=1)
        del additional
    if extended_text:
        statistics = fit_title_statistics(data.loc[in_training_days, "title"])
    if morphology:
        print("Fitting stem document frequencies on training titles", flush=True)
        stem_statistics = fit_title_statistics(data.loc[in_training_days, "title"], tokenize=stem_words)
    semantic_metadata = {}
    if semantic:
        print("Training Word2Vec on training-day query-title pairs", flush=True)
        embeddings = fit_word_embeddings(data.loc[in_training_days, ["query", "title"]])
        semantic_metadata = {
            "gensim_version": gensim.__version__,
            "word2vec_parameters": WORD2VEC_PARAMETERS,
            "word2vec_vocabulary_size": len(embeddings),
        }
        print(f"Word2Vec vocabulary: {len(embeddings)} words", flush=True)
    if active_searches_only:
        positive_searches = data.loc[in_training_days & data["target"].gt(0), "search_id"].unique()
        if not len(positive_searches):
            raise ValueError("no training searches have a positive target")
        data = data.loc[~in_training_days | data["search_id"].isin(positive_searches)].copy()
        print(f"Training on {len(positive_searches)} searches with positive targets", flush=True)
    if extended_text:
        print("Preparing extended text features", flush=True)
        additional = lexical_features(data, statistics)
        data = pd.concat([data, additional], axis=1)
        del additional
    if semantic:
        print("Preparing semantic text features", flush=True)
        additional = semantic_features(data, embeddings, statistics)
        data = pd.concat([data, additional], axis=1)
        del embeddings, additional
    pretrained_metadata = {}
    neighbor_metadata = {}
    if pretrained:
        print("Loading frozen pretrained multilingual embeddings", flush=True)
        encoder = load_pretrained_encoder()
        print("Preparing pretrained text similarities", flush=True)
        additional = pretrained_features(data, encoder, statistics)
        data = pd.concat([data, additional], axis=1)
        del additional
        if neighbors:
            from ranking.neighbors import NEIGHBOR_FEATURES, NEIGHBOR_PARAMETERS, neighbor_features

            print("Preparing similar-candidate features within each search", flush=True)
            additional = neighbor_features(data, encoder)
            coverage = additional["neighbor_count"].gt(0).groupby(data["day"]).mean()
            neighbor_metadata = {
                "neighbor_parameters": NEIGHBOR_PARAMETERS,
                "neighbor_coverage_by_day": {str(day): float(value) for day, value in coverage.items()},
            }
            data = pd.concat([data, additional], axis=1)
            del additional
        del encoder
        pretrained_metadata = {
            "pretrained_model": PRETRAINED_MODEL_ID,
            "pretrained_revision": PRETRAINED_REVISION,
            "model2vec_version": version("model2vec"),
        }
    if blink:
        print("Loading frozen Blink multilingual embeddings", flush=True)
        encoder = load_pretrained_encoder(BLINK_MODEL_ID, BLINK_REVISION, BLINK_MODEL_DIR)
        print("Preparing Blink text similarities", flush=True)
        additional = pretrained_features(data, encoder, statistics)
        additional.columns = BLINK_FEATURES
        data = pd.concat([data, additional], axis=1)
        del additional, encoder
        pretrained_metadata.update({
            "blink_model": BLINK_MODEL_ID,
            "blink_revision": BLINK_REVISION,
            "model2vec_version": version("model2vec"),
        })
    if extended_text:
        del statistics
    if morphology:
        print("Preparing morphology and fuzzy text features", flush=True)
        additional = morphology_features(data, stem_statistics)
        data = pd.concat([data, additional], axis=1)
        del additional, stem_statistics
    data, features = prepare_features(data, list(feature_dtypes), context=context, text=text)
    if extended_text:
        features.extend(LEXICAL_FEATURES)
    if morphology:
        features.extend(MORPHOLOGY_FEATURES)
    if semantic:
        features.extend(SEMANTIC_FEATURES)
    if search_context:
        print("Preparing relative search context features", flush=True)
        additional = search_context_features(data)
        data = pd.concat([data, additional], axis=1)
        features.extend(SEARCH_CONTEXT_FEATURES)
        del additional
    if pretrained:
        features.extend(PRETRAINED_FEATURES)
    if blink:
        features.extend(BLINK_FEATURES)
    if past_impressions:
        features.extend(PAST_IMPRESSION_FEATURES)
    if neighbors:
        features.extend(NEIGHBOR_FEATURES)
    train, validation = split_labeled_days(data, train_days, validation_day)
    del data
    expected_pctr_metadata = {}
    if expected_pctr:
        from ranking.expected_pctr import EXPECTED_PCTR_FEATURES, cross_fit_expected_pctr

        print("Cross-fitting auxiliary expected pctr on training searches", flush=True)
        train_additional, validation_additional, expected_pctr_metadata = cross_fit_expected_pctr(
            train, validation, features, threads, task_type,
        )
        train = pd.concat([train, train_additional], axis=1)
        validation = pd.concat([validation, validation_additional], axis=1)
        features.extend(EXPECTED_PCTR_FEATURES)
        del train_additional, validation_additional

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

    model_features = features
    if paired_feature_mode:
        model_features = [feature for feature in features if feature not in PAST_IMPRESSION_FEATURES]
    train_pool = training_pool(train, model_features, threads)
    validation_pool = prediction_pool(validation, model_features, threads)
    params = catboost_parameters(iterations, threads, learning_rate=learning_rate, task_type=task_type)
    results = {"pctr": {"ndcg_at_10": baseline_score, "delta_vs_pctr": 0.0}}
    parameter_overrides = _TUNING_OVERRIDES if tune_catboost else {}
    if compare_objectives:
        models = [
            ("YetiRank", CatBoostRanker, YETIRANK_LOSS),
            ("LambdaMart", CatBoostRanker, _LAMBDAMART_LOSS),
        ]
    elif compare_libraries or final_check:
        models = [("YetiRank", CatBoostRanker, YETIRANK_LOSS)]
    elif tune_catboost:
        models = [(name, CatBoostRanker, YETIRANK_LOSS) for name in parameter_overrides]
    elif tune_query_softmax:
        parameter_overrides = _QUERY_SOFTMAX_TUNING_OVERRIDES
        models = [(name, CatBoostRanker, "QuerySoftMax") for name in parameter_overrides]
    elif compare_alternatives:
        models = [
            ("CatBoostRegressor", CatBoostRegressor, "RMSE"),
            ("LambdaMart", CatBoostRanker, _LAMBDAMART_LOSS),
        ]
    elif ensemble_mode:
        models = [
            ("YetiRank44", CatBoostRanker, YETIRANK_LOSS),
            ("YetiRank58", CatBoostRanker, YETIRANK_LOSS),
        ]
        if compare_ensemble:
            models.insert(1, ("CatBoostRegressor44", CatBoostRegressor, "RMSE"))
            parameter_overrides = {
                "CatBoostRegressor44": {"iterations": DEFAULT_ITERATIONS, "learning_rate": DEFAULT_LEARNING_RATE},
            }
    elif compare_query_softmax:
        models = [
            ("QuerySoftMax44", CatBoostRanker, "QuerySoftMax"),
            ("QuerySoftMax58", CatBoostRanker, "QuerySoftMax"),
        ]
    elif query_softmax:
        models = [("QuerySoftMax", CatBoostRanker, "QuerySoftMax")]
    elif pair_logit:
        models = [("PairLogit", CatBoostRanker, "PairLogit")]
    elif yeti_classic:
        models = [("YetiRankClassic", CatBoostRanker, "YetiRank:mode=Classic")]
    else:
        models = [("CatBoostRanker", CatBoostRanker, YETIRANK_LOSS)]
        if context is None and text is None:
            models.insert(0, ("CatBoostRegressor", CatBoostRegressor, "RMSE"))
    learning_curve = {}
    best_checkpoint_metadata = {}
    member_predictions = {}
    for name, model_class, loss in models:
        if paired_feature_mode and name in ("YetiRank58", "QuerySoftMax58"):
            del train_pool, validation_pool, model
            model_features = features
            train_pool = training_pool(train, model_features, threads)
            validation_pool = prediction_pool(validation, model_features, threads)
        print(f"Training {name} with {loss}", flush=True)
        model_params = params | parameter_overrides.get(name, {})
        if tune_catboost or tune_query_softmax:
            print(f"Depth: {model_params['depth']}; learning rate: {model_params['learning_rate']}", flush=True)
        model = model_class(loss_function=loss, verbose=25, **model_params)
        model.fit(train_pool)
        scores = model.predict(validation_pool, thread_count=threads)
        results[name] = {
            "loss_function": loss,
            **({"parameters": model_params} if tune_catboost or tune_query_softmax or paired_feature_mode else {}),
            **({"features": model_features} if paired_feature_mode else {}),
            **_evaluate_predictions(name, candidates, scores, baseline),
        }
        if ensemble_mode or model_scores_output is not None:
            member_predictions[name] = scores
        if checkpoints:
            curve = {}
            full_scores = scores
            checkpoint_predictions = {}
            for checkpoint in checkpoints:
                if checkpoint == iterations:
                    scores = full_scores
                    curve[str(checkpoint)] = {
                        "ndcg_at_10": results[name]["ndcg_at_10"],
                        "delta_vs_pctr": results[name]["delta_vs_pctr"],
                    }
                else:
                    scores = model.predict(validation_pool, ntree_end=checkpoint, thread_count=threads)
                    curve[str(checkpoint)] = _evaluate_predictions(
                        f"{name} @ {checkpoint}", candidates, scores, baseline
                    )
                if checkpoint_scores_output is not None:
                    checkpoint_predictions[f"{name}-{checkpoint}"] = scores
            learning_curve[name] = curve
            if checkpoint_scores_output is not None:
                write_csv(candidates[CANDIDATE_KEYS].assign(**checkpoint_predictions), checkpoint_scores_output)
                print(f"Saved checkpoint scores to {checkpoint_scores_output}", flush=True)
            if best_checkpoint_scores_output is not None:
                best = max(checkpoints, key=lambda count: curve[str(count)]["ndcg_at_10"])
                best_scores = model.predict(validation_pool, ntree_end=best, thread_count=threads)
                write_csv(candidates[CANDIDATE_KEYS].assign(**{name: best_scores}), best_checkpoint_scores_output)
                best_checkpoint_metadata = {
                    "best_checkpoint": best,
                    "best_checkpoint_ndcg_at_10": curve[str(best)]["ndcg_at_10"],
                    "best_checkpoint_scores_output": str(best_checkpoint_scores_output),
                }

    ensemble_metadata = {}
    if model_scores_output is not None:
        write_csv(candidates[CANDIDATE_KEYS].assign(**member_predictions), model_scores_output)
        print(f"Saved model scores to {model_scores_output}", flush=True)
    if ensemble_mode:
        normalized = {
            name: normalize_within_search(candidates["search_id"], scores)
            for name, scores in member_predictions.items()
        }
        best_member = max(member_predictions, key=lambda name: results[name]["ndcg_at_10"])
        best_member_score = results[best_member]["ndcg_at_10"]
        weight_grid = ENSEMBLE_WEIGHTS if compare_ensemble else {SELECTED_ENSEMBLE_NAME: ENSEMBLE_WEIGHTS[SELECTED_ENSEMBLE_NAME]}
        for name, weights in weight_grid.items():
            scores = blend_scores(normalized, weights)
            evaluation = _evaluate_predictions(name, candidates, scores, baseline)
            results[name] = {
                "weights": weights, **evaluation,
                "delta_vs_best_member": evaluation["ndcg_at_10"] - best_member_score,
            }
        best_blend = max(weight_grid, key=lambda name: results[name]["ndcg_at_10"])
        ensemble_metadata = {
            "ensemble_normalization": "within_search_zscore_ddof_0",
            "best_member": best_member,
            "best_ensemble": best_blend,
        }
        print(f"Best ensemble: {best_blend}", flush=True)
        if ensemble_scores_output is not None:
            scores = blend_scores(normalized, weight_grid[best_blend])
            write_csv(candidates[CANDIDATE_KEYS].assign(score=scores), ensemble_scores_output)
            ensemble_metadata["ensemble_scores_output"] = str(ensemble_scores_output)
            print(f"Saved ensemble scores to {ensemble_scores_output}", flush=True)

    if compare_objectives:
        delta = results["LambdaMart"]["ndcg_at_10"] - results["YetiRank"]["ndcg_at_10"]
        results["LambdaMart"]["delta_vs_yetirank"] = delta
        print(f"LambdaMart vs YetiRank: {delta:+.8f}", flush=True)

    library_metadata = {}
    if compare_libraries or compare_alternatives:
        del train_pool, validation_pool, model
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
            train, validation, features, CATEGORICAL_FEATURES, lightgbm_params, iterations
        )
        lightgbm_result = _evaluate_predictions("LightGBM", candidates, scores, baseline)
        results["LightGBM"] = {
            "loss_function": lightgbm_params["objective"],
            **lightgbm_result,
        }
        if compare_libraries:
            delta = lightgbm_result["ndcg_at_10"] - results["YetiRank"]["ndcg_at_10"]
            results["LightGBM"]["delta_vs_yetirank"] = delta
            print(f"LightGBM vs YetiRank: {delta:+.8f}", flush=True)
        library_metadata = {
            "lightgbm_version": version,
            "lightgbm_parameters": {"num_boost_round": iterations, **lightgbm_params},
        }

    return {
        "metric": "Stepik NDCG@10",
        "input": str(path),
        "catboost_version": catboost.__version__,
        "pandas_version": pd.__version__,
        "training": {
            "days": train_days,
            "candidates": len(train),
            "searches": train["search_id"].nunique(),
            **({"active_searches_only": True} if active_searches_only else {}),
        },
        "validation": {
            "day": validation_day,
            "candidates": len(validation),
            "searches": validation["search_id"].nunique(),
            "evaluated_searches": len(baseline),
        },
        "features": features,
        "categorical_features": CATEGORICAL_FEATURES,
        "common_parameters": params,
        **({"learning_curve": learning_curve} if checkpoints else {}),
        **best_checkpoint_metadata,
        **({"checkpoint_scores_output": str(checkpoint_scores_output)} if checkpoint_scores_output is not None else {}),
        **library_metadata,
        **semantic_metadata,
        **pretrained_metadata,
        **past_metadata,
        **expected_pctr_metadata,
        **neighbor_metadata,
        **ensemble_metadata,
        **({"model_scores_output": str(model_scores_output)} if model_scores_output is not None else {}),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local ranking experiments or the final holdout check.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--task-type", choices=("CPU", "GPU"), default="CPU", help="CatBoost training device")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--checkpoints", type=int, nargs="+", default=[], help="evaluate intermediate CatBoost tree counts"
    )
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument("--context", choices=CONTEXT_FEATURES, help="add one context feature")
    feature_group.add_argument("--text", choices=TEXT_FEATURES, help="select a text experiment")
    feature_group.add_argument("--extended-text", action="store_true", help="add BM25 and lexical matching features")
    feature_group.add_argument("--morphology", action="store_true", help="add extended text, stems, TF-IDF and fuzzy matching")
    feature_group.add_argument("--semantic", action="store_true", help="add extended text and learned Word2Vec similarities")
    feature_group.add_argument("--pretrained", action="store_true", help="add extended text and frozen multilingual embeddings")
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
    comparison_group.add_argument(
        "--tune-catboost", action="store_true", help="compare depth 8 and learning rate 0.05 on the same features"
    )
    comparison_group.add_argument(
        "--compare-alternatives", action="store_true", help="train CatBoostRegressor, LambdaMart and LightGBM on the same features"
    )
    comparison_group.add_argument(
        "--compare-ensemble", action="store_true", help="compare weighted blends of the selected 44- and 58-feature models"
    )
    comparison_group.add_argument(
        "--score-ensemble", action="store_true", help="score validation with the fixed equal-weight two-ranker blend"
    )
    comparison_group.add_argument(
        "--compare-query-softmax", action="store_true", help="compare QuerySoftMax on 44 and 58 features"
    )
    comparison_group.add_argument("--query-softmax", action="store_true", help="train QuerySoftMax on the selected features")
    comparison_group.add_argument("--tune-query-softmax", action="store_true", help="compare QuerySoftMax depth 8 at rate 0.05 and depth 6 at rate 0.025")
    comparison_group.add_argument("--pair-logit", action="store_true", help="train PairLogit on the selected features")
    comparison_group.add_argument("--yeti-classic", action="store_true", help="train classic YetiRank on the selected features")
    parser.add_argument("--without-history", action="store_true", help="exclude all viewing history features")
    parser.add_argument("--without-view-recency", action="store_true", help="exclude the two hours-since-view fields")
    parser.add_argument("--active-searches-only", action="store_true", help="train only on searches with at least one action")
    parser.add_argument("--search-context", action="store_true", help="add extended text and relative search context")
    parser.add_argument("--blink", action="store_true", help="add five frozen Blink multilingual embedding similarities")
    parser.add_argument("--past-impressions", action="store_true", help="add statistics from strictly earlier impressions")
    parser.add_argument("--expected-pctr", action="store_true", help="add cross-fitted pctr expectations and residuals")
    parser.add_argument("--neighbors", action="store_true", help="compare candidates to similar titles in the same search")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ensemble-scores-output", type=Path, help="write one ensemble score per validation candidate")
    parser.add_argument("--model-scores-output", type=Path, help="write validation scores for the selected rankers")
    parser.add_argument("--best-checkpoint-scores-output", type=Path, help="write the highest-NDCG QuerySoftMax checkpoint's validation scores")
    parser.add_argument("--checkpoint-scores-output", type=Path, help="write validation scores for every specified checkpoint of a single ranker")
    args = parser.parse_args()
    if args.iterations < 1 or args.threads < 1:
        parser.error("--iterations and --threads must be positive")
    feature = args.context or args.text
    suffix = f"-{feature}" if feature else ""
    if args.without_history:
        suffix += "-without-history"
    if args.without_view_recency:
        suffix += "-without-view-recency"
    if args.extended_text:
        suffix += "-extended-text"
    if args.morphology:
        suffix += "-morphology"
    if args.semantic:
        suffix += "-semantic"
    if args.pretrained:
        suffix += "-pretrained"
    if args.blink:
        suffix += "-blink"
    if args.search_context:
        suffix += "-search-context"
    if args.past_impressions:
        suffix += "-past-impressions"
    if args.expected_pctr:
        suffix += "-expected-pctr"
    if args.neighbors:
        suffix += "-neighbors"
    if args.active_searches_only:
        suffix += "-active-searches"
    if args.compare_objectives:
        suffix += "-objectives"
    if args.compare_libraries:
        suffix += "-lightgbm"
    if args.tune_catboost:
        suffix += "-tuning"
    if args.compare_alternatives:
        suffix += "-alternatives"
    if args.compare_ensemble:
        suffix += "-ensemble"
    if args.score_ensemble:
        suffix += "-fixed-ensemble"
    if args.compare_query_softmax:
        suffix += "-query-softmax"
    if args.query_softmax:
        suffix += "-query-softmax-single"
    if args.tune_query_softmax:
        suffix += "-query-softmax-tune"
    if args.pair_logit:
        suffix += "-pair-logit"
    if args.yeti_classic:
        suffix += "-yeti-classic"
    if args.checkpoints:
        suffix += f"-curve-{args.iterations}"
    if args.learning_rate != DEFAULT_LEARNING_RATE:
        suffix += f"-rate-{args.learning_rate:g}"
    if args.task_type != "CPU":
        suffix += f"-{args.task_type.lower()}"
    default_output = (
        Path("artifacts/catboost-day4-final-check.json") if args.final_check
        else Path(f"artifacts/catboost-day{DEVELOPMENT_SPLIT[1]}{suffix}.json")
    )
    output = args.output or default_output
    if output.exists():
        parser.error(f"{output} already exists. Pass a new --output path.")
    if args.ensemble_scores_output is not None and args.ensemble_scores_output.resolve() == output.resolve():
        parser.error("ensemble scores and report must use different paths")
    if args.model_scores_output is not None and args.model_scores_output.resolve() == output.resolve():
        parser.error("model scores and report must use different paths")
    if args.best_checkpoint_scores_output is not None and args.best_checkpoint_scores_output.resolve() == output.resolve():
        parser.error("best checkpoint scores and report must use different paths")
    if args.checkpoint_scores_output is not None and args.checkpoint_scores_output.resolve() == output.resolve():
        parser.error("checkpoint scores and report must use different paths")

    try:
        report = compare_models(
            args.train, args.iterations, args.threads, args.context,
            text=args.text, compare_objectives=args.compare_objectives,
            without_history=args.without_history, compare_libraries=args.compare_libraries,
            final_check=args.final_check,
            checkpoints=tuple(args.checkpoints),
            extended_text=args.extended_text,
            active_searches_only=args.active_searches_only,
            morphology=args.morphology,
            semantic=args.semantic,
            search_context=args.search_context,
            pretrained=args.pretrained,
            blink=args.blink,
            tune_catboost=args.tune_catboost,
            compare_alternatives=args.compare_alternatives,
            learning_rate=args.learning_rate,
            past_impressions=args.past_impressions,
            compare_ensemble=args.compare_ensemble,
            score_ensemble=args.score_ensemble,
            ensemble_scores_output=args.ensemble_scores_output,
            compare_query_softmax=args.compare_query_softmax,
            model_scores_output=args.model_scores_output,
            task_type=args.task_type,
            query_softmax=args.query_softmax,
            without_view_recency=args.without_view_recency,
            expected_pctr=args.expected_pctr,
            neighbors=args.neighbors,
            best_checkpoint_scores_output=args.best_checkpoint_scores_output,
            tune_query_softmax=args.tune_query_softmax,
            pair_logit=args.pair_logit,
            checkpoint_scores_output=args.checkpoint_scores_output,
            yeti_classic=args.yeti_classic,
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
