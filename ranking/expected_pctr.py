import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from scipy.special import expit

from ranking.catboost_model import catboost_parameters, prediction_pool
from ranking.ensemble import normalize_within_search
from ranking.features import CATEGORICAL_FEATURES


EXPECTED_PCTR_FEATURES = [
    "expected_pctr",
    "pctr_expected_difference",
    "pctr_expected_ratio",
    "pctr_logit_residual",
    "expected_pctr_percentile",
    "pctr_residual_percentile",
    "pctr_residual_zscore",
    "pctr_expected_rank_delta",
]
_EPSILON = 1e-6
_FOLDS = 2


def pctr_input_features(features: list[str]) -> list[str]:
    """Exclude the observed teacher score and every feature already derived from pctr."""
    return [
        feature for feature in features
        if "pctr" not in feature.casefold() and feature not in {"target", "day", "search_id", "item_id"}
    ]


def logit_pctr(values: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(values, dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("pctr must be finite and between zero and one")
    clipped = np.clip(probabilities, _EPSILON, 1 - _EPSILON)
    return np.log(clipped / (1 - clipped))


def search_folds(search_ids: pd.Series) -> np.ndarray:
    """Assign complete searches deterministically to two cross-fitting folds."""
    if search_ids.isna().any() or search_ids.eq("").any():
        raise ValueError("search_id must be present")
    return (pd.util.hash_pandas_object(search_ids, index=False).to_numpy() % _FOLDS).astype(np.int8)


def expected_pctr_features(candidates: pd.DataFrame, predicted_logits: np.ndarray) -> pd.DataFrame:
    """Express the supplied pctr relative to an auxiliary prediction and its competitors."""
    logits = np.asarray(predicted_logits, dtype=float)
    if logits.shape != (len(candidates),) or not np.isfinite(logits).all():
        raise ValueError("expected one finite predicted logit per candidate")
    actual = candidates["pctr"].to_numpy(dtype=float)
    actual_logits = logit_pctr(actual)
    expected = expit(logits)
    residual = actual - expected
    relative = pd.DataFrame({"actual": actual, "expected": expected, "residual": residual}, index=candidates.index)
    ranks = relative.groupby(candidates["search_id"], sort=False).rank(pct=True)
    return pd.DataFrame({
        "expected_pctr": expected,
        "pctr_expected_difference": residual,
        "pctr_expected_ratio": (actual + _EPSILON) / (expected + _EPSILON),
        "pctr_logit_residual": actual_logits - logits,
        "expected_pctr_percentile": ranks["expected"],
        "pctr_residual_percentile": ranks["residual"],
        "pctr_residual_zscore": normalize_within_search(candidates["search_id"], residual),
        "pctr_expected_rank_delta": ranks["actual"] - ranks["expected"],
    }, index=candidates.index, dtype="float32")


def _prediction_metrics(actual: np.ndarray, predicted_logits: np.ndarray) -> dict:
    error = actual - expit(predicted_logits)
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean()))}


def cross_fit_expected_pctr(
    train: pd.DataFrame, validation: pd.DataFrame, features: list[str], threads: int, task_type: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Predict training pctr out of fold and validation pctr using training folds only."""
    auxiliary_features = pctr_input_features(features)
    train_logits = logit_pctr(train["pctr"].to_numpy())
    folds = search_folds(train["search_id"])
    if len(np.unique(folds)) != _FOLDS:
        raise ValueError("expected two nonempty folds of training searches")
    parameters = catboost_parameters(150, threads, learning_rate=0.1, task_type=task_type)
    validation_pool = prediction_pool(validation, auxiliary_features, threads)
    oof_logits = np.full(len(train), np.nan)
    validation_logits = np.zeros(len(validation))
    fold_summary = []
    for fold in range(_FOLDS):
        holdout = folds == fold
        fitting = ~holdout
        held_rows = train.loc[holdout]
        fit_rows = train.loc[fitting]
        print(f"Expected pctr fold {fold + 1}/{_FOLDS}: train {len(fit_rows)}, OOF {len(held_rows)}", flush=True)
        train_pool = Pool(
            fit_rows[auxiliary_features], label=train_logits[fitting],
            cat_features=CATEGORICAL_FEATURES, thread_count=threads,
        )
        held_pool = prediction_pool(held_rows, auxiliary_features, threads)
        model = CatBoostRegressor(loss_function="RMSE", verbose=25, **parameters).fit(train_pool)
        oof_logits[holdout] = model.predict(held_pool, thread_count=threads)
        validation_logits += model.predict(validation_pool, thread_count=threads) / _FOLDS
        fold_summary.append({
            "fold": fold, "training_candidates": len(fit_rows), "training_searches": fit_rows["search_id"].nunique(),
            "held_candidates": len(held_rows), "held_searches": held_rows["search_id"].nunique(),
        })
        del train_pool, held_pool, model
    train_features = expected_pctr_features(train, oof_logits)
    validation_features = expected_pctr_features(validation, validation_logits)
    metadata = {
        "expected_pctr_parameters": parameters,
        "expected_pctr_input_features": auxiliary_features,
        "expected_pctr_folds": fold_summary,
        "expected_pctr_target": "logit(pctr)",
        "expected_pctr_training_oof": _prediction_metrics(train["pctr"].to_numpy(), oof_logits),
        "expected_pctr_validation": _prediction_metrics(validation["pctr"].to_numpy(), validation_logits),
    }
    print(f"Expected pctr OOF RMSE: {metadata['expected_pctr_training_oof']['rmse']:.6f}", flush=True)
    print(f"Expected pctr validation RMSE: {metadata['expected_pctr_validation']['rmse']:.6f}", flush=True)
    return train_features, validation_features, metadata
