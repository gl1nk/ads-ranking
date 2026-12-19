import math

import numpy as np
import pandas as pd


ENSEMBLE_WEIGHTS = {
    "yeti44_75_yeti58_25": {"YetiRank44": 0.75, "YetiRank58": 0.25},
    "yeti44_50_yeti58_50": {"YetiRank44": 0.50, "YetiRank58": 0.50},
    "yeti44_25_yeti58_75": {"YetiRank44": 0.25, "YetiRank58": 0.75},
    "yeti44_75_reg44_25": {"YetiRank44": 0.75, "CatBoostRegressor44": 0.25},
    "yeti44_50_reg44_50": {"YetiRank44": 0.50, "CatBoostRegressor44": 0.50},
    "yeti44_25_reg44_75": {"YetiRank44": 0.25, "CatBoostRegressor44": 0.75},
    "yeti44_50_yeti58_25_reg44_25": {"YetiRank44": 0.50, "YetiRank58": 0.25, "CatBoostRegressor44": 0.25},
    "yeti44_25_yeti58_50_reg44_25": {"YetiRank44": 0.25, "YetiRank58": 0.50, "CatBoostRegressor44": 0.25},
    "yeti44_25_yeti58_25_reg44_50": {"YetiRank44": 0.25, "YetiRank58": 0.25, "CatBoostRegressor44": 0.50},
    "equal_three": {"YetiRank44": 1 / 3, "YetiRank58": 1 / 3, "CatBoostRegressor44": 1 / 3},
}
SELECTED_ENSEMBLE_NAME = "yeti44_50_yeti58_50"


def normalize_within_search(search_ids: pd.Series, scores: np.ndarray) -> np.ndarray:
    """Use population z-scores within each complete search, preserving row order."""
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(search_ids),) or not np.isfinite(values).all():
        raise ValueError("expected one finite score per candidate")
    if search_ids.isna().any() or search_ids.eq("").any():
        raise ValueError("search_id must be present")
    groups = pd.Series(values).groupby(search_ids.to_numpy(), sort=False)
    mean = groups.transform("mean").to_numpy()
    std = groups.transform("std", ddof=0).to_numpy()
    return np.divide(values - mean, std, out=np.zeros_like(values), where=std > 0)


def blend_scores(normalized: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Combine normalized predictions using positive weights that sum to one."""
    if not weights or not all(math.isfinite(weight) and weight > 0 for weight in weights.values()):
        raise ValueError("ensemble weights must be finite and positive")
    if not math.isclose(math.fsum(weights.values()), 1.0):
        raise ValueError("ensemble weights must sum to one")
    if not set(weights).issubset(normalized):
        raise ValueError("each weighted model must have predictions")
    shapes = {normalized[name].shape for name in weights}
    if len(shapes) != 1:
        raise ValueError("ensemble predictions must have matching shapes")
    return np.sum([weight * normalized[name] for name, weight in weights.items()], axis=0)
