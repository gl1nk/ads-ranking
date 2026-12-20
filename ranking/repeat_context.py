"""Features of current and strictly earlier impressions of the same item."""

import numpy as np
import pandas as pd


CURRENT_FEATURES = [
    "pctr_corrected", "pctr_corrected_percentile", "pctr_corrected_zscore",
    "search_pctr_std", "search_pctr_mean", "search_pctr_range", "search_pctr_corrected_std",
    "pctr_centered", "pctr_corrected_centered", "pctr_text_correlation", "pctr_text_residual",
    "pctr_bm25_correlation", "pctr_bm25_residual", "pctr_corrected_text_residual",
]
REPEAT_FEATURES = [
    "repeat_prior_count", "repeat_min_gap_minutes", "repeat_max_gap_minutes",
    "repeat_prev_pctr", "repeat_prev_pctr_delta", "repeat_prev_pctr_zscore", "repeat_prev_zscore_delta",
    "repeat_prev_percentile_delta", "repeat_prev_corrected_delta", "repeat_prev_corrected_z_delta",
    "repeat_prev_mean_delta", "repeat_prev_std_delta", "repeat_prev_text_delta", "repeat_prev_price_delta",
    "repeat_prior_mean_pctr", "repeat_prior_min_pctr", "repeat_prior_max_pctr",
    "repeat_prior_mean_corrected", "repeat_prior_mean_z_delta", "repeat_prior_max_z_delta",
    "repeat_best_overlap", "repeat_best_overlap_share", "repeat_best_gap_minutes",
    "repeat_best_pctr_delta", "repeat_best_corrected_delta", "repeat_best_z_delta",
    "repeat_best_relative_pctr_delta", "repeat_best_relative_corrected_delta", "repeat_best_relative_z_delta",
    "repeat_best_shared_gap_spread", "repeat_best_shared_pctr_spread", "repeat_prev_overlap",
    "repeat_prev_relative_pctr_delta", "repeat_prev_relative_corrected_delta",
    "repeat_search_share", "repeat_search_max_overlap",
]
ADVANCED_REPEAT_FEATURES = [
    "repeat_best_median_p_delta", "repeat_best_median_c_delta", "repeat_best_slope_p_delta",
    "repeat_best_slope_c_delta", "repeat_best_slope_p", "repeat_best_slope_c",
    "repeat_prev_median_p_delta", "repeat_prev_median_c_delta", "repeat_prev_slope_c_delta",
    "repeat_reliable_count", "repeat_reliable_max_relative", "repeat_reliable_min_relative",
    "repeat_reliable_max_median", "repeat_reliable_min_median", "repeat_reliable_max_slope",
    "repeat_reliable_min_slope", "repeat_reliable_max_raw", "repeat_reliable_min_raw",
]


def correct_pctr(values: pd.Series) -> pd.Series:
    """Reflect the observed locally decreasing pCTR interval."""
    return values.where(~values.between(0.23, 0.28, inclusive="left"), 0.51 - values)


def current_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Relative score calibration and query-specific relation to lexical relevance."""
    scores = pd.DataFrame({"p": frame["pctr"], "c": correct_pctr(frame["pctr"])}, index=frame.index)
    search = frame["search_id"]
    group = scores.groupby(search, sort=False)
    mean = group.transform("mean")
    centered = scores - mean
    std = group.transform("std", ddof=0)
    result = pd.DataFrame({
        "pctr_corrected": scores["c"],
        "pctr_corrected_percentile": group["c"].rank(pct=True),
        "pctr_corrected_zscore": centered["c"] / std["c"].where(std["c"] > 0),
        "search_pctr_std": std["p"], "search_pctr_mean": mean["p"],
        "search_pctr_range": group["p"].transform("max") - group["p"].transform("min"),
        "search_pctr_corrected_std": std["c"], "pctr_centered": centered["p"],
        "pctr_corrected_centered": centered["c"],
    }, index=frame.index)
    for name, feature in (("text", "query_title_pretrained_cosine"), ("bm25", "query_title_bm25")):
        x = frame[feature].fillna(0)
        dx = x - x.groupby(search, sort=False).transform("mean")
        variance = dx ** 2
        variance = variance.groupby(search, sort=False).transform("mean")
        covariance = (dx * centered["p"]).groupby(search, sort=False).transform("mean")
        result[f"pctr_{name}_correlation"] = covariance / (np.sqrt(variance) * std["p"]).replace(0, np.nan)
        result[f"pctr_{name}_residual"] = centered["p"] - dx * (covariance / variance.where(variance > 0)).fillna(0)
        if name == "text":
            corrected_covariance = (dx * centered["c"]).groupby(search, sort=False).transform("mean")
            result["pctr_corrected_text_residual"] = centered["c"] - dx * (corrected_covariance / variance.where(variance > 0)).fillna(0)
    return result[CURRENT_FEATURES].astype("float32")


def repeat_context(frame: pd.DataFrame, current: pd.DataFrame, shards: int = 1, seed: int = 42,
                   advanced: bool = False) -> pd.DataFrame:
    """Use same-day pairs only when the earlier age is strictly smaller.

    Sharding by complete search simulates less dense impression logs. All
    equal-age impressions are excluded as possible predecessors of each other.
    No action labels or user identifiers are used.
    """
    if shards < 1:
        raise ValueError("shards must be positive")
    if not frame["day"].nunique() == 1:
        raise ValueError("repeat context requires a single day")
    search, _ = pd.factorize(frame["search_id"], sort=True)
    item, _ = pd.factorize(frame["item_id"], sort=False)
    hashes = pd.util.hash_pandas_object(frame["search_id"], index=False).to_numpy(np.uint64)
    shard = (hashes ^ np.uint64(seed * 0x9E3779B1)) % np.uint64(shards)
    rows = pd.DataFrame({
        "row": np.arange(len(frame)), "search": search, "item": item, "shard": shard,
        "age": frame["item_age_days"].to_numpy(float), "p": frame["pctr"].to_numpy(float),
        "z": frame["pctr_zscore"].to_numpy(float), "rank": frame["pctr_percentile"].to_numpy(float),
        "c": current["pctr_corrected"].to_numpy(float), "cz": current["pctr_corrected_zscore"].to_numpy(float),
        "mean": current["search_pctr_mean"].to_numpy(float), "std": current["search_pctr_std"].to_numpy(float),
        "text": frame["query_title_pretrained_cosine"].to_numpy(float),
        "price": np.log1p(frame["price"].clip(lower=0).to_numpy(float)),
    })
    repeated = rows.loc[rows.duplicated(["item", "shard"], keep=False)]
    pairs = repeated.merge(repeated, on=["item", "shard"], suffixes=("", "_prev"), sort=False)
    pairs = pairs.loc[pairs["age"].gt(pairs["age_prev"]) & pairs["search"].ne(pairs["search_prev"])].copy()
    feature_names = REPEAT_FEATURES + (ADVANCED_REPEAT_FEATURES if advanced else [])
    result = pd.DataFrame(np.nan, index=np.arange(len(frame)), columns=feature_names, dtype="float32")
    result["repeat_prior_count"] = 0.0
    if len(pairs):
        pairs["gap"] = (pairs["age"] - pairs["age_prev"]) * 1440
        for field in ("p", "z", "rank", "c", "cz", "mean", "std", "text", "price"):
            pairs[f"d_{field}"] = pairs[field] - pairs[f"{field}_prev"]
        by_row = pairs.groupby("row", sort=False)
        aggregate = by_row.agg(
            repeat_prior_count=("gap", "size"), repeat_min_gap_minutes=("gap", "min"),
            repeat_max_gap_minutes=("gap", "max"), repeat_prior_mean_pctr=("p_prev", "mean"),
            repeat_prior_min_pctr=("p_prev", "min"), repeat_prior_max_pctr=("p_prev", "max"),
            repeat_prior_mean_corrected=("c_prev", "mean"), repeat_prior_mean_z_delta=("d_z", "mean"),
            repeat_prior_max_z_delta=("d_z", "max"),
        )
        result.loc[aggregate.index, aggregate.columns] = aggregate.astype("float32")
        # Compare changes among all items shared by the same two searches.
        related = pairs.groupby(["search", "search_prev"], sort=False)
        pairs["overlap"] = related["row"].transform("size")
        pairs["gap_spread"] = related["gap"].transform("max") - related["gap"].transform("min")
        pairs["p_spread"] = related["d_p"].transform("std", ddof=0)
        for field in ("p", "c", "z"):
            change = pairs[f"d_{field}"]
            total = related[f"d_{field}"].transform("sum")
            count = related[f"d_{field}"].transform("count")
            pairs[f"relative_{field}"] = change - (total - change) / (count - 1).where(count > 1)
        if advanced:
            pair_keys = [pairs["search"], pairs["search_prev"]]
            for field in ("p", "c"):
                x, y = pairs[field], pairs[f"{field}_prev"]
                counts = pairs["overlap"] - 1
                sum_x = x.groupby(pair_keys, sort=False).transform("sum") - x
                sum_y = y.groupby(pair_keys, sort=False).transform("sum") - y
                mean_x = sum_x / counts.where(counts > 0)
                mean_y = sum_y / counts.where(counts > 0)
                xx, xy = x * x, x * y
                variance = xx.groupby(pair_keys, sort=False).transform("sum") - xx - sum_x * mean_x
                covariance = xy.groupby(pair_keys, sort=False).transform("sum") - xy - sum_x * mean_y
                slope = (covariance / variance.where(variance > 1e-8)).clip(0.25, 4).fillna(1)
                pairs[f"slope_{field}"] = slope
                pairs[f"slope_delta_{field}"] = mean_y + slope * (x - mean_x) - y
                pairs[f"median_delta_{field}"] = pairs[f"d_{field}"] - related[f"d_{field}"].transform("median")
            reliable = pairs.loc[pairs["overlap"].ge(2) & pairs["gap"].le(120) & pairs["gap_spread"].le(0.5)]
            aggregate_reliable = reliable.groupby("row", sort=False).agg(
                repeat_reliable_count=("gap", "size"),
                repeat_reliable_max_relative=("relative_c", "max"), repeat_reliable_min_relative=("relative_c", "min"),
                repeat_reliable_max_median=("median_delta_c", "max"), repeat_reliable_min_median=("median_delta_c", "min"),
                repeat_reliable_max_slope=("slope_delta_c", "max"), repeat_reliable_min_slope=("slope_delta_c", "min"),
                repeat_reliable_max_raw=("relative_p", "max"), repeat_reliable_min_raw=("relative_p", "min"),
            )
            result.loc[aggregate_reliable.index, aggregate_reliable.columns] = aggregate_reliable.astype("float32")
        previous = pairs.sort_values(["row", "gap", "overlap", "search_prev"], ascending=[True, True, False, True]).drop_duplicates("row").set_index("row")
        best = pairs.sort_values(["row", "overlap", "gap", "search_prev"], ascending=[True, False, True, True]).drop_duplicates("row").set_index("row")
        previous_columns = {
            "p_prev": "repeat_prev_pctr", "d_p": "repeat_prev_pctr_delta", "z_prev": "repeat_prev_pctr_zscore",
            "d_z": "repeat_prev_zscore_delta", "d_rank": "repeat_prev_percentile_delta",
            "d_c": "repeat_prev_corrected_delta", "d_cz": "repeat_prev_corrected_z_delta",
            "d_mean": "repeat_prev_mean_delta", "d_std": "repeat_prev_std_delta", "d_text": "repeat_prev_text_delta",
            "d_price": "repeat_prev_price_delta", "overlap": "repeat_prev_overlap",
            "relative_p": "repeat_prev_relative_pctr_delta", "relative_c": "repeat_prev_relative_corrected_delta",
        }
        best_columns = {
            "overlap": "repeat_best_overlap", "gap": "repeat_best_gap_minutes", "d_p": "repeat_best_pctr_delta",
            "d_c": "repeat_best_corrected_delta", "d_z": "repeat_best_z_delta",
            "relative_p": "repeat_best_relative_pctr_delta", "relative_c": "repeat_best_relative_corrected_delta",
            "relative_z": "repeat_best_relative_z_delta", "gap_spread": "repeat_best_shared_gap_spread",
            "p_spread": "repeat_best_shared_pctr_spread",
        }
        if advanced:
            previous_columns |= {"median_delta_p": "repeat_prev_median_p_delta", "median_delta_c": "repeat_prev_median_c_delta",
                                 "slope_delta_c": "repeat_prev_slope_c_delta"}
            best_columns |= {"median_delta_p": "repeat_best_median_p_delta", "median_delta_c": "repeat_best_median_c_delta",
                             "slope_delta_p": "repeat_best_slope_p_delta", "slope_delta_c": "repeat_best_slope_c_delta",
                             "slope_p": "repeat_best_slope_p", "slope_c": "repeat_best_slope_c"}
        for source, columns in ((previous, previous_columns), (best, best_columns)):
            picked = source[list(columns)].rename(columns=columns)
            result.loc[picked.index, picked.columns] = picked.astype("float32")
        sizes = rows.groupby("search", sort=False).size()
        result.loc[best.index, "repeat_best_overlap_share"] = (best["overlap"] / best["search"].map(sizes)).astype("float32")
    result["repeat_search_share"] = result["repeat_prior_count"].gt(0).groupby(search, sort=False).transform("mean")
    result["repeat_search_max_overlap"] = result["repeat_best_overlap"].groupby(search, sort=False).transform("max")
    if advanced:
        result["repeat_reliable_count"] = result["repeat_reliable_count"].fillna(0)
    return result.set_axis(frame.index).astype("float32")
