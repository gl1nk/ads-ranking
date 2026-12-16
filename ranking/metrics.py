import numpy as np
import pandas as pd


_CUTOFF = 10
_DISCOUNTS = 1.0 / np.log2(np.arange(2, _CUTOFF + 2))
_KEYS = ["search_id", "item_id"]


def _discounted_gain(ranked: pd.DataFrame) -> pd.Series:
    positions = ranked.groupby("search_id", sort=False).cumcount().to_numpy()
    top = positions < _CUTOFF
    gains = ranked.loc[top, "target"] * _DISCOUNTS[positions[top]]
    return gains.groupby(ranked.loc[top, "search_id"]).sum()


def ndcg_at_10_by_search(scored: pd.DataFrame) -> pd.Series:
    """Return one NDCG@10 per search with a positive target.

    Pass one row per candidate with search_id, item_id, target and score.
    Take the mean of the returned values to get the Stepik metric.
    """
    ranked = scored[[*_KEYS, "target", "score"]].copy()
    ranked[_KEYS] = ranked[_KEYS].astype("string")
    if ranked[_KEYS].isna().any().any() or ranked[_KEYS].eq("").any().any():
        raise ValueError("search_id and item_id must be present")
    if ranked.duplicated(_KEYS).any():
        raise ValueError("each search_id, item_id pair must be unique")

    ranked["target"] = pd.to_numeric(ranked["target"])
    if not ranked["target"].isin([0, 1, 3]).all():
        raise ValueError("target must be one of 0, 1, 3")
    scores = pd.to_numeric(ranked["score"]).to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(scores).all():
        raise ValueError("score must be finite")
    ranked["score"] = scores

    predicted = ranked.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    ideal = ranked.sort_values(["search_id", "target"], ascending=[True, False])
    dcg = _discounted_gain(predicted)
    idcg = _discounted_gain(ideal)
    eligible = idcg[idcg > 0]
    return (dcg.loc[eligible.index] / eligible).rename("ndcg_at_10")
