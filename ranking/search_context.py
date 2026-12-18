import pandas as pd

from ranking.features import price_to_search_median


SEARCH_CONTEXT_FEATURES = [
    "search_size",
    "pctr_percentile",
    "pctr_gap_to_best",
    "pctr_zscore",
    "price_percentile",
    "price_to_search_median",
    "price_to_search_category_median",
    "item_age_percentile",
    "category_search_share",
    "location_search_share",
    "bm25_percentile",
    "bm25_gap_to_best",
    "trigram_overlap_percentile",
]


def search_context_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Compute relative features from complete candidate sets, without action labels."""
    searches = candidates.groupby("search_id", sort=False)
    search_size = searches["pctr"].transform("size")
    pctr = searches["pctr"]
    pctr_std = pctr.transform("std", ddof=0)
    category_groups = candidates.groupby(["search_id", "category"], sort=False)
    location_groups = candidates.groupby(["search_id", "location_id"], sort=False)
    category_price = category_groups["price"].transform("median")
    bm25 = searches["query_title_bm25"]

    return pd.DataFrame({
        "search_size": search_size,
        "pctr_percentile": pctr.rank(pct=True),
        "pctr_gap_to_best": pctr.transform("max") - candidates["pctr"],
        "pctr_zscore": (candidates["pctr"] - pctr.transform("mean")) / pctr_std.where(pctr_std > 0),
        "price_percentile": searches["price"].rank(pct=True),
        "price_to_search_median": price_to_search_median(candidates),
        "price_to_search_category_median": candidates["price"] / category_price.where(category_price > 0),
        "item_age_percentile": searches["item_age_days"].rank(pct=True),
        "category_search_share": category_groups["pctr"].transform("size") / search_size,
        "location_search_share": location_groups["pctr"].transform("size") / search_size,
        "bm25_percentile": bm25.rank(pct=True),
        "bm25_gap_to_best": bm25.transform("max") - candidates["query_title_bm25"],
        "trigram_overlap_percentile": searches["query_title_trigram_overlap"].rank(pct=True),
    }, index=candidates.index).astype("float32")
