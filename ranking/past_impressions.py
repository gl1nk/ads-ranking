import numpy as np
import pandas as pd

from ranking.features import tokenize_words


PAST_IMPRESSION_FEATURES = [
    "item_past_impressions",
    "item_days_since_last_impression",
    "item_past_mean_pctr",
    "item_pctr_delta",
    "title_past_impressions",
    "title_past_mean_pctr",
    "query_item_past_impressions",
    "query_past_searches",
    "query_category_past_share",
    "query_category_past_mean_pctr",
    "price_to_query_category_past_median",
    "query_location_past_share",
    "category_location_past_impressions",
    "category_location_past_mean_pctr",
]
_HISTORY_COLUMNS = ["day", "search_id", "item_id", "query", "title", "category", "location_id", "pctr", "price"]


def _normalized_text(values: pd.Series) -> pd.Series:
    codes, unique = pd.factorize(values.fillna(""), sort=False)
    normalized = pd.array([" ".join(tokenize_words(text)) or pd.NA for text in unique], dtype="string")
    return pd.Series(normalized.take(codes), index=values.index)


def _match(current: pd.DataFrame, keys: list[str], statistics: pd.DataFrame) -> pd.DataFrame:
    lookup = current[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(current[keys])
    matched = statistics.reindex(lookup)
    matched.index = current.index
    return matched


def _count(current: pd.DataFrame, keys: list[str], count: pd.Series) -> pd.Series:
    return count.fillna(0).where(current[keys].notna().all(axis=1))


def _group_counts(history: pd.DataFrame, current: pd.DataFrame, keys: list[str]) -> pd.Series:
    statistics = history.groupby(keys, sort=False).size().to_frame("count")
    return _count(current, keys, _match(current, keys, statistics)["count"])


def _features_for_day(history: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    item_stats = history.groupby("item_id", sort=False).agg(
        count=("pctr", "size"), last_day=("day", "max"), mean_pctr=("pctr", "mean"),
    )
    item = _match(current, ["item_id"], item_stats)
    title_stats = history.groupby("title", sort=False).agg(count=("pctr", "size"), mean_pctr=("pctr", "mean"))
    title = _match(current, ["title"], title_stats)
    query_stats = history.groupby("query", sort=False).agg(count=("pctr", "size"), searches=("search_id", "nunique"))
    query = _match(current, ["query"], query_stats)
    query_count = _count(current, ["query"], query["count"])
    query_category_keys = ["query", "category"]
    query_category_stats = history.groupby(query_category_keys, sort=False).agg(
        count=("pctr", "size"), mean_pctr=("pctr", "mean"), median_price=("price", "median"),
    )
    query_category = _match(current, query_category_keys, query_category_stats)
    query_location_count = _group_counts(history, current, ["query", "location_id"])
    category_location_keys = ["category", "location_id"]
    category_location_stats = history.groupby(category_location_keys, sort=False).agg(
        count=("pctr", "size"), mean_pctr=("pctr", "mean"),
    )
    category_location = _match(current, category_location_keys, category_location_stats)

    return pd.DataFrame({
        "item_past_impressions": _count(current, ["item_id"], item["count"]),
        "item_days_since_last_impression": current["day"] - item["last_day"],
        "item_past_mean_pctr": item["mean_pctr"],
        "item_pctr_delta": current["pctr"] - item["mean_pctr"],
        "title_past_impressions": _count(current, ["title"], title["count"]),
        "title_past_mean_pctr": title["mean_pctr"],
        "query_item_past_impressions": _group_counts(history, current, ["query", "item_id"]),
        "query_past_searches": _count(current, ["query"], query["searches"]),
        "query_category_past_share": _count(current, query_category_keys, query_category["count"]) / query_count.where(query_count > 0),
        "query_category_past_mean_pctr": query_category["mean_pctr"],
        "price_to_query_category_past_median": current["price"] / query_category["median_price"].where(query_category["median_price"] > 0),
        "query_location_past_share": query_location_count / query_count.where(query_count > 0),
        "category_location_past_impressions": _count(current, category_location_keys, category_location["count"]),
        "category_location_past_mean_pctr": category_location["mean_pctr"],
    }, index=current.index, dtype="float32")


def past_impression_features(candidates: pd.DataFrame, history_days: tuple[int, ...]) -> pd.DataFrame:
    """Use only strictly earlier impressions from the designated history days."""
    data = candidates[_HISTORY_COLUMNS].copy()
    for column in ("query", "title"):
        data[column] = _normalized_text(data[column])
    for column in ("item_id", "category", "location_id"):
        data[column] = data[column].replace("", pd.NA)
    result = pd.DataFrame(np.nan, index=data.index, columns=PAST_IMPRESSION_FEATURES, dtype="float32")
    in_history = data["day"].isin(history_days)
    for day in sorted(data["day"].unique()):
        current = data.loc[data["day"].eq(day)]
        history = data.loc[in_history & data["day"].lt(day)]
        result.loc[current.index] = _features_for_day(history, current).to_numpy()
    return result
