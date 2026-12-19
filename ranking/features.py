from collections.abc import Callable
import re

import pandas as pd


_WORD = re.compile(r"[^\W_]+")

CATEGORICAL_FEATURES = ["category", "location_id"]
TEXT_DTYPES = {"query": "string", "title": "string"}
SELECTED_TEXT_FEATURE = "query_title_trigram_overlap"
VIEW_RECENCY_FEATURES = ("user_item_hours_since_view", "user_logcat_hours_since_view")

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


def tabular_feature_dtypes(*, without_history: bool = False, without_view_recency: bool = False) -> dict[str, str]:
    if without_history:
        return _BASE_FEATURE_DTYPES.copy()
    features = _BASE_FEATURE_DTYPES | _HISTORY_FEATURE_DTYPES
    if without_view_recency:
        for column in VIEW_RECENCY_FEATURES:
            del features[column]
    return features


def pctr_rank(candidates: pd.DataFrame) -> pd.Series:
    """Return each candidate's descending pctr rank within its search."""
    return candidates.groupby("search_id", sort=False)["pctr"].rank(
        ascending=False, method="min"
    )


def price_to_search_median(candidates: pd.DataFrame) -> pd.Series:
    """Divide each price by its search's median when the median is positive."""
    median = candidates.groupby("search_id", sort=False)["price"].transform("median")
    return candidates["price"] / median.where(median > 0)


def tokenize_words(text: object) -> list[str]:
    if not isinstance(text, str):
        return []
    return _WORD.findall(text.casefold().replace("[скрыто]", " "))


def _words(text: object) -> set[str]:
    return set(tokenize_words(text))


def word_trigrams(words: set[str]) -> set[str]:
    trigrams = set()
    for word in words:
        padded = f" {word} "
        trigrams.update(padded[start:start + 3] for start in range(len(padded) - 2))
    return trigrams


def _word_trigrams(text: object) -> set[str]:
    return word_trigrams(_words(text))


def _query_coverage(
    candidates: pd.DataFrame, extract: Callable[[object], set[str]]
) -> pd.Series:
    overlaps = []
    for query, title in zip(candidates["query"], candidates["title"], strict=True):
        query_units = extract(query)
        title_units = extract(title)
        if query_units and title_units:
            overlaps.append(len(query_units & title_units) / len(query_units))
        else:
            overlaps.append(float("nan"))
    return pd.Series(overlaps, index=candidates.index, dtype="float64")


def query_title_overlap(candidates: pd.DataFrame) -> pd.Series:
    """Return the share of unique query words also present in the title."""
    return _query_coverage(candidates, _words)


def query_title_trigram_overlap(candidates: pd.DataFrame) -> pd.Series:
    """Return the share of unique query trigrams also present in the title."""
    return _query_coverage(candidates, _word_trigrams)


CONTEXT_FEATURES = {
    "pctr_rank": pctr_rank,
    "price_to_search_median": price_to_search_median,
}
TEXT_FEATURES = {
    "query_title_overlap": query_title_overlap,
    SELECTED_TEXT_FEATURE: query_title_trigram_overlap,
}


def prepare_features(
    data: pd.DataFrame, tabular_features: list[str],
    *, context: str | None = None, text: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare model inputs and return feature names in the order used for training."""
    features = list(tabular_features)
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].replace("", "__missing__")
    if context is not None:
        data[context] = CONTEXT_FEATURES[context](data)
        features.append(context)
    if text is not None:
        text_features = ["query_title_overlap"]
        if text != "query_title_overlap":
            text_features.append(text)
        for feature in text_features:
            data[feature] = TEXT_FEATURES[feature](data)
        data = data.drop(columns=list(TEXT_DTYPES))
        features.extend(text_features)
    return data, features
