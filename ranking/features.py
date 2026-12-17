import re

import pandas as pd


_WORD = re.compile(r"[^\W_]+")


def pctr_rank(candidates: pd.DataFrame) -> pd.Series:
    """Return each candidate's descending pctr rank within its search."""
    return candidates.groupby("search_id", sort=False)["pctr"].rank(
        ascending=False, method="min"
    )


def price_to_search_median(candidates: pd.DataFrame) -> pd.Series:
    """Divide each price by its search's median when the median is positive."""
    median = candidates.groupby("search_id", sort=False)["price"].transform("median")
    return candidates["price"] / median.where(median > 0)


def _words(text: object) -> set[str]:
    if not isinstance(text, str):
        return set()
    return set(_WORD.findall(text.casefold().replace("[скрыто]", " ")))


def query_title_overlap(candidates: pd.DataFrame) -> pd.Series:
    """Return the share of unique query words also present in the title."""
    overlaps = []
    for query, title in zip(candidates["query"], candidates["title"], strict=True):
        query_words = _words(query)
        title_words = _words(title)
        if query_words and title_words:
            overlaps.append(len(query_words & title_words) / len(query_words))
        else:
            overlaps.append(float("nan"))
    return pd.Series(overlaps, index=candidates.index, dtype="float64")
