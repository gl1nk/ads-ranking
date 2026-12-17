from collections.abc import Callable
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


def _word_trigrams(text: object) -> set[str]:
    trigrams = set()
    for word in _words(text):
        padded = f" {word} "
        trigrams.update(padded[start:start + 3] for start in range(len(padded) - 2))
    return trigrams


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
