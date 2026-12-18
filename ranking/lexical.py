from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import math
import re

import numpy as np
import pandas as pd

from ranking.features import tokenize_words, word_trigrams


LEXICAL_FEATURES = [
    "query_word_count",
    "title_word_count",
    "query_title_word_precision",
    "query_title_trigram_precision",
    "query_title_idf_coverage",
    "query_title_bm25",
    "query_title_phrase_match",
    "query_title_number_coverage",
    "query_title_number_set_match",
]
_NUMBER = re.compile(r"\d+")
_BM25_K1 = 1.2
_BM25_B = 0.75


@dataclass(frozen=True)
class TitleStatistics:
    idf: dict[str, float]
    unseen_idf: float
    average_length: float


def fit_title_statistics(
    titles: pd.Series, *, tokenize: Callable[[object], list[str]] = tokenize_words,
) -> TitleStatistics:
    """Fit document frequencies using only the supplied training titles."""
    document_frequencies = Counter()
    document_count = 0
    total_length = 0
    for title, frequency in titles.value_counts(sort=False, dropna=False).items():
        words = tokenize(title)
        if not words:
            continue
        count = int(frequency)
        document_count += count
        total_length += len(words) * count
        document_frequencies.update({word: count for word in set(words)})

    idf = {
        word: math.log1p((document_count - frequency + 0.5) / (frequency + 0.5))
        for word, frequency in document_frequencies.items()
    }
    return TitleStatistics(
        idf=idf,
        unseen_idf=math.log1p((document_count + 0.5) / 0.5),
        average_length=total_length / document_count if document_count else 1.0,
    )


def _numbers(words: list[str]) -> set[str]:
    return {number for word in words for number in _NUMBER.findall(word)}


def lexical_features(candidates: pd.DataFrame, statistics: TitleStatistics) -> pd.DataFrame:
    """Compute query-title similarities using frozen training statistics."""
    values = np.full((len(candidates), len(LEXICAL_FEATURES)), np.nan)
    for position, (query, title) in enumerate(
        zip(candidates["query"], candidates["title"], strict=True)
    ):
        query_words = tokenize_words(query)
        title_words = tokenize_words(title)
        values[position, :2] = len(query_words), len(title_words)
        if not query_words or not title_words:
            continue

        query_terms, title_terms = set(query_words), set(title_words)
        common = query_terms & title_terms
        query_grams = word_trigrams(query_terms)
        title_grams = word_trigrams(title_terms)
        query_idf = {
            term: statistics.idf.get(term, statistics.unseen_idf) for term in query_terms
        }
        title_frequency = Counter(title_words)
        length_norm = _BM25_K1 * (
            1 - _BM25_B + _BM25_B * len(title_words) / statistics.average_length
        )
        bm25 = math.fsum(
            query_idf[term] * title_frequency[term] * (_BM25_K1 + 1)
            / (title_frequency[term] + length_norm)
            for term in common
        )
        query_numbers = _numbers(query_words)
        title_numbers = _numbers(title_words)
        phrase_match = float(
            f" {' '.join(query_words)} " in f" {' '.join(title_words)} "
        )
        values[position] = (
            len(query_words),
            len(title_words),
            len(common) / len(title_terms),
            len(query_grams & title_grams) / len(title_grams),
            math.fsum(query_idf[term] for term in common) / math.fsum(query_idf.values()),
            bm25,
            phrase_match,
            len(query_numbers & title_numbers) / len(query_numbers) if query_numbers else np.nan,
            float(query_numbers == title_numbers) if query_numbers else np.nan,
        )
    return pd.DataFrame(values, index=candidates.index, columns=LEXICAL_FEATURES)
