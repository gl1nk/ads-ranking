from collections import Counter
from functools import lru_cache
import math
import re

import numpy as np
import pandas as pd
import snowballstemmer
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from ranking.features import tokenize_words
from ranking.lexical import TitleStatistics


MORPHOLOGY_FEATURES = [
    "query_title_stem_coverage",
    "query_title_stem_precision",
    "query_title_stem_idf_coverage",
    "query_title_stem_tfidf_cosine",
    "query_title_stem_phrase_match",
    "query_title_fuzzy_ratio",
    "query_title_fuzzy_partial_ratio",
    "query_title_fuzzy_token_sort_ratio",
    "query_title_fuzzy_compact_partial_ratio",
    "query_title_word_edit_mean",
    "query_title_word_edit_min",
]
_RUSSIAN_WORD = re.compile(r"[а-яё]+")
_STEMMER = snowballstemmer.stemmer("russian")


@lru_cache(maxsize=131_072)
def _stem(word: str) -> str:
    if _RUSSIAN_WORD.fullmatch(word):
        return _STEMMER.stemWord(word.replace("ё", "е"))
    return word


def stem_words(text: object) -> list[str]:
    return [_stem(word) for word in tokenize_words(text)]


def _tfidf_weights(words: list[str], statistics: TitleStatistics) -> dict[str, float]:
    return {
        word: count * statistics.idf.get(word, statistics.unseen_idf)
        for word, count in Counter(words).items()
    }


def morphology_features(candidates: pd.DataFrame, statistics: TitleStatistics) -> pd.DataFrame:
    """Measure morphological overlap and fuzzy similarity with frozen title statistics."""
    values = np.full((len(candidates), len(MORPHOLOGY_FEATURES)), np.nan, dtype=np.float32)
    for position, (query, title) in enumerate(zip(candidates["query"], candidates["title"], strict=True)):
        query_words = tokenize_words(query)
        title_words = tokenize_words(title)
        if not query_words or not title_words:
            continue

        query_stems = [_stem(word) for word in query_words]
        title_stems = [_stem(word) for word in title_words]
        query_weights = _tfidf_weights(query_stems, statistics)
        title_weights = _tfidf_weights(title_stems, statistics)
        common_stems = query_weights.keys() & title_weights.keys()
        common_idf = math.fsum(statistics.idf.get(word, statistics.unseen_idf) for word in common_stems)
        query_idf = math.fsum(statistics.idf.get(word, statistics.unseen_idf) for word in query_weights)
        cosine = math.fsum(query_weights[word] * title_weights[word] for word in common_stems) / (
            math.sqrt(math.fsum(weight ** 2 for weight in query_weights.values()))
            * math.sqrt(math.fsum(weight ** 2 for weight in title_weights.values()))
        )

        query_text, title_text = " ".join(query_words), " ".join(title_words)
        title_terms = set(title_words)
        best_matches = [
            max(Levenshtein.normalized_similarity(word, term) for term in title_terms)
            for word in set(query_words)
        ]
        values[position] = (
            len(common_stems) / len(query_weights),
            len(common_stems) / len(title_weights),
            common_idf / query_idf,
            min(1.0, cosine),
            float(f" {' '.join(query_stems)} " in f" {' '.join(title_stems)} "),
            fuzz.ratio(query_text, title_text) / 100,
            fuzz.partial_ratio(query_text, title_text) / 100,
            fuzz.token_sort_ratio(query_text, title_text) / 100,
            fuzz.partial_ratio("".join(query_words), "".join(title_words)) / 100,
            math.fsum(best_matches) / len(best_matches),
            min(best_matches),
        )
    return pd.DataFrame(values, index=candidates.index, columns=MORPHOLOGY_FEATURES)
