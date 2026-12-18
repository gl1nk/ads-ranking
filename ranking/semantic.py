from functools import lru_cache
from zlib import crc32

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors, Word2Vec

from ranking.features import tokenize_words
from ranking.lexical import TitleStatistics


SEMANTIC_FEATURES = [
    "query_embedding_coverage",
    "title_embedding_coverage",
    "query_title_embedding_cosine",
    "query_title_embedding_word_max",
    "query_title_embedding_query_mean",
    "query_title_embedding_query_min",
    "query_title_embedding_title_mean",
    "query_title_embedding_idf_mean",
]
WORD2VEC_PARAMETERS = {
    "vector_size": 64,
    "window": 8,
    "min_count": 5,
    "sg": 1,
    "epochs": 3,
    "workers": 1,
    "seed": 42,
}


class QueryTitleCorpus:
    """Re-iterable corpus of query-title pairs from training impressions."""

    def __init__(self, candidates: pd.DataFrame):
        self.candidates = candidates[["query", "title"]]

    def __iter__(self):
        cached_query_words = lru_cache(maxsize=16_384)(tokenize_words)
        for query, title in self.candidates.itertuples(index=False, name=None):
            words = cached_query_words(query) + tokenize_words(title)
            if words:
                yield words


def _stable_hash(word: str) -> int:
    return crc32(word.encode("utf-8"))


def fit_word_embeddings(train: pd.DataFrame) -> KeyedVectors:
    model = Word2Vec(
        sentences=QueryTitleCorpus(train), hashfxn=_stable_hash, **WORD2VEC_PARAMETERS
    )
    return model.wv


def semantic_features(
    candidates: pd.DataFrame, embeddings: KeyedVectors, statistics: TitleStatistics,
) -> pd.DataFrame:
    """Compare known words in query and title in a frozen embedding space."""
    normalized_vectors = embeddings.get_normed_vectors()
    vocabulary = embeddings.key_to_index

    @lru_cache(maxsize=16_384)
    def text_vectors(text: object):
        words = list(dict.fromkeys(tokenize_words(text)))
        known = [word for word in words if word in vocabulary]
        coverage = len(known) / len(words) if words else np.nan
        vectors = normalized_vectors[[vocabulary[word] for word in known]]
        weights = np.array([statistics.idf.get(word, statistics.unseen_idf) for word in known])
        if not known:
            return vectors, None, weights, coverage
        center = vectors.mean(axis=0)
        norm = np.linalg.norm(center)
        return vectors, center / norm if norm > 0 else None, weights, coverage

    values = np.full((len(candidates), len(SEMANTIC_FEATURES)), np.nan, dtype=np.float32)
    for position, (query, title) in enumerate(zip(candidates["query"], candidates["title"], strict=True)):
        query_vectors, query_center, query_weights, query_coverage = text_vectors(query)
        title_vectors, title_center, _, title_coverage = text_vectors(title)
        values[position, :2] = query_coverage, title_coverage
        if not len(query_vectors) or not len(title_vectors):
            continue

        similarities = query_vectors @ title_vectors.T
        np.clip(similarities, -1.0, 1.0, out=similarities)
        best_query = similarities.max(axis=1)
        best_title = similarities.max(axis=0)
        cosine = np.nan
        if query_center is not None and title_center is not None:
            cosine = np.clip(query_center @ title_center, -1.0, 1.0)
        values[position, 2:] = (
            cosine,
            best_query.max(),
            best_query.mean(),
            best_query.min(),
            best_title.mean(),
            np.clip(best_query @ query_weights / query_weights.sum(), -1.0, 1.0),
        )
    return pd.DataFrame(values, index=candidates.index, columns=SEMANTIC_FEATURES)
