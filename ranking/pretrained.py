from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from ranking.features import tokenize_words
from ranking.lexical import TitleStatistics


PRETRAINED_MODEL_ID = "minishlab/potion-multilingual-128M"
PRETRAINED_REVISION = "73908c3438cf03b6a01bcb9611d62b23d0726f08"
PRETRAINED_MODEL_DIR = Path("artifacts/pretrained-models/potion-multilingual-128M-73908c3")
PRETRAINED_FEATURES = [
    "query_title_pretrained_cosine",
    "query_title_pretrained_word_max",
    "query_title_pretrained_word_mean",
    "query_title_pretrained_word_min",
    "query_title_pretrained_word_idf_mean",
]
BLINK_MODEL_ID = "minishlab/blink-multilingual-64M"
BLINK_REVISION = "6107aafa513a61d25f7604a2f392f1c0caeca0c9"
BLINK_MODEL_DIR = Path("artifacts/pretrained-models/blink-multilingual-64M-6107aaf")
BLINK_FEATURES = [feature.replace("_pretrained_", "_blink_") for feature in PRETRAINED_FEATURES]
_MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json"]
_MAX_LENGTH = 128
_BATCH_ROWS = 20_000


class TextEncoder(Protocol):
    def encode(self, sentences: list[str], *, max_length: int, normalize: bool) -> np.ndarray: ...


def load_pretrained_encoder(
    model_id: str = PRETRAINED_MODEL_ID, revision: str = PRETRAINED_REVISION,
    model_dir: Path = PRETRAINED_MODEL_DIR,
) -> TextEncoder:
    from huggingface_hub import snapshot_download
    from model2vec import StaticModel

    if not all((model_dir / name).is_file() for name in _MODEL_FILES):
        snapshot_download(
            model_id, revision=revision,
            allow_patterns=[*_MODEL_FILES, "README.md"], local_dir=model_dir,
        )
    return StaticModel.from_pretrained(model_dir)


def _encode(model: TextEncoder, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    vectors = np.asarray(model.encode(texts, max_length=_MAX_LENGTH, normalize=True), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1)
    valid = (norms > 0) & np.isfinite(norms) & np.array([bool(text) for text in texts])
    vectors = np.divide(vectors, norms[:, None], out=np.zeros_like(vectors), where=valid[:, None])
    return vectors, valid


def pretrained_features(
    candidates: pd.DataFrame, model: TextEncoder, statistics: TitleStatistics,
) -> pd.DataFrame:
    """Compute sentence and query-word similarities to titles in bounded batches."""
    query_codes, queries = pd.factorize(candidates["query"].fillna(""), sort=False)
    query_tokens = [tokenize_words(query) for query in queries]
    query_vectors, valid_queries = _encode(model, [" ".join(words) for words in query_tokens])
    query_terms = [list(dict.fromkeys(words)) for words in query_tokens]
    vocabulary = sorted({word for words in query_terms for word in words})
    word_ids = {word: index for index, word in enumerate(vocabulary)}
    if vocabulary:
        word_vectors, valid_words = _encode(model, vocabulary)
    else:
        word_vectors = np.empty((0, query_vectors.shape[1]), dtype=np.float32)
        valid_words = np.empty(0, dtype=bool)
    query_word_ids = [
        [word_ids[word] for word in words if valid_words[word_ids[word]]] for words in query_terms
    ]
    query_word_weights = [
        np.array([statistics.idf.get(vocabulary[index], statistics.unseen_idf) for index in indices])
        for indices in query_word_ids
    ]

    values = np.full((len(candidates), len(PRETRAINED_FEATURES)), np.nan, dtype=np.float32)
    for start in range(0, len(candidates), _BATCH_ROWS):
        end = min(start + _BATCH_ROWS, len(candidates))
        title_codes, titles = pd.factorize(candidates["title"].iloc[start:end].fillna(""), sort=False)
        unique_vectors, valid_titles = _encode(model, [" ".join(tokenize_words(title)) for title in titles])
        title_vectors = unique_vectors[title_codes]
        batch_queries = pd.Series(query_codes[start:end])
        for query_id, rows in batch_queries.groupby(batch_queries, sort=False).indices.items():
            rows = rows[valid_titles[title_codes[rows]]]
            if not len(rows):
                continue
            vectors = title_vectors[rows]
            if valid_queries[query_id]:
                values[start + rows, 0] = np.clip(vectors @ query_vectors[query_id], -1, 1)
            indices = query_word_ids[query_id]
            if not indices:
                continue
            similarities = np.einsum("nd,md->nm", vectors, word_vectors[indices])
            np.clip(similarities, -1, 1, out=similarities)
            weights = query_word_weights[query_id]
            values[start + rows, 1:] = np.column_stack((
                similarities.max(axis=1),
                similarities.mean(axis=1),
                similarities.min(axis=1),
                similarities @ (weights / weights.sum()),
            ))
    return pd.DataFrame(values, index=candidates.index, columns=PRETRAINED_FEATURES)
