import numpy as np
import pandas as pd

from ranking.features import tokenize_words
from ranking.pretrained import TextEncoder, _encode


NEIGHBOR_FEATURES = [
    "neighbor_count",
    "neighbor_max_cosine",
    "neighbor_mean_cosine",
    "neighbor_mean_pctr",
    "pctr_delta_to_neighbors",
    "pctr_delta_to_best_neighbor",
    "pctr_neighbor_percentile",
    "price_to_neighbor_median",
    "query_cosine_delta_to_neighbors",
]
NEIGHBOR_PARAMETERS = {"max_neighbors": 5, "min_cosine": 0.5, "same_category": True}
_SEARCH_BATCH = 500


def _masked_mean(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    counts = valid.sum(axis=1)
    return np.divide(
        np.where(valid, values, 0).sum(axis=1), counts,
        out=np.full(len(values), np.nan), where=counts > 0,
    )


def _search_features(
    vectors: np.ndarray, valid_titles: np.ndarray, categories: np.ndarray,
    pctr: np.ndarray, price: np.ndarray, relevance: np.ndarray,
) -> np.ndarray:
    cosine = np.clip(vectors @ vectors.T, -1, 1)
    eligible = (
        valid_titles[:, None] & valid_titles[None, :] & (categories[:, None] == categories[None, :])
        & (categories[:, None] != "") & (cosine >= NEIGHBOR_PARAMETERS["min_cosine"])
    )
    np.fill_diagonal(eligible, False)
    # Rows arrive in item_id order, so stable sorting resolves tied similarities consistently.
    ranked = np.argsort(-np.where(eligible, cosine, -np.inf), axis=1, kind="stable")
    neighbors = ranked[:, :NEIGHBOR_PARAMETERS["max_neighbors"]]
    valid = np.take_along_axis(eligible, neighbors, axis=1)
    similarities = np.take_along_axis(cosine, neighbors, axis=1)
    counts = valid.sum(axis=1)
    have_neighbors = counts > 0
    neighbor_pctr = pctr[neighbors]
    mean_pctr = _masked_mean(neighbor_pctr, valid)
    best_pctr = np.where(valid, neighbor_pctr, -np.inf).max(axis=1)
    lower = (valid & (neighbor_pctr < pctr[:, None])).sum(axis=1)
    tied = (valid & (neighbor_pctr == pctr[:, None])).sum(axis=1)
    percentile = np.divide(lower + 0.5 * tied, counts, out=np.full(len(pctr), np.nan), where=have_neighbors)

    neighbor_prices = price[neighbors]
    valid_prices = valid & np.isfinite(neighbor_prices) & (neighbor_prices > 0)
    have_prices = valid_prices.any(axis=1)
    median_price = np.full(len(price), np.nan)
    median_price[have_prices] = np.nanmedian(
        np.where(valid_prices[have_prices], neighbor_prices[have_prices], np.nan), axis=1,
    )
    neighbor_relevance = relevance[neighbors]
    mean_relevance = _masked_mean(neighbor_relevance, valid & np.isfinite(neighbor_relevance))
    return np.column_stack((
        counts,
        np.where(have_neighbors, np.where(valid, similarities, -np.inf).max(axis=1), np.nan),
        _masked_mean(similarities, valid),
        mean_pctr,
        pctr - mean_pctr,
        pctr - np.where(have_neighbors, best_pctr, np.nan),
        percentile,
        np.where(np.isfinite(price) & (price > 0), price / median_price, np.nan),
        relevance - mean_relevance,
    ))


def neighbor_features(candidates: pd.DataFrame, encoder: TextEncoder) -> pd.DataFrame:
    """Compare each candidate to its closest title embeddings in its own search."""
    item_ids = candidates["item_id"].to_numpy(dtype=str)
    categories = candidates["category"].fillna("").to_numpy(dtype=str)
    pctr = candidates["pctr"].to_numpy(dtype=float)
    price = candidates["price"].to_numpy(dtype=float)
    relevance = candidates["query_title_pretrained_cosine"].to_numpy(dtype=float)
    values = np.full((len(candidates), len(NEIGHBOR_FEATURES)), np.nan, dtype=np.float32)
    groups = list(candidates.groupby("search_id", sort=False).indices.values())
    for start in range(0, len(groups), _SEARCH_BATCH):
        searches = [rows[np.argsort(item_ids[rows], kind="stable")] for rows in groups[start:start + _SEARCH_BATCH]]
        rows = np.concatenate(searches)
        codes, titles = pd.factorize(candidates["title"].iloc[rows].fillna(""), sort=False)
        vectors, valid_titles = _encode(encoder, [" ".join(tokenize_words(title)) for title in titles])
        offset = 0
        for search in searches:
            search_codes = codes[offset:offset + len(search)]
            values[search] = _search_features(
                vectors[search_codes], valid_titles[search_codes], categories[search],
                pctr[search], price[search], relevance[search],
            )
            offset += len(search)
    return pd.DataFrame(values, index=candidates.index, columns=NEIGHBOR_FEATURES)
