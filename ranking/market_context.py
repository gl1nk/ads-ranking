"""Query/title and richer within-search competition features from local data."""

from functools import lru_cache
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from ranking.data import CANDIDATE_KEYS
from ranking.features import tokenize_words, word_trigrams
from ranking.morphology import stem_words
from ranking.pretrained import PRETRAINED_MODEL_DIR, _encode
from ranking.repeat_context import correct_pctr


TEXT_FEATURES = [
    "stem_coverage", "stem_precision", "stem_dice", "fuzzy_token_sort", "fuzzy_partial",
    "prefix_coverage", "prefix_precision", "title_latin_share", "title_digit_share", "title_char_count",
    "query_char_count", "title_unique_fraction", "title_round_price", "title_charm_price",
]
MARKET_FEATURES = [
    "market_title_closest", "market_title_mean", "market_title_count", "market_title_price_mean",
    "market_title_price_median_delta", "market_title_pctr_delta", "market_title_corrected_delta",
    "market_title_relevance_delta", "market_title_age_delta", "market_title_cheaper_share",
    "market_title_better_pctr_share", "market_title_close_age_count", "market_title_close_price_count",
    "market_semantic_price_delta", "market_semantic_price_median_delta", "market_semantic_age_delta",
    "market_semantic_pctr_delta", "market_semantic_corrected_delta", "market_semantic_count",
    "market_price_neighbor_pctr_delta", "market_price_neighbor_corrected_delta", "market_price_neighbor_relevance_delta",
    "market_price_neighbor_count", "market_price_neighbor_age_delta", "market_price_closest",
    "market_nearest_age_minutes", "market_close_age_count", "market_similar_price_age_count",
    "market_cheaper_fresher_share", "market_beaten_by_cheaper", "market_price_vs_text_top",
    "market_price_vs_score_top", "market_price_vs_category_top", "market_text_vs_score_top",
    "market_title_vs_top_title", "market_age_vs_score_top", "market_relevance_ratio_to_best",
    "market_price_rank_among_relevant", "market_pctr_rank_among_relevant", "market_age_rank_among_relevant",
]
ALL_MARKET_FEATURES = TEXT_FEATURES + MARKET_FEATURES


def load_raw_text(day: int, directory: Path) -> pd.DataFrame:
    """Cache raw strings by day without reading target or downloading data."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"raw-text-day{day}.pkl"
    if not path.exists():
        split_days = range(5) if day < 5 else range(8, 13)
        source = Path("data/train.csv.gz" if day < 5 else "data/test.csv.gz")
        columns = ["day", *CANDIDATE_KEYS, "query", "title"]
        dtype = {column: "string" for column in columns if column != "day"}
        parts = {d: [] for d in split_days if not (directory / f"raw-text-day{d}.pkl").exists()}
        for chunk in pd.read_csv(source, usecols=columns, dtype=dtype, keep_default_na=False, chunksize=200_000):
            for d, group in chunk.groupby("day", sort=False):
                if d in parts:
                    parts[d].append(group[columns[1:]])
        for d, frames in parts.items():
            pd.concat(frames, ignore_index=True).to_pickle(directory / f"raw-text-day{d}.pkl")
    return pd.read_pickle(path)


@lru_cache(maxsize=250_000)
def text_parts(text: str):
    words = tokenize_words(text)
    stems = set(stem_words(text))
    prefixes = {word[:4] for word in stems}
    grams = word_trigrams(set(words))
    return words, stems, prefixes, grams, " ".join(words)


def text_features(frame: pd.DataFrame) -> pd.DataFrame:
    values = np.zeros((len(frame), len(TEXT_FEATURES)), dtype=np.float32)
    for i, (query, title, price) in enumerate(frame[["query", "title", "price"]].itertuples(index=False, name=None)):
        q, qs, qp, _, qtext = text_parts(query)
        t, ts, tp, _, ttext = text_parts(title)
        common = len(qs & ts)
        prefix_common = len(qp & tp)
        values[i] = (
            common / max(1, len(qs)), common / max(1, len(ts)), 2 * common / max(1, len(qs) + len(ts)),
            fuzz.token_sort_ratio(qtext, ttext) / 100, fuzz.partial_ratio(qtext, ttext) / 100,
            prefix_common / max(1, len(qp)), prefix_common / max(1, len(tp)),
            sum("a" <= char <= "z" for char in ttext) / max(1, len(ttext)),
            sum(char.isdigit() for char in ttext) / max(1, len(ttext)), len(ttext), len(qtext),
            len(ts) / max(1, len(t)), float(price % 100 == 0), float(price % 100 in (90, 95, 99)),
        )
    return pd.DataFrame(values, index=frame.index, columns=TEXT_FEATURES)


def _mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask & np.isfinite(values)[None, :]
    return np.divide(valid @ np.nan_to_num(values), valid.sum(1), out=np.full(len(values), np.nan), where=valid.sum(1) > 0)


def _median(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = np.full(len(values), np.nan)
    valid = mask & np.isfinite(values)[None, :]
    present = valid.any(1)
    if present.any():
        result[present] = np.nanmedian(np.where(valid[present], values[None, :], np.nan), axis=1)
    return result


def _fraction(condition: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.divide((condition & mask).sum(1), mask.sum(1), out=np.full(len(mask), np.nan), where=mask.sum(1) > 0)


def _competition(grams: list[set[str]], vectors: np.ndarray, category: np.ndarray, price: np.ndarray,
                 age: np.ndarray, p: np.ndarray, corrected: np.ndarray, relevance: np.ndarray) -> np.ndarray:
    n = len(price)
    not_self = ~np.eye(n, dtype=bool)
    same = not_self & (category[:, None] == category[None, :])
    lex = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i):
            lex[i, j] = lex[j, i] = 2 * len(grams[i] & grams[j]) / max(1, len(grams[i]) + len(grams[j]))
    sem = vectors @ vectors.T
    title_match = same & (lex > 0.24)
    semantic_match = same & (sem > 0.55)
    log_price = np.log1p(np.maximum(price, 0))
    dp = log_price[:, None] - log_price[None, :]
    da = age[:, None] - age[None, :]
    near_price = same & (np.abs(dp) < 0.20)
    near_age = not_self & (np.abs(da) < 1 / 48)
    price_near_age = near_price & near_age
    rel = np.nan_to_num(relevance, nan=-1.0)
    relevant = same & (rel[None, :] >= rel[:, None] - 0.08)
    best_text = np.argsort(-rel)[:min(5, n)]
    best_score = np.argsort(-corrected)[:min(5, n)]
    top_mask = same & np.isin(np.arange(n), best_text)[None, :]
    best = int(best_score[0])
    nearest_age = np.where(not_self, np.abs(da), np.inf).min(1) * 1440
    nearest_price = np.where(same, np.abs(dp), np.inf).min(1)
    nearest_age[~np.isfinite(nearest_age)] = np.nan
    nearest_price[~np.isfinite(nearest_price)] = np.nan
    closer_title = np.where(not_self, lex, 0).max(1)
    average_title = lex.sum(1) / max(1, n - 1)
    return np.column_stack([
        closer_title, average_title, title_match.sum(1), _mean(log_price, title_match),
        log_price - _median(log_price, title_match), p - _mean(p, title_match), corrected - _mean(corrected, title_match),
        relevance - _mean(relevance, title_match), age - _mean(age, title_match),
        _fraction(dp > 0, title_match), _fraction(p[:, None] < p[None, :], title_match),
        (title_match & near_age).sum(1), (title_match & near_price).sum(1),
        log_price - _mean(log_price, semantic_match), log_price - _median(log_price, semantic_match),
        age - _mean(age, semantic_match), p - _mean(p, semantic_match), corrected - _mean(corrected, semantic_match),
        semantic_match.sum(1), p - _mean(p, near_price), corrected - _mean(corrected, near_price),
        relevance - _mean(relevance, near_price), near_price.sum(1), age - _mean(age, near_price), nearest_price,
        np.log1p(nearest_age), near_age.sum(1), price_near_age.sum(1), _fraction((dp > 0) & (da > 0), same),
        _fraction((dp > 0) & (p[:, None] < p[None, :]), relevant),
        log_price - np.nanmedian(log_price[best_text]), log_price - np.nanmedian(log_price[best_score]),
        log_price - _median(log_price, top_mask), relevance - np.nanmean(relevance[best_score]),
        lex[:, best], age - np.nanmedian(age[best_score]), rel - np.max(rel),
        _fraction(dp > 0, relevant), _fraction(corrected[:, None] > corrected[None, :], relevant),
        _fraction(da > 0, relevant),
    ])


def build_market(frame: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    from model2vec import StaticModel

    if not all((PRETRAINED_MODEL_DIR / name).is_file() for name in ("config.json", "model.safetensors", "tokenizer.json")):
        raise FileNotFoundError("the local Potion encoder is required")
    encoder = StaticModel.from_pretrained(PRETRAINED_MODEL_DIR)
    if not raw[CANDIDATE_KEYS].reset_index(drop=True).equals(frame[CANDIDATE_KEYS].reset_index(drop=True)):
        raw = frame[CANDIDATE_KEYS].merge(raw, on=CANDIDATE_KEYS, validate="one_to_one", how="left", sort=False)
    combined = pd.concat([frame.reset_index(drop=True), raw[["query", "title"]].reset_index(drop=True)], axis=1)
    text = text_features(combined)
    result = np.full((len(frame), len(MARKET_FEATURES)), np.nan, dtype=np.float32)
    groups = list(combined.groupby("search_id", sort=False).indices.values())
    prices = combined["price"].to_numpy(float)
    ages = combined["item_age_days"].to_numpy(float)
    pctr = combined["pctr"].to_numpy(float)
    corrected = correct_pctr(combined["pctr"]).to_numpy(float)
    relevance = combined["query_title_pretrained_cosine"].to_numpy(float)
    categories = combined["category"].to_numpy(str)
    titles = combined["title"].to_numpy(str)
    for start in range(0, len(groups), 500):
        batch = groups[start:start + 500]
        rows = np.concatenate(batch)
        codes, unique = pd.factorize(titles[rows], sort=False)
        vectors, _ = _encode(encoder, [text_parts(title)[-1] for title in unique])
        grams = [text_parts(title)[3] for title in unique]
        at = 0
        for search in batch:
            local = codes[at:at + len(search)]
            result[search] = _competition([grams[i] for i in local], vectors[local], categories[search], prices[search],
                                          ages[search], pctr[search], corrected[search], relevance[search])
            at += len(search)
    features = pd.concat([text, pd.DataFrame(result, columns=MARKET_FEATURES)], axis=1)
    return features.set_axis(frame.index).astype("float32")


def load_market(day: int, frame: pd.DataFrame, directory: Path) -> pd.DataFrame:
    path = directory / f"market-day{day}.pkl"
    if not path.exists():
        raw = load_raw_text(day, directory)
        print(f"Building lexical and market context for day {day}", flush=True)
        values = build_market(frame, raw)
        pd.concat([frame[CANDIDATE_KEYS], values], axis=1).to_pickle(path)
    cached = pd.read_pickle(path)
    if not cached[CANDIDATE_KEYS].reset_index(drop=True).equals(frame[CANDIDATE_KEYS].reset_index(drop=True)):
        raise ValueError(f"market context rows differ for day {day}")
    return cached[ALL_MARKET_FEATURES].set_axis(frame.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, nargs="+", default=[0, 1, 3])
    parser.add_argument("--work-dir", type=Path, default=Path("artifacts/context-research"))
    args = parser.parse_args()
    for day in args.days:
        frame = pd.read_pickle(Path("artifacts/ensemble-submission-v2") / f"features-day{day}.pkl")
        load_market(day, frame, args.work_dir)
        print(f"Prepared market context day {day}", flush=True)


if __name__ == "__main__":
    main()
