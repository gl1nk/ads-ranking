import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd

from ranking.data import CANDIDATE_KEYS, DEVELOPMENT_SPLIT, load_labeled_days, read_candidate_scores, read_score_table, write_csv
from ranking.ensemble import normalize_within_search
from ranking.metrics import ndcg_at_10_by_search


MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
MODEL_DIR = Path("artifacts/pretrained-models/mmarco-minilm-1427fd6")
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
MAX_LENGTH = 96
BLEND_WEIGHTS = (0.10, 0.20, 0.35, 0.50)


class MiniLMCrossEncoder:
    """Local, quantized multilingual MiniLM query-title scorer."""

    def __init__(self, threads: int):
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer

        files = [MODEL_FILE, "tokenizer.json", "config.json"]
        if not all((MODEL_DIR / name).is_file() for name in files):
            snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=files, local_dir=MODEL_DIR)
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        self.tokenizer.enable_padding(pad_id=config["pad_token_id"], pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODEL_DIR / MODEL_FILE), sess_options=options, providers=["CPUExecutionProvider"])
        self.inputs = [item.name for item in self.session.get_inputs()]

    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int, *, progress: bool = True) -> np.ndarray:
        order = sorted(range(len(pairs)), key=lambda index: len(pairs[index][0]) + len(pairs[index][1]))
        scores = np.empty(len(pairs), dtype=float)
        started = perf_counter()
        next_report = 10_000
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            encoded = self.tokenizer.encode_batch([pairs[index] for index in indices])
            arrays = {
                "input_ids": np.array([tokens.ids for tokens in encoded], dtype=np.int64),
                "attention_mask": np.array([tokens.attention_mask for tokens in encoded], dtype=np.int64),
                "token_type_ids": np.array([tokens.type_ids for tokens in encoded], dtype=np.int64),
            }
            output = np.asarray(self.session.run(None, {name: arrays[name] for name in self.inputs})[0])
            if output.size != len(indices) or not np.isfinite(output).all():
                raise ValueError("cross-encoder must return one finite logit per pair")
            scores[indices] = output.reshape(-1)
            done = start + len(indices)
            if progress and (done >= next_report or done == len(order)):
                elapsed = perf_counter() - started
                print(f"Cross-encoder: {done}/{len(order)} unique pairs ({done / elapsed:.1f} pairs/s)", flush=True)
                next_report += 10_000
        return scores


def clean_text(text: object) -> str:
    return re.sub(r"\[скрыто\]", " ", text, flags=re.IGNORECASE).strip() if isinstance(text, str) else ""


def rank_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    ranked = candidates.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True]).copy()
    ranked["base_rank"] = ranked.groupby("search_id", sort=False).cumcount() + 1
    return ranked


def shortlist_logits(shortlist: pd.DataFrame, encoder: MiniLMCrossEncoder, batch_size: int) -> np.ndarray:
    cleaned = shortlist[["query", "title"]].apply(lambda values: values.map(clean_text))
    codes, unique = pd.factorize(pd.MultiIndex.from_frame(cleaned), sort=False)
    pairs = list(unique)
    valid = np.array([bool(query and title) for query, title in pairs])
    logits = np.full(len(pairs), np.nan)
    valid_pairs = [pair for pair, present in zip(pairs, valid, strict=True) if present]
    print(f"Shortlist: {len(shortlist)} candidates; {len(valid_pairs)} unique nonempty pairs", flush=True)
    logits[valid] = encoder.score_pairs(valid_pairs, batch_size)
    return logits[codes]


def rerank_shortlist(ranked: pd.DataFrame, top_k: int, logits: np.ndarray, weight: float) -> pd.Series:
    """Reorder the initial top-k, leaving every tail candidate below the shortlist."""
    shortlist = ranked.loc[ranked["base_rank"].le(top_k)].copy()
    if logits.shape != (len(shortlist),) or np.isinf(logits).any() or not 0 <= weight <= 1:
        raise ValueError("invalid shortlist logits or cross-encoder weight")
    base = normalize_within_search(shortlist["search_id"], shortlist["score"].to_numpy())
    valid = np.isfinite(logits)
    semantic = base.copy()
    semantic[valid] = normalize_within_search(shortlist.loc[valid, "search_id"], logits[valid])
    shortlist["combined"] = (1 - weight) * base + weight * semantic
    ordered = shortlist.sort_values(["search_id", "combined", "item_id"], ascending=[True, False, True])
    result = -ranked["base_rank"].astype(float)
    result.loc[ordered.index] = -(ordered.groupby("search_id", sort=False).cumcount() + 1).to_numpy()
    return result


def reuse_cached_logits(shortlist: pd.DataFrame, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Align overlapping logits from a prior shortlist; identify new candidates."""
    cache = read_score_table(path, ["logit"])
    merged = shortlist[CANDIDATE_KEYS].merge(cache, on=CANDIDATE_KEYS, how="left", sort=False, validate="one_to_one", indicator=True)
    return merged["logit"].to_numpy(dtype=float, copy=True), merged["_merge"].eq("both").to_numpy()


def evaluate_cross_encoder(
    train_path: Path, score_path: Path, logit_path: Path, top_k: int, threads: int, batch_size: int,
    *, reuse_logit_path: Path | None = None, weights: tuple[float, ...] = BLEND_WEIGHTS,
) -> dict:
    import onnxruntime as ort

    _, day = DEVELOPMENT_SPLIT
    data = load_labeled_days(train_path, (day,), {"pctr": "float64", "query": "string", "title": "string"})
    data["score"] = read_candidate_scores(score_path, data, ["score"])["score"]
    baseline = ndcg_at_10_by_search(data)
    if baseline.empty:
        raise ValueError("no validation searches have a positive target")
    ranked = rank_candidates(data)
    shortlist = ranked.loc[ranked["base_rank"].le(top_k)]
    positive_shortlist = shortlist.loc[shortlist["target"].gt(0)]
    shortlist_action_coverage = len(positive_shortlist) / int(data["target"].gt(0).sum())
    shortlist_search_coverage = positive_shortlist["search_id"].nunique() / len(baseline)
    print(f"Base ensemble NDCG@10 = {baseline.mean():.8f}", flush=True)
    if logit_path.exists():
        logits = read_candidate_scores(logit_path, shortlist, ["logit"])["logit"].to_numpy(dtype=float)
        cached = np.ones(len(shortlist), dtype=bool)
        print(f"Loaded {len(logits)} cached cross-encoder logits", flush=True)
    else:
        logits = np.full(len(shortlist), np.nan)
        cached = np.zeros(len(shortlist), dtype=bool)
        if reuse_logit_path is not None:
            logits, cached = reuse_cached_logits(shortlist, reuse_logit_path)
            print(f"Reused {int(cached.sum())} logits; {int((~cached).sum())} new candidates", flush=True)
        if not cached.all():
            encoder = MiniLMCrossEncoder(threads)
            logits[~cached] = shortlist_logits(shortlist.loc[~cached], encoder, batch_size)
    missing_text = shortlist["query"].map(clean_text).eq("") | shortlist["title"].map(clean_text).eq("")
    if np.isinf(logits).any() or not np.array_equal(np.isnan(logits), missing_text.to_numpy()):
        raise ValueError("missing logit positions must match candidates with missing text")
    if not logit_path.exists():
        write_csv(shortlist[CANDIDATE_KEYS].assign(logit=logits), logit_path)
    results = {}
    for weight in weights:
        scores = rerank_shortlist(ranked, top_k, logits, weight)
        per_search = ndcg_at_10_by_search(ranked.assign(score=scores))
        if not per_search.index.equals(baseline.index):
            raise ValueError("reranking evaluated different searches")
        score = float(per_search.mean())
        results[str(weight)] = {"ndcg_at_10": score, "delta_vs_ensemble": score - float(baseline.mean())}
        print(f"Cross-encoder weight {weight:g}: NDCG@10 = {score:.8f} ({score - baseline.mean():+.8f})", flush=True)
    best = max(results, key=lambda weight: results[weight]["ndcg_at_10"])
    return {
        "model": MODEL_ID, "revision": MODEL_REVISION, "model_file": MODEL_FILE, "onnxruntime_version": ort.__version__,
        "max_length": MAX_LENGTH, "top_k": top_k, "threads": threads, "batch_size": batch_size,
        "validation_day": day, "candidates": len(data), "evaluated_searches": len(baseline), "shortlist_candidates": len(shortlist),
        "shortlist_action_coverage": shortlist_action_coverage, "shortlist_search_coverage": shortlist_search_coverage,
        "finite_logits": int(np.isfinite(logits).sum()), "base_scores": str(score_path), "logits": str(logit_path),
        "reused_candidates": int(cached.sum()), "new_candidates": int((~cached).sum()),
        **({"reuse_logits": str(reuse_logit_path)} if reuse_logit_path is not None else {}),
        "base_ensemble_ndcg_at_10": float(baseline.mean()), "results": results, "best_weight": float(best),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank an existing ensemble shortlist with multilingual MiniLM.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--scores", type=Path, default=Path("artifacts/ensemble-fixed-day3-scores.csv"))
    parser.add_argument("--logits", type=Path, default=Path("artifacts/crossencoder-top20-day3-logits.csv"))
    parser.add_argument("--reuse-logits", type=Path, help="reuse overlapping pairs from a prior MiniLM shortlist")
    parser.add_argument("--output", type=Path, default=Path("artifacts/crossencoder-day3.json"))
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--weights", type=float, nargs="+", default=BLEND_WEIGHTS)
    args = parser.parse_args()
    if args.top_k < 10 or args.threads < 1 or args.batch_size < 1:
        parser.error("--top-k must be at least 10 and threads and batch size must be positive")
    if not all(0 <= weight <= 1 for weight in args.weights) or len(set(args.weights)) != len(args.weights):
        parser.error("--weights must be distinct values between zero and one")
    if args.output.exists() or args.output.resolve() == args.logits.resolve():
        parser.error("report must be a new path distinct from the logit cache")
    report = evaluate_cross_encoder(
        args.train, args.scores, args.logits, args.top_k, args.threads, args.batch_size,
        reuse_logit_path=args.reuse_logits, weights=tuple(args.weights),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
