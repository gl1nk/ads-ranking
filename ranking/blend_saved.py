import argparse
import json
from pathlib import Path

import pandas as pd

from ranking.data import CANDIDATE_KEYS, DEVELOPMENT_SPLIT, load_labeled_days, read_candidate_scores, write_csv
from ranking.ensemble import blend_scores, normalize_within_search
from ranking.metrics import ndcg_at_10_by_search


QUERY_SOFTMAX_WEIGHTS = (0.10, 0.25, 0.50, 0.75)
NEIGHBOR_BLEND_WEIGHTS = {
    "replace_query_softmax58": {"YetiRankEnsemble": 0.5, "QuerySoftMax67": 0.5},
    "add_neighbors_10": {"PreviousBlend": 0.9, "QuerySoftMax67": 0.1},
    "add_neighbors_25": {"PreviousBlend": 0.75, "QuerySoftMax67": 0.25},
    "add_neighbors_50": {"PreviousBlend": 0.5, "QuerySoftMax67": 0.5},
}


def compare_saved_blends(train_path: Path, base_path: Path, alternative_path: Path, scores_output: Path) -> dict:
    _, day = DEVELOPMENT_SPLIT
    candidates = load_labeled_days(train_path, (day,), {"pctr": "float64"})
    base = read_candidate_scores(base_path, candidates, ["score"])["score"].to_numpy()
    alternatives = read_candidate_scores(alternative_path, candidates, ["QuerySoftMax44", "QuerySoftMax58"])
    alternative = alternatives["QuerySoftMax58"].to_numpy()
    baseline = ndcg_at_10_by_search(candidates.assign(score=base))
    query_softmax = ndcg_at_10_by_search(candidates.assign(score=alternative))
    if baseline.empty or not baseline.index.equals(query_softmax.index):
        raise ValueError("models must evaluate the same positive searches")
    print(f"YetiRank ensemble NDCG@10 = {baseline.mean():.8f}", flush=True)
    print(f"QuerySoftMax58 NDCG@10 = {query_softmax.mean():.8f}", flush=True)
    normalized = {
        "YetiRankEnsemble": normalize_within_search(candidates["search_id"], base),
        "QuerySoftMax58": normalize_within_search(candidates["search_id"], alternative),
    }
    results = {}
    for weight in QUERY_SOFTMAX_WEIGHTS:
        weights = {"YetiRankEnsemble": 1 - weight, "QuerySoftMax58": weight}
        scores = blend_scores(normalized, weights)
        per_search = ndcg_at_10_by_search(candidates.assign(score=scores))
        if not per_search.index.equals(baseline.index):
            raise ValueError("blend evaluated different searches")
        score = float(per_search.mean())
        delta = score - float(baseline.mean())
        results[str(weight)] = {"weights": weights, "ndcg_at_10": score, "delta_vs_ensemble": delta}
        print(f"QuerySoftMax weight {weight:g}: NDCG@10 = {score:.8f} ({delta:+.8f})", flush=True)
    best = max(results, key=lambda weight: results[weight]["ndcg_at_10"])
    best_scores = blend_scores(normalized, results[best]["weights"])
    write_csv(candidates[CANDIDATE_KEYS].assign(score=best_scores), scores_output)
    return {
        "validation_day": day, "candidates": len(candidates), "evaluated_searches": len(baseline),
        "base_scores": str(base_path), "alternative_scores": str(alternative_path),
        "base_ensemble_ndcg_at_10": float(baseline.mean()), "query_softmax_ndcg_at_10": float(query_softmax.mean()),
        "normalization": "within_search_zscore_ddof_0", "results": results,
        "best_weight": float(best), "best_scores_output": str(scores_output),
    }


def compare_neighbor_blends(
    train_path: Path, yeti_path: Path, previous_path: Path, neighbor_path: Path, scores_output: Path,
    *, neighbor_weights: tuple[float, ...] | None = None, neighbor_score_column: str | None = None,
    neighbor_score_name: str = "QuerySoftMax67",
) -> dict:
    if not neighbor_score_name or neighbor_score_name in {"YetiRankEnsemble", "PreviousBlend"}:
        raise ValueError("the added score name must be distinct from the existing blend names")
    configurations = NEIGHBOR_BLEND_WEIGHTS
    if neighbor_weights is not None:
        if (
            not neighbor_weights or not all(0 < weight < 1 for weight in neighbor_weights)
            or len(set(neighbor_weights)) != len(neighbor_weights)
        ):
            raise ValueError("neighbor weights must be distinct values strictly between zero and one")
        configurations = {
            f"add_neighbors_{weight}": {"PreviousBlend": 1 - weight, "QuerySoftMax67": weight}
            for weight in neighbor_weights
        }
    if neighbor_score_name != "QuerySoftMax67":
        configurations = {
            name: {neighbor_score_name if model == "QuerySoftMax67" else model: weight for model, weight in weights.items()}
            for name, weights in configurations.items()
        }
    _, day = DEVELOPMENT_SPLIT
    candidates = load_labeled_days(train_path, (day,), {"pctr": "float64"})
    score_columns = ["QuerySoftMax"]
    if neighbor_score_column is not None:
        score_columns = [column for column in pd.read_csv(neighbor_path, nrows=0).columns if column not in CANDIDATE_KEYS]
        if neighbor_score_column not in score_columns:
            raise ValueError(f"{neighbor_path} does not contain score column {neighbor_score_column}")
    else:
        neighbor_score_column = "QuerySoftMax"
    neighbor_scores = read_candidate_scores(neighbor_path, candidates, score_columns)
    predictions = {
        "YetiRankEnsemble": read_candidate_scores(yeti_path, candidates, ["score"])["score"].to_numpy(),
        "PreviousBlend": read_candidate_scores(previous_path, candidates, ["score"])["score"].to_numpy(),
        neighbor_score_name: neighbor_scores[neighbor_score_column].to_numpy(),
    }
    baseline = ndcg_at_10_by_search(candidates.assign(score=predictions["PreviousBlend"]))
    if baseline.empty:
        raise ValueError("no validation searches have a positive target")
    individual = {}
    normalized = {}
    for name, scores in predictions.items():
        per_search = ndcg_at_10_by_search(candidates.assign(score=scores))
        if not per_search.index.equals(baseline.index):
            raise ValueError("models must evaluate the same positive searches")
        individual[name] = float(per_search.mean())
        normalized[name] = normalize_within_search(candidates["search_id"], scores)
        print(f"{name} NDCG@10 = {individual[name]:.8f}", flush=True)
    results = {}
    for name, weights in configurations.items():
        scores = blend_scores(normalized, weights)
        per_search = ndcg_at_10_by_search(candidates.assign(score=scores))
        if not per_search.index.equals(baseline.index):
            raise ValueError("blend evaluated different searches")
        score = float(per_search.mean())
        delta = score - float(baseline.mean())
        results[name] = {"weights": weights, "ndcg_at_10": score, "delta_vs_previous_blend": delta}
        print(f"{name}: NDCG@10 = {score:.8f} ({delta:+.8f})", flush=True)
    best = max(results, key=lambda name: results[name]["ndcg_at_10"])
    best_scores = blend_scores(normalized, results[best]["weights"])
    write_csv(candidates[CANDIDATE_KEYS].assign(score=best_scores), scores_output)
    return {
        "validation_day": day, "candidates": len(candidates), "evaluated_searches": len(baseline),
        "yeti_scores": str(yeti_path), "previous_blend_scores": str(previous_path), "neighbor_scores": str(neighbor_path),
        "neighbor_score_column": neighbor_score_column,
        "neighbor_score_name": neighbor_score_name,
        "individual_ndcg_at_10": individual, "normalization": "within_search_zscore_ddof_0",
        "results": results, "best_blend": best, "best_scores_output": str(scores_output),
    }


def compare_checkpoint_blends(
    train_path: Path, previous_path: Path, checkpoint_path: Path, weight: float, scores_output: Path,
) -> dict:
    if not 0 < weight < 1:
        raise ValueError("checkpoint weight must be strictly between zero and one")
    _, day = DEVELOPMENT_SPLIT
    candidates = load_labeled_days(train_path, (day,), {"pctr": "float64"})
    base = read_candidate_scores(previous_path, candidates, ["score"])["score"].to_numpy()
    baseline = ndcg_at_10_by_search(candidates.assign(score=base))
    if baseline.empty:
        raise ValueError("no validation searches have a positive target")
    columns = [column for column in pd.read_csv(checkpoint_path, nrows=0).columns if column not in CANDIDATE_KEYS]
    if not columns:
        raise ValueError("checkpoint score table must contain at least one score column")
    checkpoint_scores = read_candidate_scores(checkpoint_path, candidates, columns)
    base_normalized = normalize_within_search(candidates["search_id"], base)
    results = {}
    best_scores = None
    best_ndcg = -1.0
    for column in columns:
        scores = checkpoint_scores[column].to_numpy()
        individual = ndcg_at_10_by_search(candidates.assign(score=scores))
        normalized = normalize_within_search(candidates["search_id"], scores)
        combined = blend_scores({"base": base_normalized, "checkpoint": normalized}, {"base": 1 - weight, "checkpoint": weight})
        per_search = ndcg_at_10_by_search(candidates.assign(score=combined))
        if not individual.index.equals(baseline.index) or not per_search.index.equals(baseline.index):
            raise ValueError("checkpoint and blend must evaluate the same positive searches")
        score = float(per_search.mean())
        delta = score - float(baseline.mean())
        results[column] = {"individual_ndcg_at_10": float(individual.mean()), "ndcg_at_10": score, "delta_vs_previous_blend": delta}
        print(f"{column}: individual {individual.mean():.8f}, blend {score:.8f} ({delta:+.8f})", flush=True)
        if score > best_ndcg:
            best_ndcg = score
            best_scores = combined
    best = max(results, key=lambda name: results[name]["ndcg_at_10"])
    write_csv(candidates[CANDIDATE_KEYS].assign(score=best_scores), scores_output)
    return {
        "validation_day": day, "candidates": len(candidates), "evaluated_searches": len(baseline),
        "previous_blend_scores": str(previous_path), "checkpoint_scores": str(checkpoint_path),
        "base_ensemble_ndcg_at_10": float(baseline.mean()), "checkpoint_weight": weight,
        "normalization": "within_search_zscore_ddof_0", "results": results, "best_checkpoint": best,
        "best_scores_output": str(scores_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare cached YetiRank and QuerySoftMax blends without retraining.")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/ensemble-fixed-day3-scores.csv"))
    parser.add_argument("--alternatives", type=Path, default=Path("artifacts/query-softmax-gpu-day3-scores.csv"))
    parser.add_argument("--neighbor-scores", type=Path, help="compare QuerySoftMax67 replacement and additions to the previous blend")
    parser.add_argument("--neighbor-score-column", help="column with the selected predictions in a score table")
    parser.add_argument("--neighbor-score-name", default="QuerySoftMax67", help="name of the added model in the blend report")
    parser.add_argument("--neighbor-weights", type=float, nargs="+", help="compare only these QuerySoftMax67 weights against the previous blend")
    parser.add_argument("--checkpoint-scores", type=Path, help="compare each saved checkpoint in the previous ensemble at one fixed weight")
    parser.add_argument("--checkpoint-weight", type=float)
    parser.add_argument("--previous-blend", type=Path, default=Path("artifacts/yeti-querysoftmax-blend-day3-scores.csv"))
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.checkpoint_scores is None) != (args.checkpoint_weight is None):
        parser.error("--checkpoint-scores and --checkpoint-weight must be used together")
    if args.checkpoint_scores is not None and args.neighbor_scores is not None:
        parser.error("choose either --checkpoint-scores or --neighbor-scores")
    if args.neighbor_weights is not None and args.neighbor_scores is None:
        parser.error("--neighbor-weights requires --neighbor-scores")
    if args.neighbor_score_column is not None and args.neighbor_scores is None:
        parser.error("--neighbor-score-column requires --neighbor-scores")
    if args.neighbor_score_name != "QuerySoftMax67" and args.neighbor_scores is None:
        parser.error("--neighbor-score-name requires --neighbor-scores")
    if args.checkpoint_scores is not None:
        prefix = "checkpoint-blend"
    elif args.neighbor_weights is not None:
        prefix = "yeti-querysoftmax-neighbors-tuned"
    else:
        prefix = "yeti-querysoftmax-neighbors-blend" if args.neighbor_scores else "yeti-querysoftmax-blend"
    args.scores_output = args.scores_output or Path(f"artifacts/{prefix}-day3-scores.csv")
    args.output = args.output or Path(f"artifacts/{prefix}-day3.json")
    if args.output.exists() or args.scores_output.exists() or args.output.resolve() == args.scores_output.resolve():
        parser.error("report and scores require distinct new paths")
    if args.checkpoint_scores is not None:
        report = compare_checkpoint_blends(args.train, args.previous_blend, args.checkpoint_scores, args.checkpoint_weight, args.scores_output)
    elif args.neighbor_scores:
        report = compare_neighbor_blends(
            args.train, args.base, args.previous_blend, args.neighbor_scores, args.scores_output,
            neighbor_weights=tuple(args.neighbor_weights) if args.neighbor_weights is not None else None,
            neighbor_score_column=args.neighbor_score_column,
            neighbor_score_name=args.neighbor_score_name,
        )
    else:
        report = compare_saved_blends(args.train, args.base, args.alternatives, args.scores_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved blend metrics to {args.output}")


if __name__ == "__main__":
    main()
