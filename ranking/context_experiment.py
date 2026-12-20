"""GPU ranking experiments with cached features and causal repeat context."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool

from ranking.catboost_model import catboost_parameters
from ranking.data import CANDIDATE_KEYS, read_candidate_scores
from ranking.ensemble import normalize_within_search
from ranking.features import CATEGORICAL_FEATURES
from ranking.metrics import ndcg_at_10_by_search
from ranking.market_context import ALL_MARKET_FEATURES, load_market
from ranking.repeat_context import ADVANCED_REPEAT_FEATURES, CURRENT_FEATURES, REPEAT_FEATURES, current_context, repeat_context
from ranking.score_ensemble import FEATURES67


BASE_CACHE = Path("artifacts/ensemble-submission-v2")
DEVELOPMENT_CACHE = Path("artifacts/neural-development")
FINAL_CACHE = Path("artifacts/neural-final-day4")
WORK = Path("artifacts/context-research")
CONTROLS = {
    3: Path("artifacts/neural-blend-day3-scores.csv"),
    4: Path("artifacts/neural-final-day4/neural-blend-scores.csv"),
}
LATER_FEATURES = [name.replace("repeat_", "later_", 1) for name in REPEAT_FEATURES]
ADVANCED_LATER_FEATURES = [name.replace("repeat_", "later_", 1) for name in ADVANCED_REPEAT_FEATURES]
FEATURE_SETS = {"base": FEATURES67, "current": FEATURES67 + CURRENT_FEATURES,
                "repeat": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES,
                "market": FEATURES67 + CURRENT_FEATURES + ALL_MARKET_FEATURES,
                "all": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES + ALL_MARKET_FEATURES,
                "batch": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES + LATER_FEATURES,
                "batch-all": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES + LATER_FEATURES + ALL_MARKET_FEATURES,
                "all-plus": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES + ADVANCED_REPEAT_FEATURES + ALL_MARKET_FEATURES,
                "batch-dynamics": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES + ADVANCED_REPEAT_FEATURES + LATER_FEATURES + ADVANCED_LATER_FEATURES,
                "batch-plus": FEATURES67 + CURRENT_FEATURES + REPEAT_FEATURES + ADVANCED_REPEAT_FEATURES + LATER_FEATURES + ADVANCED_LATER_FEATURES + ALL_MARKET_FEATURES}


def load_day(day: int, shards: int, seed: int, features: str, cache: Path = WORK,
             base_cache: Path = BASE_CACHE) -> pd.DataFrame:
    frame = pd.read_pickle(base_cache / f"features-day{day}.pkl")
    columns = [*CANDIDATE_KEYS, "day", *(["target"] if "target" in frame else []), *FEATURE_SETS[features]]
    if features == "base":
        return frame[columns]
    cache.mkdir(parents=True, exist_ok=True)
    advanced = features.endswith("plus") or features == "batch-dynamics"
    version = "-plus" if advanced else ""
    path = cache / f"{base_cache.name}-context{version}-day{day}-{shards}-{seed}.pkl"
    if path.exists():
        context = pd.read_pickle(path)
        if not context[CANDIDATE_KEYS].equals(frame[CANDIDATE_KEYS]):
            raise ValueError(f"context rows differ for day {day}")
        context = context.drop(columns=CANDIDATE_KEYS)
    else:
        print(f"Building context for day {day} with {shards} shard(s)", flush=True)
        relative = current_context(frame)
        repeat = repeat_context(frame, relative, shards, seed, advanced)
        context = pd.concat([relative, repeat], axis=1)
        pd.concat([frame[CANDIDATE_KEYS], context], axis=1).to_pickle(path)
    extras = [load_market(day, frame, cache)] if features in ("market", "all", "batch-all", "all-plus", "batch-plus") else []
    if features.startswith("batch"):
        later_path = cache / f"{base_cache.name}-later{version}-day{day}-{shards}-{seed}.pkl"
        later_names = LATER_FEATURES + (ADVANCED_LATER_FEATURES if advanced else [])
        if later_path.exists():
            later = pd.read_pickle(later_path)
            if not later[CANDIDATE_KEYS].equals(frame[CANDIDATE_KEYS]):
                raise ValueError(f"later context rows differ for day {day}")
            later = later[later_names]
        else:
            # Offline-only diagnostic: reverse age so strictly later impressions
            # become predecessors. Such features are unavailable at serving time.
            later = repeat_context(frame.assign(item_age_days=-frame["item_age_days"]), context, shards, seed, advanced)
            later.columns = later_names
            pd.concat([frame[CANDIDATE_KEYS], later], axis=1).to_pickle(later_path)
        extras.append(later)
    return pd.concat([frame, context, *extras], axis=1)[columns]


def labeled_target(frame: pd.DataFrame, mode: str) -> np.ndarray:
    target = frame["target"]
    if mode == "raw":
        return target.to_numpy()
    if mode == "action":
        return target.gt(0).to_numpy(np.float32)
    if mode == "contact":
        return target.eq(3).to_numpy(np.float32)
    if mode == "scaled":
        return (target / 3).to_numpy(np.float32)
    if mode == "sum":
        denominator = target.groupby(frame["search_id"], sort=False).transform("sum").clip(lower=1)
    elif mode == "idcg":
        ranked = frame[["search_id", "target"]].sort_values(["search_id", "target"], ascending=[True, False])
        positions = ranked.groupby("search_id", sort=False).cumcount().to_numpy()
        gain = ranked["target"].to_numpy() / np.log2(positions + 2)
        gain[positions >= 10] = 0
        ideal = pd.Series(gain, index=ranked.index).groupby(ranked["search_id"], sort=False).sum()
        denominator = frame["search_id"].map(ideal).clip(lower=1)
    else:
        raise ValueError(f"unknown target mode {mode}")
    return (target / denominator).to_numpy(np.float32)


def load_train(days: tuple[int, ...], features: str, shards: int, seed: int, active: bool,
               cache: Path, base_cache: Path) -> pd.DataFrame:
    tables = []
    for day in days:
        frame = load_day(day, shards, seed, features, cache, base_cache)
        if active:
            frame = frame.loc[frame.groupby("search_id", sort=False)["target"].transform("max").gt(0)]
        tables.append(frame)
    return pd.concat(tables, ignore_index=True).sort_values(CANDIDATE_KEYS, ignore_index=True)


def make_model(loss: str, parameters: dict):
    if loss in ("CrossEntropy", "Logloss", "MultiClass"):
        return CatBoostClassifier(loss_function=loss, **parameters)
    if loss == "RMSE":
        return CatBoostRegressor(loss_function=loss, **parameters)
    return CatBoostRanker(loss_function=loss, **parameters)


def domain_weights(train: pd.DataFrame, evaluation: pd.DataFrame, power: float) -> np.ndarray:
    """Histogram density ratio on unlabeled per-query pCTR distributions."""
    train_groups = train.groupby("search_id", sort=False)["pctr"].agg(["mean", "std"]).fillna(0)
    target_groups = evaluation.groupby("search_id", sort=False)["pctr"].agg(["mean", "std"]).fillna(0)
    bins = [np.unique(np.r_[-np.inf, np.quantile(train_groups[name], np.linspace(0.1, 0.9, 9)), np.inf])
            for name in ("mean", "std")]
    train_hist, _, _ = np.histogram2d(train_groups["mean"], train_groups["std"], bins=bins)
    target_hist, _, _ = np.histogram2d(target_groups["mean"], target_groups["std"], bins=bins)
    # Smooth the sparse joint cells and cap importance weights to control variance.
    train_hist += 20
    target_hist += 20
    ratio = (target_hist / target_hist.sum()) / (train_hist / train_hist.sum())
    i = np.searchsorted(bins[0], train_groups["mean"], side="right") - 1
    j = np.searchsorted(bins[1], train_groups["std"], side="right") - 1
    group_weights = pd.Series(np.clip(ratio[i, j] ** power, 0.2, 5), index=train_groups.index)
    weights = train["search_id"].map(group_weights).to_numpy(float)
    return weights / weights.mean()


def score_model(model, pool: Pool, loss: str, trees: int, threads: int) -> np.ndarray:
    if loss == "MultiClass":
        proba = model.predict_proba(pool, ntree_end=trees, thread_count=threads)
        return proba @ np.asarray(model.classes_, dtype=float)
    if loss in ("CrossEntropy", "Logloss"):
        return model.predict_proba(pool, ntree_end=trees, thread_count=threads)[:, 1]
    return model.predict(pool, ntree_end=trees, thread_count=threads)


def measure(frame: pd.DataFrame, scores: np.ndarray, baseline: np.ndarray | None = None) -> dict:
    keys = frame[[*CANDIDATE_KEYS, "target"]]
    values = ndcg_at_10_by_search(keys.assign(score=scores))
    result = {"ndcg": float(values.mean()), "evaluated_searches": len(values)}
    if "repeat_prior_count" in frame:
        repeats = frame["repeat_prior_count"].gt(0).groupby(frame["search_id"], sort=False).any().reindex(values.index)
        result["ndcg_repeat"] = float(values[repeats].mean()) if repeats.any() else None
        result["ndcg_no_repeat"] = float(values[~repeats].mean()) if (~repeats).any() else None
    later = None
    if "later_prior_count" in frame:
        column = "later_reliable_count" if "later_reliable_count" in frame else "later_prior_count"
        later = frame[column].gt(0).groupby(frame["search_id"], sort=False).any().reindex(values.index)
        result["ndcg_later"] = float(values[later].mean()) if later.any() else None
        result["ndcg_no_later"] = float(values[~later].mean()) if (~later).any() else None
    if baseline is not None:
        base = ndcg_at_10_by_search(keys.assign(score=baseline)).reindex(values.index)
        delta = values - base
        result |= {"baseline": float(base.mean()), "delta": float(delta.mean()),
                   "paired_se": float(delta.std(ddof=1) / np.sqrt(len(delta)))}
        if "repeat_prior_count" in frame:
            result["delta_repeat"] = float(delta[repeats].mean()) if repeats.any() else None
            result["delta_no_repeat"] = float(delta[~repeats].mean()) if (~repeats).any() else None
        if later is not None:
            result["delta_later"] = float(delta[later].mean()) if later.any() else None
            result["delta_no_later"] = float(delta[~later].mean()) if (~later).any() else None
    return result


def run(args: argparse.Namespace) -> None:
    directory = args.work_dir / args.name
    directory.mkdir(parents=True, exist_ok=False)
    days = tuple(args.train_days)
    if days == (0, 1) and args.validation_days == [3]:
        base_cache = DEVELOPMENT_CACHE
    elif days == (0, 1, 2) and args.validation_days == [4]:
        base_cache = FINAL_CACHE
    elif set(days).issubset({0, 1, 2, 3, 4}) and args.validation_days == [8, 9, 10, 11, 12]:
        base_cache = BASE_CACHE
    else:
        raise ValueError("unsupported split; prepare a split-specific base feature cache first")
    features = FEATURE_SETS[args.features].copy()
    train = load_train(days, args.features, args.shards, args.shard_seed, args.active_only, args.work_dir, base_cache)
    if not 0 < args.train_fraction <= 1:
        raise ValueError("train fraction must be in (0, 1]")
    if args.train_fraction < 1:
        hashed = pd.util.hash_pandas_object(train["search_id"], index=False).to_numpy(np.uint64)
        train = train.loc[(hashed % 1_000_000) < int(args.train_fraction * 1_000_000)].reset_index(drop=True)
    if args.later_only or args.later_weight != 1:
        if "later_reliable_count" not in train:
            raise ValueError("a feature set with advanced later context is required")
        has_later = train["later_reliable_count"].gt(0).groupby(train["search_id"], sort=False).transform("any")
        if args.later_only:
            train = train.loc[has_later].reset_index(drop=True)
            has_later = np.ones(len(train), dtype=bool)
    y = labeled_target(train, args.target)
    ranking = args.loss not in ("CrossEntropy", "Logloss", "MultiClass", "RMSE")
    weights = None
    if args.recent_weight != 1:
        weights = np.where(train["day"].ge(3), args.recent_weight, 1.0)
    if args.later_weight != 1:
        later_weights = np.where(has_later, args.later_weight, 1.0)
        weights = later_weights if weights is None else weights * later_weights
    if args.zero_query_weight != 1 or args.query_size_power:
        queries = train.groupby("search_id", sort=False)["target"]
        size = queries.transform("size").to_numpy(float)
        active = queries.transform("max").gt(0).to_numpy()
        query_weights = np.where(active, 1, args.zero_query_weight) * (size / size.mean()) ** (-args.query_size_power)
        weights = query_weights if weights is None else weights * query_weights
    if args.domain_weight:
        target = pd.concat([pd.read_pickle(base_cache / f"features-day{day}.pkl")[["search_id", "pctr"]]
                            for day in args.validation_days], ignore_index=True)
        density = domain_weights(train, target, args.domain_weight)
        weights = density if weights is None else weights * density
        del target, density
    parameters = catboost_parameters(args.trees, args.threads, learning_rate=args.rate, task_type="GPU")
    parameters.update(depth=args.depth, random_seed=args.seed, l2_leaf_reg=args.l2, border_count=args.borders)
    print(f"Training {args.name}: {len(train)} rows, {len(features)} features, {args.loss}/{args.target}", flush=True)
    start = perf_counter()
    pool = Pool(train[features], label=y, cat_features=CATEGORICAL_FEATURES, thread_count=args.threads,
                group_id=train["search_id"] if ranking else None, weight=weights)
    del train, y
    model = make_model(args.loss, parameters | {"verbose": 100}).fit(pool)
    del pool
    elapsed = perf_counter() - start
    model.save_model(directory / "model.cbm")
    reports = []
    validation_days = args.validation_days
    checkpoints = sorted(set([point for point in args.checkpoints if 0 < point <= args.trees] + [args.trees]))
    for shards in args.eval_shards or [args.shards]:
        frames = [load_day(day, shards, args.shard_seed, args.features, args.work_dir, base_cache) for day in validation_days]
        validation = pd.concat(frames, ignore_index=True)
        del frames
        has_target = "target" in validation
        base = None
        if len(validation_days) == 1 and validation_days[0] in CONTROLS:
            base = read_candidate_scores(CONTROLS[validation_days[0]], validation, ["score"])["score"].to_numpy()
        prediction = Pool(validation[features], cat_features=CATEGORICAL_FEATURES, thread_count=args.threads)
        eligible = validation.groupby("search_id", sort=False)["target"].transform("max").gt(0).to_numpy() if has_target else None
        evaluation = validation.loc[eligible] if has_target else None
        evaluation_base = base[eligible] if base is not None else None
        previous = normalize_within_search(evaluation["search_id"], evaluation_base) if evaluation_base is not None else None
        for trees in checkpoints:
            scores = score_model(model, prediction, args.loss, trees, args.threads)
            if not np.isfinite(scores).all():
                raise ValueError("nonfinite model predictions")
            name = f"scores-{shards}-{trees}"
            validation[[*CANDIDATE_KEYS]].assign(score=scores).to_pickle(directory / f"{name}.pkl")
            report = {"shards": shards, "trees": trees, "predictions": f"{name}.pkl"}
            if has_target:
                scored = scores[eligible]
                report |= measure(evaluation, scored, evaluation_base)
                if evaluation_base is not None:
                    new = normalize_within_search(evaluation["search_id"], scored)
                    report["blends"] = {str(w): measure(evaluation, (1 - w) * previous + w * new)["ndcg"]
                                        for w in (0.25, 0.5, 0.75)}
                print(json.dumps(report), flush=True)
            reports.append(report)
        del validation, prediction
    report = {"name": args.name, "train_days": list(days), "validation_days": validation_days,
              "features": features, "feature_set": args.features, "base_cache": str(base_cache), "shards": args.shards, "shard_seed": args.shard_seed,
              "active_only": args.active_only, "target": args.target, "loss": args.loss,
              "parameters": parameters, "recent_weight": args.recent_weight, "training_seconds": elapsed,
              "domain_weight": args.domain_weight,
              "train_fraction": args.train_fraction,
              "later_only": args.later_only, "later_weight": args.later_weight,
              "zero_query_weight": args.zero_query_weight, "query_size_power": args.query_size_power,
              "results": reports}
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--train-days", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--validation-days", type=int, nargs="+", default=[3])
    parser.add_argument("--features", choices=FEATURE_SETS, default="repeat")
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--shard-seed", type=int, default=42)
    parser.add_argument("--eval-shards", type=int, nargs="+")
    parser.add_argument("--active-only", action="store_true")
    parser.add_argument("--target", choices=["raw", "idcg", "sum", "action", "contact", "scaled"], default="idcg")
    parser.add_argument("--loss", default="QuerySoftMax")
    parser.add_argument("--trees", type=int, default=800)
    parser.add_argument("--checkpoints", type=int, nargs="*", default=[250, 500])
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=3)
    parser.add_argument("--borders", type=int, default=128)
    parser.add_argument("--recent-weight", type=float, default=1)
    parser.add_argument("--domain-weight", type=float, default=0)
    parser.add_argument("--train-fraction", type=float, default=1)
    parser.add_argument("--later-only", action="store_true")
    parser.add_argument("--later-weight", type=float, default=1)
    parser.add_argument("--zero-query-weight", type=float, default=1)
    parser.add_argument("--query-size-power", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
