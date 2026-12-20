"""Offline-only score adjustment from the supplied whole-day impression batch.

Later pCTR can incorporate events after the ranked impression. Use this module
only for the offline batch experiment and report its temporal limitation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.context_experiment import (BASE_CACHE, CONTROLS, DEVELOPMENT_CACHE, FINAL_CACHE, WORK, load_day, measure)
from ranking.data import CANDIDATE_KEYS, read_candidate_scores, write_csv
from ranking.ensemble import normalize_within_search


def adjustment(frame: pd.DataFrame, *, kind: str = "median", scale: float = 0.025, cap: float = 2,
               flat: float = -0.2, weight: float = 5, guard: bool = True, supplement: float = 0) -> np.ndarray:
    signal = -frame[f"later_reliable_min_{kind}"].fillna(0).to_numpy(float)
    raw = -frame["later_reliable_min_raw"].fillna(0).to_numpy(float)
    if guard:
        signal = np.where((signal > 0.035) & (np.abs(raw) < 0.006), 0, signal)
    stable = frame["later_reliable_count"].to_numpy() > 0
    correction = np.clip(np.maximum(signal, 0) / scale, 0, cap)
    if supplement:
        # Additional weakly overlapping pairs are used only when their text match
        # and relative pCTR changes agree and no reliable multi-item pair exists.
        relative = (-frame["later_prev_corrected_delta"] + frame["later_prev_mean_delta"]).fillna(0).to_numpy(float)
        raw_relative = (-frame["later_prev_pctr_delta"] + frame["later_prev_mean_delta"]).fillna(0).to_numpy(float)
        relative = np.where((relative > 0.035) & (np.abs(raw_relative) < 0.006), 0, relative)
        eligible = (~stable & frame["later_min_gap_minutes"].le(60).to_numpy()
                    & frame["later_prev_text_delta"].abs().le(0.05).to_numpy()
                    & frame["later_prev_corrected_z_delta"].lt(-0.3).to_numpy())
        correction += supplement * np.where(eligible, np.clip((relative - 0.005) / 0.025, 0, 2), 0)
    return weight * (correction + np.where(stable & (np.abs(signal) < 0.004), flat, 0))


def run(args):
    if args.days == [3]:
        cache = DEVELOPMENT_CACHE
    elif args.days == [4]:
        cache = FINAL_CACHE
    elif args.days == [8, 9, 10, 11, 12]:
        cache = BASE_CACHE
    else:
        raise ValueError("unsupported validation or prediction days")
    frame = pd.concat([load_day(day, args.shards, args.seed, "batch-dynamics", args.work_dir, cache)
                       for day in args.days], ignore_index=True)
    if args.base.suffix == ".pkl":
        saved = pd.read_pickle(args.base)
        base = frame[CANDIDATE_KEYS].merge(saved, on=CANDIDATE_KEYS, validate="one_to_one", how="left")["score"].to_numpy()
    else:
        base = read_candidate_scores(args.base, frame, ["score"])["score"].to_numpy()
    if not np.isfinite(base).all():
        raise ValueError("missing or nonfinite base scores")
    normalized = normalize_within_search(frame["search_id"], base)
    parameters = {"kind": args.kind, "scale": args.scale, "cap": args.cap, "flat": args.flat,
                  "weight": args.weight, "guard": not args.no_guard, "supplement": args.supplement}
    scores = normalized + adjustment(frame, **parameters)
    report = {"days": args.days, "shards": args.shards, "shard_seed": args.seed, "base": str(args.base),
              "parameters": parameters, "offline_only": True, "rows": len(frame)}
    if "target" in frame:
        active = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0).to_numpy()
        report |= measure(frame.loc[active], scores[active], base[active])
    if args.output is not None:
        table = frame[CANDIDATE_KEYS].assign(score=scores)
        if args.output.suffix == ".pkl":
            table.to_pickle(args.output)
        else:
            write_csv(table, args.output)
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, nargs="+", default=[3])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kind", choices=["relative", "median", "slope"], default="median")
    parser.add_argument("--scale", type=float, default=0.025)
    parser.add_argument("--cap", type=float, default=2)
    parser.add_argument("--flat", type=float, default=-0.2)
    parser.add_argument("--weight", type=float, default=5)
    parser.add_argument("--supplement", type=float, default=0)
    parser.add_argument("--no-guard", action="store_true")
    args = parser.parse_args()
    if args.base is None:
        args.base = CONTROLS.get(args.days[0]) if len(args.days) == 1 else Path("artifacts/ensemble-submission-v3/ensemble-test-scores.csv")
    run(args)


if __name__ == "__main__":
    main()
