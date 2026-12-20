"""Assemble keyed experimental predictions, with an explicit optional batch adjustment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ranking.batch_adjustment import adjustment
from ranking.context_experiment import (BASE_CACHE, CONTROLS, DEVELOPMENT_CACHE, FINAL_CACHE, WORK, load_day, measure)
from ranking.data import CANDIDATE_KEYS, read_candidate_scores, write_csv
from ranking.ensemble import normalize_within_search


def load_prediction(frame: pd.DataFrame, item: dict) -> np.ndarray:
    path = Path(item["path"])
    column = item.get("column", "score")
    if path.suffix == ".pkl":
        saved = pd.read_pickle(path)[[*CANDIDATE_KEYS, column]]
        if len(saved) != len(frame):
            raise ValueError(f"wrong prediction count in {path}")
        values = frame[CANDIDATE_KEYS].merge(saved, on=CANDIDATE_KEYS, validate="one_to_one", how="left")[column].to_numpy(float)
    else:
        values = read_candidate_scores(path, frame, [column])[column].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"missing or nonfinite predictions in {path}")
    if item.get("transform") == "log":
        values = np.log(np.maximum(values, 1e-8))
    elif item.get("transform") == "logit":
        clipped = np.clip(values, 1e-8, 1 - 1e-8)
        values = np.log(clipped / (1 - clipped))
    return normalize_within_search(frame["search_id"], values)


def assemble(config: dict, output: Path, work_dir: Path = WORK) -> dict:
    days = config["days"]
    base_cache = DEVELOPMENT_CACHE if days == [3] else FINAL_CACHE if days == [4] else BASE_CACHE
    offline = "batch_adjustment" in config
    gate = config.get("gate")
    if gate not in (None, "earlier", "later"):
        raise ValueError("unsupported context gate")
    context = "batch-dynamics" if offline or gate == "later" else "repeat" if gate == "earlier" else "base"
    if not np.isclose(sum(component["weight"] for component in config["components"]), 1):
        raise ValueError("component weights must sum to one")
    if gate and not np.isclose(sum(component.get("weight_with_context", component["weight"]) for component in config["components"]), 1):
        raise ValueError("context-specific weights must sum to one")
    frame = pd.concat([load_day(day, config.get("shards", 3), config.get("shard_seed", 42),
                                context, work_dir, base_cache) for day in days], ignore_index=True)
    with_context = None
    if gate:
        feature = "later_reliable_count" if gate == "later" else "repeat_prior_count"
        with_context = frame[feature].gt(0).groupby(frame["search_id"], sort=False).transform("any").to_numpy()
    blend = np.zeros(len(frame))
    for component in config["components"]:
        weight = component["weight"]
        if with_context is not None:
            weight = np.where(with_context, component.get("weight_with_context", weight), weight)
        blend += weight * load_prediction(frame, component)
    if offline:
        blend = normalize_within_search(frame["search_id"], blend) + adjustment(frame, **config["batch_adjustment"])
    report = {"config": config, "rows": len(frame), "offline_adjustment": offline}
    if "target" in frame:
        eligible = frame.groupby("search_id", sort=False)["target"].transform("max").gt(0).to_numpy()
        base = read_candidate_scores(CONTROLS[days[0]], frame, ["score"])["score"].to_numpy()
        report |= measure(frame.loc[eligible], blend[eligible], base[eligible])
    result = frame[CANDIDATE_KEYS].assign(score=blend)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".pkl":
        result.to_pickle(output)
    else:
        write_csv(result, output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    args = parser.parse_args()
    assemble(json.loads(args.config.read_text(encoding="utf-8")), args.output, args.work_dir)


if __name__ == "__main__":
    main()
