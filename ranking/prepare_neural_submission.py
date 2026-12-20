"""Train the selected neural rankers on full train and mix with full-train CatBoost scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ranking.compare_neural import Preprocessor, Ranker, SearchData, predict_scores, train_ranker
from ranking.data import CANDIDATE_KEYS, SUBMISSION_TEST_DAYS, SUBMISSION_TRAIN_DAYS, read_candidate_scores, write_csv
from ranking.ensemble import blend_scores, normalize_within_search
from ranking.score_ensemble import (FEATURES67, MODEL_CONFIGURATIONS, _check_manifest, _file_hash, _read_days,
                                    combine_selected_scores, prepare_feature_cache, train_models)


CATBOOST_MODELS = tuple(name for name in MODEL_CONFIGURATIONS if name != "YetiRankClassic67")
NEURAL_MODELS = ("MLP", "DeepSets")
BLEND_WEIGHTS = {"CatBoost": 0.97, "MLP": 0.02, "DeepSets": 0.01}
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EPOCHS = 3
SEED = 42


def run(train_path: Path, test_path: Path, cache: Path, output: Path, threads: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("full-train neural rankers require CUDA")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    _check_manifest(train_path, test_path, cache, threads)
    prepare_feature_cache(train_path, test_path, cache)
    missing = [name for name in CATBOOST_MODELS if not (cache / f"{name}-scores.csv").is_file()]
    if missing:
        train_models(cache, missing, threads)
    else:
        print("Using five cached CatBoost predictions trained on days 0–4", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "catboost_manifest_sha256": _file_hash(cache / "manifest.json"),
        "catboost_scores_sha256": {name: _file_hash(cache / f"{name}-scores.csv") for name in CATBOOST_MODELS},
        "model_code_sha256": _file_hash(Path(__file__).with_name("compare_neural.py")),
        "train_days": list(SUBMISSION_TRAIN_DAYS), "test_days": list(SUBMISSION_TEST_DAYS),
        "features": FEATURES67, "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "blend_weights": BLEND_WEIGHTS,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("cached full-train configuration differs; choose a new output directory")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    test_frame = _read_days(cache, SUBMISSION_TEST_DAYS, [*CANDIDATE_KEYS, *FEATURES67]).sort_values(CANDIDATE_KEYS, ignore_index=True)
    keys = test_frame[CANDIDATE_KEYS]
    predictions = {name: read_candidate_scores(cache / f"{name}-scores.csv", keys, ["score"])["score"].to_numpy()
                   for name in CATBOOST_MODELS}
    catboost = combine_selected_scores(keys["search_id"], predictions)
    old_blend = cache / "ensemble-test-scores.csv"
    if old_blend.exists():
        saved = read_candidate_scores(old_blend, keys, ["score"])["score"].to_numpy()
        np.testing.assert_allclose(saved, catboost, rtol=1e-12, atol=1e-12)
        print("Full-train CatBoost blend reproduced", flush=True)
    del predictions

    neural_reports = {}
    pending = []
    for name in NEURAL_MODELS:
        path = output / f"{name}-scores.csv"
        if path.exists():
            scores = read_candidate_scores(path, keys, ["score"])["score"].to_numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"nonfinite cached scores for {name}")
            neural_reports[name] = json.loads((output / f"{name}.json").read_text(encoding="utf-8"))
            print(f"Using cached {name} full-train scores", flush=True)
        else:
            pending.append(name)
    if pending:
        train_frame = _read_days(cache, SUBMISSION_TRAIN_DAYS, [*CANDIDATE_KEYS, "target", *FEATURES67])
        train_frame = train_frame.sort_values(CANDIDATE_KEYS, ignore_index=True)
        print(f"Training on {len(train_frame)} full-train candidates; device {torch.cuda.get_device_name(device)}", flush=True)
        preprocessor = Preprocessor(train_frame)
        train = SearchData(train_frame, preprocessor, device)
        del train_frame
        test = SearchData(test_frame, preprocessor, device)
        del test_frame
        for name in pending:
            result, _ = train_ranker(name, train, None, preprocessor, EPOCHS, BATCH_SIZE, LEARNING_RATE,
                                      output, select_best=False, seed=SEED)
            checkpoint = torch.load(output / f"{name}.pt", map_location="cpu")
            model = Ranker(preprocessor.category_sizes, use_context=name == "DeepSets", **checkpoint["architecture"]).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            scores = predict_scores(model, test, BATCH_SIZE)
            if scores.shape != (len(keys),) or not np.isfinite(scores).all():
                raise ValueError(f"invalid test scores for {name}")
            neural_reports[name] = result
            (output / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            write_csv(keys.assign(score=scores), output / f"{name}-scores.csv")
            print(f"Saved {name}: {len(scores)} test candidates", flush=True)
            del model
        del train, test
        torch.cuda.empty_cache()

    neural = {name: read_candidate_scores(output / f"{name}-scores.csv", keys, ["score"])["score"].to_numpy()
              for name in NEURAL_MODELS}
    normalized = {name: normalize_within_search(keys["search_id"], scores) for name, scores in {"CatBoost": catboost, **neural}.items()}
    combined = blend_scores(normalized, BLEND_WEIGHTS)
    path = output / "ensemble-test-scores.csv"
    if path.exists():
        saved = read_candidate_scores(path, keys, ["score"])["score"].to_numpy()
        np.testing.assert_allclose(saved, combined, atol=1e-12, rtol=1e-12)
    else:
        write_csv(keys.assign(score=combined), path)
    report = {
        "train_days": list(SUBMISSION_TRAIN_DAYS), "test_days": list(SUBMISSION_TEST_DAYS),
        "test_candidates": len(keys), "test_searches": int(keys["search_id"].nunique()),
        "gpu": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda, "blend_weights": BLEND_WEIGHTS,
        "catboost_cache": str(cache), "catboost_models": list(CATBOOST_MODELS),
        "neural_reports": neural_reports, "scores": str(path),
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {len(keys)} final test scores to {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--catboost-cache", type=Path, default=Path("artifacts/ensemble-submission-v2"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ensemble-submission-v3"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    run(args.train, args.test, args.catboost_cache, args.output, args.threads)


if __name__ == "__main__":
    main()
