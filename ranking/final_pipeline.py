"""Reproduce the selected causal or offline batch ensemble from local data."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ranking.context_experiment import BASE_CACHE, WORK
from ranking.research_blend import assemble


MODELS = {
    "test-qsm-causal-depth4-800": ("all-plus", "QuerySoftMax", "raw", 4, 800, 254, 10, True),
    "test-multi-causal-600": ("all-plus", "MultiClass", "raw", 6, 600, 254, 10, False),
    "test-qsm-current-idcg-650": ("current", "QuerySoftMax", "idcg", 6, 650, 128, 3, True),
    "test-qsm-batch-plus-depth4-1100": ("batch-plus", "QuerySoftMax", "idcg", 4, 1100, 254, 10, True),
    "test-pair-causal-rich-650": ("all-plus", "PairLogit", "raw", 6, 650, 254, 10, True),
    "test-qsm-batch-all-idcg-650": ("batch-all", "QuerySoftMax", "idcg", 6, 650, 254, 3, True),
    "test-qsm-batch-dynamics-active-600": ("batch-dynamics", "QuerySoftMax", "idcg", 6, 600, 254, 10, True),
}


def run_module(name: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", name, *args], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("causal", "slices"), required=True)
    args = parser.parse_args()
    config = json.loads(Path(f"configs/{args.variant}.json").read_text(encoding="utf-8"))
    run_module("ranking.score_ensemble", "--work-dir", str(BASE_CACHE), "--prepare-only")
    for component in config["components"]:
        path = Path(component["path"])
        if path.exists():
            continue
        name = path.parent.name
        if name == "ensemble-submission-v3":
            run_module("ranking.prepare_neural_submission")
            continue
        features, loss, target, depth, trees, borders, l2, active = MODELS[name]
        days = ["0", "1", "2", "3", "4"] if active else ["3", "4"]
        options = ["--active-only", "--recent-weight", "2.5"] if active else []
        run_module("ranking.context_experiment", "--name", name, "--features", features,
                   "--loss", loss, "--target", target, "--depth", str(depth), "--trees", str(trees),
                   "--borders", str(borders), "--l2", str(l2), "--train-days", *days,
                   "--validation-days", "8", "9", "10", "11", "12", "--eval-shards", "1", "--checkpoints", *options)
    suffix = "batch_slices" if args.variant == "slices" else "causal"
    scores = WORK / f"test-{suffix}-blend.csv"
    if not scores.exists():
        assemble(config, scores)
    directory = WORK / f"final-{suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    submission, packed = directory / "submission.csv", directory / "submission-top10.txt"
    if not submission.exists():
        run_module("ranking.submission", "--scores", str(scores), "--output", str(submission))
    if not packed.exists():
        subprocess.run([sys.executable, "data/pack_submission.py", str(submission), "--candidates", "data/test.csv.gz",
                        "--output", str(packed)], check=True)
    print(packed)


if __name__ == "__main__":
    main()
