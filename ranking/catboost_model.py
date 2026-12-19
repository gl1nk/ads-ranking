import pandas as pd
from catboost import Pool

from ranking.features import CATEGORICAL_FEATURES


DEFAULT_ITERATIONS = 150
DEFAULT_LEARNING_RATE = 0.1
YETIRANK_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"


def catboost_parameters(
    iterations: int, threads: int, *, learning_rate: float = DEFAULT_LEARNING_RATE, task_type: str = "CPU",
) -> dict:
    return {
        "iterations": iterations,
        "depth": 6,
        "learning_rate": learning_rate,
        "one_hot_max_size": 10,
        "random_seed": 42,
        "thread_count": threads,
        "task_type": task_type,
        "boosting_type": "Plain",
        "allow_writing_files": False,
        **({"devices": "0", "border_count": 254} if task_type == "GPU" else {}),
    }


def training_pool(train: pd.DataFrame, features: list[str], threads: int) -> Pool:
    if not train["target"].isin([0, 1, 3]).all():
        raise ValueError("training target must be one of 0, 1, 3")
    return Pool(
        train[features],
        label=train["target"],
        group_id=train["search_id"],
        cat_features=CATEGORICAL_FEATURES,
        thread_count=threads,
    )


def prediction_pool(candidates: pd.DataFrame, features: list[str], threads: int) -> Pool:
    return Pool(candidates[features], cat_features=CATEGORICAL_FEATURES, thread_count=threads)
