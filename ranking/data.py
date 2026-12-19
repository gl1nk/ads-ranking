from pathlib import Path

import pandas as pd


DEVELOPMENT_SPLIT = ((0, 1), 3)
FINAL_SPLIT = ((0, 1, 2), 4)
SUBMISSION_TRAIN_DAYS = (0, 1, 2, 3, 4)
SUBMISSION_TEST_DAYS = (8, 9, 10, 11, 12)

CANDIDATE_KEYS = ["search_id", "item_id"]
_CANDIDATE_DTYPES = {
    "search_id": "string",
    "item_id": "string",
    "day": "int64",
}


def load_labeled_days(
    path: Path, days: tuple[int, ...], feature_dtypes: dict[str, str],
    *, allow_extra_days: bool = True,
) -> pd.DataFrame:
    """Read the selected days and reject searches that span their boundaries."""
    return _load_candidate_days(
        path, days, {**feature_dtypes, "target": "int64"}, allow_extra_days=allow_extra_days
    )


def load_unlabeled_days(
    path: Path, days: tuple[int, ...], feature_dtypes: dict[str, str]
) -> pd.DataFrame:
    """Keep the original candidate order and require exactly the expected test days."""
    return _load_candidate_days(path, days, feature_dtypes, allow_extra_days=False)


def _load_candidate_days(
    path: Path, days: tuple[int, ...], feature_dtypes: dict[str, str],
    *, allow_extra_days: bool,
) -> pd.DataFrame:
    dtypes = {**_CANDIDATE_DTYPES, **feature_dtypes}
    missing_values = {
        name: [""] for name, dtype in feature_dtypes.items()
        if dtype == "float64" and name != "pctr"
    }
    selected = []
    other_searches = set()
    with pd.read_csv(
        path,
        usecols=list(dtypes),
        dtype={name: dtype for name, dtype in dtypes.items() if name != "pctr"},
        converters={"pctr": float},
        keep_default_na=False,
        na_values=missing_values,
        chunksize=200_000,
    ) as chunks:
        for chunk in chunks:
            in_days = chunk["day"].isin(days)
            if allow_extra_days:
                selected.append(chunk.loc[in_days])
                other_searches.update(chunk.loc[~in_days, "search_id"].unique())
            else:
                if not in_days.all():
                    extra_days = sorted(chunk.loc[~in_days, "day"].unique().tolist())
                    raise ValueError(f"{path.name} contains unexpected days: {extra_days}")
                selected.append(chunk)

    data = pd.concat(selected, ignore_index=True)
    missing_days = sorted(set(days).difference(data["day"].unique()))
    if missing_days:
        raise ValueError(f"days with no candidates: {missing_days}")
    search_days = data[["search_id", "day"]].drop_duplicates()
    if search_days["search_id"].duplicated().any() or other_searches.intersection(
        search_days["search_id"]
    ):
        raise ValueError("some selected searches occur on multiple days")
    return data


def split_labeled_days(
    data: pd.DataFrame, train_days: tuple[int, ...], validation_day: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition checked data and keep training rows grouped by search."""
    train = data.loc[data["day"].isin(train_days)].sort_values(CANDIDATE_KEYS)
    validation = data.loc[data["day"].eq(validation_day)]
    return train, validation


def write_csv(data: pd.DataFrame, output: Path) -> None:
    """Write a new CSV and remove an incomplete file if serialization fails."""
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            data.to_csv(stream, index=False)
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def read_score_table(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read exact score columns with unique, nonempty candidate keys."""
    scores = pd.read_csv(
        path, dtype={key: "string" for key in CANDIDATE_KEYS}, keep_default_na=False,
        converters={column: lambda value: float(value) if value else float("nan") for column in columns},
    )
    if list(scores.columns) != [*CANDIDATE_KEYS, *columns]:
        raise ValueError(f"{path} must contain exactly the expected candidate keys and score columns")
    if scores[CANDIDATE_KEYS].eq("").any().any() or scores.duplicated(CANDIDATE_KEYS).any():
        raise ValueError(f"{path} contains missing or duplicate keys")
    return scores


def read_candidate_scores(path: Path, candidates: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Align cached scores to complete candidate keys and their original row order."""
    scores = read_score_table(path, columns)
    if len(scores) != len(candidates):
        raise ValueError(f"{path} must contain exactly the expected candidate pairs")
    ordered = candidates[CANDIDATE_KEYS].merge(
        scores, on=CANDIDATE_KEYS, how="left", sort=False, validate="one_to_one", indicator=True,
    )
    if not ordered["_merge"].eq("both").all():
        raise ValueError(f"{path} candidate keys do not match")
    return ordered[columns].set_axis(candidates.index)
