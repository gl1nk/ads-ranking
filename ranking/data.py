from pathlib import Path

import pandas as pd


DEVELOPMENT_SPLIT = ((0, 1), 3)
FINAL_SPLIT = ((0, 1, 2), 4)

_LABEL_COLUMNS = {
    "search_id": "string",
    "item_id": "string",
    "day": "int64",
    "target": "int64",
}


def load_labeled_days(
    path: Path, days: tuple[int, ...], feature_dtypes: dict[str, str]
) -> pd.DataFrame:
    """Read the selected days and reject searches that span their boundaries."""
    dtypes = {**_LABEL_COLUMNS, **feature_dtypes}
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
            selected.append(chunk.loc[in_days])
            other_searches.update(chunk.loc[~in_days, "search_id"].unique())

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
    train = data.loc[data["day"].isin(train_days)].sort_values(["search_id", "item_id"])
    validation = data.loc[data["day"].eq(validation_day)]
    return train, validation
