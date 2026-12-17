import pandas as pd


def pctr_rank(candidates: pd.DataFrame) -> pd.Series:
    """Return each candidate's descending pctr rank within its search."""
    return candidates.groupby("search_id", sort=False)["pctr"].rank(
        ascending=False, method="min"
    )


def price_to_search_median(candidates: pd.DataFrame) -> pd.Series:
    """Divide each price by its search's median when the median is positive."""
    median = candidates.groupby("search_id", sort=False)["price"].transform("median")
    return candidates["price"] / median.where(median > 0)
