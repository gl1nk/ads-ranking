import lightgbm
import numpy as np
import pandas as pd


def predict_lightgbm(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
    parameters: dict,
    iterations: int,
) -> tuple[np.ndarray, str]:
    """Train LambdaRank on contiguous searches and score the validation candidates."""
    search_ids = train["search_id"]
    if not search_ids.is_monotonic_increasing:
        raise ValueError("LightGBM training candidates must be sorted by search_id")
    group_sizes = train.groupby("search_id", sort=False).size().to_numpy()

    train_features = train[features].copy()
    validation_features = validation[features].copy()
    for column in categorical_features:
        train_features[column] = train_features[column].astype("category")
        validation_features[column] = pd.Categorical(
            validation_features[column], categories=train_features[column].cat.categories
        )

    dataset = lightgbm.Dataset(
        train_features,
        label=train["target"],
        group=group_sizes,
        categorical_feature=categorical_features,
    )
    try:
        model = lightgbm.train(parameters, dataset, num_boost_round=iterations)
        scores = model.predict(validation_features, num_threads=parameters["num_threads"])
    except lightgbm.basic.LightGBMError as error:
        raise ValueError(str(error)) from error
    return scores, lightgbm.__version__
