"""Общие преобразования и модели для сравнительных экспериментов в ноутбуках."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data_loading import load_prepared_data
from features import TARGET_COLUMN, WEATHER_COLUMNS, build_features, with_median_imputation
from modeling_utils import BOOSTING_DEFAULTS, RANDOM_STATE


def load_experiment_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    raw = load_prepared_data()
    operating = raw.loc[raw["Functioning Day"].eq("Yes")].sort_values(["Date", "Hour"])
    return operating, build_features(operating), operating[TARGET_COLUMN]


def predict_hourly_median(train: pd.DataFrame, target: pd.Series, evaluation: pd.DataFrame):
    medians = train.assign(rentals=target).groupby(["Hour", "day_off"])["rentals"].median()
    keys = pd.MultiIndex.from_frame(evaluation[["Hour", "day_off"]])
    return medians.reindex(keys, fill_value=target.median()).to_numpy()


def ridge_pipeline(columns, *, alpha: float):
    continuous = ["Year_sin", "Year_cos", *WEATHER_COLUMNS, "IsRainy"]
    numeric = [column for column in continuous if column in columns]
    scale = ColumnTransformer([("numeric", StandardScaler(), numeric)], remainder="passthrough")
    return with_median_imputation(scale, Ridge(alpha=alpha))


def boosting_pipeline(*, max_iter: int, learning_rate: float, max_leaf_nodes: int, random_state: int = RANDOM_STATE):
    params = BOOSTING_DEFAULTS | {
        "max_iter": max_iter,
        "learning_rate": learning_rate,
        "max_leaf_nodes": max_leaf_nodes,
        "random_state": random_state,
    }
    return with_median_imputation(HistGradientBoostingRegressor(**params))
