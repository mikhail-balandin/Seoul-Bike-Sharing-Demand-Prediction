"""Разбиение по датам и метрики проекта."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
BOOSTING_DEFAULTS = {"min_samples_leaf": 20, "early_stopping": False}


def split_by_date(
    dates: pd.Series, day_off: pd.Series, random_state: int = RANDOM_STATE,
) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Возвращает индексы строк train / validation / test в пропорции 60/20/20 по датам."""
    day_types = day_off.groupby(dates).first()
    train, remaining = train_test_split(
        day_types.index, test_size=0.4, stratify=day_types, random_state=random_state,
    )
    validation, test = train_test_split(
        remaining, test_size=0.5, stratify=day_types.loc[remaining], random_state=random_state,
    )
    return tuple(dates.index[dates.isin(part)] for part in (train, validation, test))


def calculate_metrics(y_true, predictions) -> dict[str, float]:
    """Считает ошибки в арендах за час. Положительный Bias означает занижение."""
    actual = np.asarray(y_true)
    predicted = np.asarray(predictions)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "Bias": float(np.mean(actual - predicted)),
    }
