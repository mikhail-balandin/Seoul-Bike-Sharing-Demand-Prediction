"""Общие метрики качества прогноза спроса."""

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


PEAK_QUANTILE = 0.9


def score_predictions(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    """Посчитать RMSE, MAE, R² и RMSE по часам на уровне 90-го перцентиля спроса и выше."""
    peaks = actual >= np.quantile(actual, PEAK_QUANTILE)
    return {
        "rmse": root_mean_squared_error(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
        "peak_rmse": root_mean_squared_error(actual[peaks], predicted[peaks]),
        "validation_hours": len(actual),
    }
