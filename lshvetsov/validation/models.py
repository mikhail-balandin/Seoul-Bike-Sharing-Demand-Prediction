from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from ..data.features import CALENDAR_CATEGORIES


RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
LASSO_ALPHAS = (0.1, 1.0, 10.0, 100.0)
LASSO_MAX_ITER = 20_000
BOOSTING_GRID = {
    "max_iter": (180, 200),
    "max_leaf_nodes": (24, 31),
    "learning_rate": (0.05, 0.1),
}
BOOSTING_FIXED = {"min_samples_leaf": 20, "early_stopping": False, "random_state": 42}


class HourlyMedian(RegressorMixin, BaseEstimator):
    """Базовая модель спроса по часу суток и типу дня."""

    @staticmethod
    def _groups(features: pd.DataFrame) -> pd.MultiIndex:
        """Собрать ключи групп по часу и признаку выходного дня."""
        return pd.MultiIndex.from_arrays(
            [features["hour"], features["weekday"].ge(5)], names=["hour", "weekend"]
        )

    def fit(self, X: pd.DataFrame, y):
        """Запомнить медианы групп и общую медиану обучающей выборки."""
        target = pd.Series(np.asarray(y), index=self._groups(X))
        self.medians_ = target.groupby(level=["hour", "weekend"]).median()
        self.fallback_ = target.median()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Вернуть медиану группы, подставляя общую для незнакомых групп."""
        check_is_fitted(self)
        return self.medians_.reindex(self._groups(X)).fillna(self.fallback_).to_numpy()


class MedianResidualBoosting(RegressorMixin, BaseEstimator):
    """Прогноз спроса как почасовая медиана с поправкой регрессора."""

    def __init__(self, regressor: RegressorMixin):
        """Принять регрессор, который будет учиться на остатках."""
        self.regressor = regressor

    def fit(self, X: pd.DataFrame, y):
        """Оценить медианы на train и обучить регрессор на отклонениях от них."""
        median = HourlyMedian().fit(X, y)
        residuals = np.asarray(y) - median.predict(X)
        self.regressor_ = clone(self.regressor).fit(X, residuals)
        self.median_ = median
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Сложить прогноз медианной модели и прогноз поправки."""
        check_is_fitted(self)
        return self.median_.predict(X) + self.regressor_.predict(X)


def make_model(regressor: RegressorMixin, weather: tuple[str, ...]) -> RegressorMixin:
    """Собрать предобработку календаря и погоды вместе с выбранным регрессором."""
    residual_model = isinstance(regressor, MedianResidualBoosting)
    estimator = regressor.regressor if residual_model else regressor
    needs_dense_input = isinstance(estimator, HistGradientBoostingRegressor)
    preprocessing = ColumnTransformer(
        [
            (
                "calendar",
                OneHotEncoder(handle_unknown="ignore", sparse_output=not needs_dense_input),
                CALENDAR_CATEGORIES,
            ),
            ("numeric_calendar", "passthrough", ["is_holiday", "annual_sin", "annual_cos"]),
            ("weather", StandardScaler(), list(weather)),
        ]
    )
    pipeline = Pipeline([("preprocessing", preprocessing), ("model", clone(estimator))])
    return MedianResidualBoosting(pipeline) if residual_model else pipeline


def candidate_models() -> dict[str, RegressorMixin]:
    """Собрать кандидатов для сравнения, включая бустинг с поправкой к медиане."""
    candidates = {"linear": LinearRegression()}
    candidates.update({f"ridge_{alpha:g}": Ridge(alpha=alpha) for alpha in RIDGE_ALPHAS})
    candidates.update(
        {f"lasso_{alpha:g}": Lasso(alpha=alpha, max_iter=LASSO_MAX_ITER) for alpha in LASSO_ALPHAS}
    )
    for iterations, leaves, rate in product(*BOOSTING_GRID.values()):
        settings = dict(zip(BOOSTING_GRID, (iterations, leaves, rate)))
        boosting = HistGradientBoostingRegressor(**settings, **BOOSTING_FIXED)
        suffix = f"{iterations}_{leaves}_{rate:g}"
        candidates[f"hgb_{suffix}"] = boosting
        candidates[f"median_hgb_{suffix}"] = MedianResidualBoosting(boosting)
    return candidates


def model_parameters(estimator: RegressorMixin) -> dict[str, int | float | bool]:
    """Выбрать значимые параметры модели для записи в таблицу сравнения."""
    if isinstance(estimator, MedianResidualBoosting):
        estimator = estimator.regressor
    params = estimator.get_params()
    if isinstance(estimator, HistGradientBoostingRegressor):
        return {key: params[key] for key in (*BOOSTING_GRID, *BOOSTING_FIXED)}
    if isinstance(estimator, Ridge):
        return {"alpha": params["alpha"], "fit_intercept": params["fit_intercept"]}
    if isinstance(estimator, Lasso):
        return {key: params[key] for key in ("alpha", "fit_intercept", "max_iter")}
    return {"fit_intercept": params["fit_intercept"]}
