"""Разбиение по дням и сравнение моделей на одних и тех же фолдах."""

import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from features import SEASONS, TARGET_COLUMN, is_day_off


def season_plan():
    end = pd.to_datetime(["2018-02-28", "2018-05-31", "2018-08-31", "2018-11-30"])
    return pd.DataFrame({"Season": SEASONS, "test_start": end - pd.Timedelta(days=13), "end": end})


def test_mask(dates):
    test = pd.Series(False, index=dates.index)
    for period in season_plan().itertuples():
        test |= dates.between(period.test_start, period.end)

    return test


def annual_protocol(data):
    dates = data["Date"]
    test = test_mask(dates)
    daily = data.loc[~test].drop_duplicates("Date").sort_values("Date")
    groups = daily["Seasons"] + "_" + is_day_off(daily).astype(str)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for number, (train, valid) in enumerate(splitter.split(daily, groups), 1):
        folds.append({
            "fold": number,
            "train": data.index[dates.isin(daily.iloc[train]["Date"])],
            "valid": data.index[dates.isin(daily.iloc[valid]["Date"])],
        })
    return {"development": data.index[~test], "test": data.index[test], "folds": folds}


def cv_data(data):
    """Сначала делим полные дни, потом оставляем только открытые часы."""
    split = annual_protocol(data)
    dev = data.loc[split["development"]]
    opened = dev[dev["Functioning Day"] == "Yes"]
    folds = [(np.flatnonzero(opened.index.isin(f["train"])),
              np.flatnonzero(opened.index.isin(f["valid"]))) for f in split["folds"]]
    return opened, folds


def calculate_metrics(actual, predicted):
    return {
        "RMSE": root_mean_squared_error(actual, predicted),
        "MAE": mean_absolute_error(actual, predicted),
        "Bias": np.mean(np.asarray(actual) - np.asarray(predicted)),
    }


def grid_scores(model, grid, X, data, folds):
    """Подбор по среднему четырёх сезонных RMSE. Индексы X и data совпадают."""
    assert X.index.equals(data.index)
    seasons = data["Seasons"]

    def score(estimator, x, y):
        predicted = estimator.predict(x).clip(0)
        errors = (y - predicted) ** 2
        sums = errors.groupby(seasons.loc[y.index]).sum()
        return {**calculate_metrics(y, predicted), **sums.to_dict()}

    search = GridSearchCV(model, grid, cv=folds, scoring=score, refit=False,
                          return_train_score=True, n_jobs=4, error_score="raise")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        search.fit(X, data[TARGET_COLUMN])
    results = pd.DataFrame(search.cv_results_)
    table = results[["params"]].copy()
    # Для каждого сезона складываем квадраты ошибок всех фолдов до извлечения корня.
    for season in SEASONS:
        sse = sum(results[f"split{i}_test_{season}"] for i in range(len(folds)))
        table[season] = np.sqrt(sse / seasons.eq(season).sum())
    table["RMSE"] = table[SEASONS].mean(axis=1)
    table["CV_mean"] = results["mean_test_RMSE"]
    table["CV_std"] = results["std_test_RMSE"]
    table["MAE"] = results["mean_test_MAE"]
    table["Train"] = results["mean_train_RMSE"]
    table["Gap"] = table["CV_mean"] - table["Train"]
    return table


class DemandPipeline(Pipeline):
    """При закрытом прокате аренды равны нулю."""

    def predict(self, X):
        opened = X["Functioning Day"].eq("Yes")
        result = np.zeros(len(X))
        if opened.any():
            result[opened] = super().predict(X.loc[opened]).clip(0)
        return result
