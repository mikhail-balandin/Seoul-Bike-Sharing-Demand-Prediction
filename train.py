"""Обучение и оценка бустинга с календарём и погодой."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from data_loading import load_prepared_data
from features import TARGET_COLUMN, build_features, is_day_off, with_median_imputation
from modeling_utils import BOOSTING_DEFAULTS, RANDOM_STATE, calculate_metrics, split_by_date

BOOSTING_PARAMS = {
    **BOOSTING_DEFAULTS,
    "max_iter": 200,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "random_state": RANDOM_STATE,
}


def fit_model(data: pd.DataFrame) -> Pipeline:
    """Обучает бустинг на фактической погоде и спросе в открытые часы."""
    operating = data.loc[data["Functioning Day"].eq("Yes")]
    model = with_median_imputation(HistGradientBoostingRegressor(**BOOSTING_PARAMS))
    return model.fit(build_features(operating), operating[TARGET_COLUMN])


def predict_demand(model: Pipeline, data: pd.DataFrame) -> pd.Series:
    """Оценивает спрос по календарю и погоде, возвращая ноль на закрытых часах."""
    operating = data["Functioning Day"].eq("Yes")
    predictions = pd.Series(0.0, index=data.index, name="prediction")
    if operating.any():
        predicted = model.predict(build_features(data.loc[operating]))
        predictions.loc[operating] = predicted.clip(0)
    return predictions


def evaluate_model(data: pd.DataFrame) -> pd.DataFrame:
    """Обучает модель на train и validation и возвращает прогнозы открытых часов test."""
    operating = data.loc[data["Functioning Day"].eq("Yes")].sort_values(["Date", "Hour"])
    train, validation, test = split_by_date(operating["Date"], is_day_off(operating))
    model = fit_model(operating.loc[train.union(validation).sort_values()])
    evaluation = operating.loc[test].copy()
    evaluation["prediction"] = predict_demand(model, evaluation)
    return evaluation


def main() -> None:
    evaluation = evaluate_model(load_prepared_data())
    print(f"Тест: {evaluation['Date'].nunique()} дат, {len(evaluation)} открытых часов.")
    for metric, value in calculate_metrics(evaluation[TARGET_COLUMN], evaluation["prediction"]).items():
        print(f"{metric}: {value:.2f}")


if __name__ == "__main__":
    main()
