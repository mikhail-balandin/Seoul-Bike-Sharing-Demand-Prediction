"""Сравнение древесных моделей и оценка лучшей на отложенном test."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from data_loading import load_prepared_data
from features import TARGET_COLUMN, build_features, is_day_off, with_median_imputation
from modeling_utils import BOOSTING_DEFAULTS, RANDOM_STATE, calculate_metrics, split_by_date

MODEL_PARAMS = {
    "HistGradientBoosting": {
        **BOOSTING_DEFAULTS,
        "max_iter": 200,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "random_state": RANDOM_STATE,
    },
    "DecisionTree": {
        "min_samples_leaf": 10,
        "random_state": RANDOM_STATE,
    },
    "RandomForest": {
        "n_estimators": 300,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    },
}


def fit_model(data: pd.DataFrame, model_name: str = "HistGradientBoosting") -> Pipeline:
    """Обучает выбранную модель на погоде и спросе в открытые часы."""
    if model_name not in MODEL_PARAMS:
        raise ValueError(f"Неизвестная модель: {model_name}. Доступны: {', '.join(MODEL_PARAMS)}")

    regressors = {
        "HistGradientBoosting": HistGradientBoostingRegressor,
        "DecisionTree": DecisionTreeRegressor,
        "RandomForest": RandomForestRegressor,
    }
    operating = data.loc[data["Functioning Day"].eq("Yes")]
    model = with_median_imputation(regressors[model_name](**MODEL_PARAMS[model_name]))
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
    """Выбирает модель по validation, переобучает её на train+validation и оценивает на test."""
    operating = data.loc[data["Functioning Day"].eq("Yes")].sort_values(["Date", "Hour"])
    train, validation, test = split_by_date(operating["Date"], is_day_off(operating))

    validation_metrics = {}
    for model_name in MODEL_PARAMS:
        model = fit_model(operating.loc[train], model_name)
        predictions = predict_demand(model, operating.loc[validation])
        validation_metrics[model_name] = calculate_metrics(
            operating.loc[validation, TARGET_COLUMN], predictions,
        )

    validation_report = pd.DataFrame.from_dict(validation_metrics, orient="index")
    best_model = validation_report["RMSE"].idxmin()
    model = fit_model(operating.loc[train.union(validation).sort_values()], best_model)
    evaluation = operating.loc[test].copy()
    evaluation["prediction"] = predict_demand(model, evaluation)
    evaluation.attrs["model_name"] = best_model
    evaluation.attrs["validation_metrics"] = validation_report
    return evaluation


def main() -> None:
    evaluation = evaluate_model(load_prepared_data())
    print("Метрики на validation:")
    print(evaluation.attrs["validation_metrics"].round(2).to_string())
    print(f"\nВыбрана модель: {evaluation.attrs['model_name']}")
    print(f"Тест: {evaluation['Date'].nunique()} дат, {len(evaluation)} открытых часов.")
    for metric, value in calculate_metrics(evaluation[TARGET_COLUMN], evaluation["prediction"]).items():
        print(f"{metric}: {value:.2f}")


if __name__ == "__main__":
    main()
