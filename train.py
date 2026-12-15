"""Обучение и сохранение бустинга с параметрами из ноутбука 04."""

import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from data_loading import PROJECT_ROOT, load_prepared_data
from features import TARGET_COLUMN, build_features
from modeling_utils import DemandPipeline, annual_protocol

MODEL_PATH = PROJECT_ROOT / "artifacts" / "demand_model.joblib"
PARAMS = {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31}


def train_model(data):
    train = data.loc[annual_protocol(data)["development"]]
    train = train[train["Functioning Day"] == "Yes"]
    model = DemandPipeline([
        ("features", FunctionTransformer(build_features)),
        ("imputer", SimpleImputer(strategy="median")),
        ("boosting", HistGradientBoostingRegressor(**PARAMS, early_stopping=False, random_state=42)),
    ])
    with threadpool_limits(limits=1):
        model.fit(train.drop(columns=[TARGET_COLUMN, "Seasons"]), train[TARGET_COLUMN])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    return model


if __name__ == "__main__":
    train_model(load_prepared_data())
    print("Модель сохранена в", MODEL_PATH.name)
