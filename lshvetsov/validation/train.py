import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.metrics import root_mean_squared_error

from ..data import TARGET, load_hourly_data
from ..data.features import FEATURE_SETS, build_features
from ..data.splits import (
    MEMBERSHIP_FILE, ROLLING, VALIDATION_MODELS_FILE, make_splits, split_membership, validation_file,
)
from ..evaluation.metrics import score_predictions
from ..paths import RESULTS_DIR
from .models import HourlyMedian, candidate_models, make_model, model_parameters


def baseline_predict(train: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
    """Посчитать медианы на train и спрогнозировать часы из второй выборки."""
    model = HourlyMedian().fit(build_features(train, ()), train[TARGET])
    return model.predict(build_features(validation, ()))


def summarize_folds(
    actual: dict[str, np.ndarray], predictions: dict[str, np.ndarray]
) -> dict[str, float | int]:
    """Свести прогнозы всех фолдов в общие метрики и показать RMSE каждого фолда."""
    summary = score_predictions(
        np.concatenate(list(actual.values())),
        np.concatenate([predictions[name] for name in actual]),
    )
    if len(actual) > 1:
        for period, observed in actual.items():
            summary[f"rmse_{period}"] = root_mean_squared_error(observed, predictions[period])
    return summary


def evaluate_scheme(
    folds: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    *,
    retained: dict[str, tuple[str, RegressorMixin]] | None = None,
) -> pd.DataFrame:
    """Оценить кандидатов по фолдам и при необходимости сохранить обученных победителей."""
    if retained is not None and len(folds) != 1:
        raise ValueError("A fitted winner can only be retained for a single validation split.")
    actual = {name: check[TARGET].to_numpy() for name, (_, check) in folds.items()}
    baseline = {
        name: baseline_predict(train, check) for name, (train, check) in folds.items()
    }
    rows = [
        {
            "feature_set": "baseline",
            "algorithm": "HourlyMedian",
            "configuration": "baseline",
            "parameters": "{}",
            **summarize_folds(actual, baseline),
        }
    ]
    candidates = candidate_models()
    for feature_set, weather in FEATURE_SETS.items():
        best_key = (float("inf"), "")
        feature_folds = {
            name: (build_features(train, weather), train[TARGET], build_features(check, weather))
            for name, (train, check) in folds.items()
        }
        for configuration, estimator in candidates.items():
            predictions = {}
            for name, (train_features, target, valid_features) in feature_folds.items():
                model = make_model(estimator, weather)
                model.fit(train_features, target)
                predictions[name] = model.predict(valid_features).clip(min=0)
            metrics = summarize_folds(actual, predictions)
            key = (float(metrics["rmse"]), configuration)
            if retained is not None and key < best_key:
                best_key = key
                retained[feature_set] = (configuration, model)
            rows.append(
                {
                    "feature_set": feature_set,
                    "algorithm": type(estimator).__name__,
                    "configuration": configuration,
                    "parameters": json.dumps(model_parameters(estimator)),
                    **metrics,
                }
            )
    return pd.DataFrame(rows).sort_values(["rmse", "configuration"], ignore_index=True)


def write_scores(data: pd.DataFrame, path: Path) -> None:
    """Записать таблицу в CSV с одинаковой точностью и переводами строк."""
    data.to_csv(path, index=False, float_format="%.8f", lineterminator="\n")


def main() -> None:
    """Подобрать модели в каждой схеме и сохранить метрики и состав выборок."""
    parser = argparse.ArgumentParser(description="Select models using validation hours in each split.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    splits = make_splits(load_hourly_data())
    winners = {}
    results = {}
    for scheme, split in splits.items():
        retained = {} if scheme != ROLLING else None
        results[scheme] = evaluate_scheme(split.folds, retained=retained)
        if retained is not None:
            winners[scheme] = retained
        print(f"{scheme} — {len(results[scheme])} configurations validated", flush=True)

    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for scheme, scores in results.items():
        write_scores(scores, args.output_dir / validation_file(scheme))
    write_scores(split_membership(splits), args.output_dir / MEMBERSHIP_FILE)
    joblib.dump(winners, models_dir / VALIDATION_MODELS_FILE, compress=3)


if __name__ == "__main__":
    main()
