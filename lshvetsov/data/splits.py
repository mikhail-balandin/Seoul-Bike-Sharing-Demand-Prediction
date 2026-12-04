"""Три схемы разбиения открытых часов для подбора и тестирования моделей."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import RANDOM_SPLIT_SEED, TIMESTAMP, VALIDATION_SCHEMES, split_operating_hours


ROLLING = "rolling_cv"
MONTHLY = "monthly_80_10_10"
RANDOM = "random_80_10_10"
SCHEME_LABELS = {
    ROLLING: "Временные фолды",
    MONTHLY: "Случайное 80/10/10 внутри месяца",
    RANDOM: "Случайное 80/10/10 по году",
}
MEMBERSHIP_FILE = "split_membership.csv"
TEST_METRICS_FILE = "test_metrics.csv"
TEST_PREDICTIONS_FILE = "test_predictions.csv"
VALIDATION_MODELS_FILE = "validation_winners.joblib"


@dataclass(frozen=True)
class EvaluationSplit:
    """Фолды подбора, выборка для финального обучения и отложенный тест."""

    folds: dict[str, tuple[pd.DataFrame, pd.DataFrame]]
    final_train: pd.DataFrame
    test: pd.DataFrame


def make_splits(hourly: pd.DataFrame) -> dict[str, EvaluationSplit]:
    """Подготовить три разбиения на часах, когда прокат работал."""
    opened = hourly.loc[hourly["Functioning Day"].eq("Yes")].sort_values(TIMESTAMP)
    return {
        ROLLING: split_by_time(opened),
        MONTHLY: split_randomly_by_month(opened),
        RANDOM: split_randomly_by_year(opened),
    }


def split_by_time(opened: pd.DataFrame) -> EvaluationSplit:
    """Отложить последние 10% отсортированных часов, а на предыдущих построить фолды."""
    count = holdout_hours(len(opened))
    if count == 0:
        raise ValueError("The time-based scheme requires a test period.")
    development, test = opened.iloc[:-count], opened.iloc[-count:]

    # Строим фолды внутри development: последнее окно обрезается перед тестом.
    folds = {
        period.name: split_operating_hours(development, period)
        for period in VALIDATION_SCHEMES[ROLLING]
    }
    return EvaluationSplit(folds=folds, final_train=development, test=test)


def split_randomly_by_month(opened: pd.DataFrame) -> EvaluationSplit:
    """Перемешать часы отдельно в каждом месяце и объединить части 80/10/10."""
    months = opened[TIMESTAMP].dt.strftime("%Y-%m")
    monthly_groups = (group for _, group in opened.groupby(months, sort=True))
    return _split_random_groups(opened, monthly_groups)


def split_randomly_by_year(opened: pd.DataFrame) -> EvaluationSplit:
    """Перемешать все часы года вместе и выделить части 80/10/10."""
    return _split_random_groups(opened, (opened,))


def holdout_hours(count: int) -> int:
    """Вернуть 10% от числа часов с округлением половин вверх."""
    return (count + 5) // 10


def _split_random_groups(
    opened: pd.DataFrame,
    groups: Iterable[pd.DataFrame],
) -> EvaluationSplit:
    """Выделить из каждой группы по 10% на валидацию и тест, а остаток — на обучение."""
    rng = np.random.default_rng(RANDOM_SPLIT_SEED)
    training, validation, test = [], [], []
    for group in groups:
        count = holdout_hours(len(group))
        if count == 0 or 2 * count >= len(group):
            raise ValueError("Each group needs open hours for train, validation and test.")
        shuffled = rng.permutation(group.index)
        validation.extend(shuffled[:count])
        test.extend(shuffled[count:2 * count])
        training.extend(shuffled[2 * count:])
    # Сохраняем порядок исходных индексов внутри уже выбранных частей.
    train_hours = opened.loc[sorted(training)]
    validation_hours = opened.loc[sorted(validation)]
    test_hours = opened.loc[sorted(test)]
    return EvaluationSplit(
        folds={"holdout": (train_hours, validation_hours)},
        final_train=train_hours,
        test=test_hours,
    )


def split_membership(splits: dict[str, EvaluationSplit]) -> pd.DataFrame:
    """Построить таблицу назначения каждого часа для сверки подбора и тестирования."""
    rolling = splits[ROLLING]
    hours = pd.concat([rolling.final_train[TIMESTAMP], rolling.test[TIMESTAMP]])
    table = hours.to_frame()
    for scheme, split in splits.items():
        table[scheme] = "train"
        table.loc[split.test.index, scheme] = "test"
        if scheme != ROLLING:
            table.loc[split.folds["holdout"][1].index, scheme] = "validation"
    # Часы временной валидации входят в final_train, поэтому фолд отмечаем отдельно.
    table["rolling_validation_fold"] = ""
    for period, (_, validation) in rolling.folds.items():
        table.loc[validation.index, "rolling_validation_fold"] = period
    return table.reset_index(drop=True)


def validation_file(scheme: str) -> str:
    """Вернуть имя CSV с результатами подбора для данной схемы."""
    return f"validation_{scheme}.csv"
