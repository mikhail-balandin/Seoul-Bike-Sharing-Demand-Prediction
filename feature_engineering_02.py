"""Финальный набор признаков почасового спроса на велопрокат."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from data_loading import load_prepared_data

TARGET_COLUMN = "Rented Bike Count"
WEATHER_COLUMNS = [
    "Temperature(°C)", "Humidity(%)", "Visibility (10m)",
    "Solar Radiation (MJ/m2)", "Rainfall(mm)", "Snowfall (cm)",
]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Строит одну схему столбцов для обучающих данных и отдельных часов."""
    features = data[WEATHER_COLUMNS].copy()
    features["Humidity(%)"] = features["Humidity(%)"].astype(float).replace(0, np.nan)
    features["IsRainy"] = data["Rainfall(mm)"].gt(0).astype("int8")
    features["IsHoliday"] = data["Holiday"].eq("Holiday").astype("int8")

    date = data["Date"].dt
    days_in_year = np.where(date.is_leap_year, 366, 365)
    angle = 2 * np.pi * (date.day_of_year - 1) / days_in_year
    features["Year_sin"] = np.sin(angle)
    features["Year_cos"] = np.cos(angle)

    # Фиксированные календарные категории известны и при прогнозе одного часа.
    features["Hour"] = pd.Categorical(data["Hour"], categories=range(24))
    features["DayOfWeek"] = pd.Categorical(date.day_of_week, categories=range(7))
    weekend_hour = data["Hour"].where(date.day_of_week >= 5, -1)
    features["Weekend_Hour"] = pd.Categorical(weekend_hour, categories=range(-1, 24))
    features = pd.get_dummies(features, dtype="int8")
    if TARGET_COLUMN in data:
        features[TARGET_COLUMN] = data[TARGET_COLUMN]
    return features


def with_median_imputation(*steps):
    """Запоминает медианы при fit и применяет их при predict."""
    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    return make_pipeline(imputer, *steps)


df = load_prepared_data()
operating_df = df.loc[df["Functioning Day"].eq("Yes")].sort_values(["Date", "Hour"])
feature_df = build_features(operating_df)
X = feature_df.drop(columns=TARGET_COLUMN)
y = feature_df[TARGET_COLUMN]


if __name__ == "__main__":
    print(f"Открытые часы: {len(operating_df)}")
    print(f"Размер X: {X.shape}, размер y: {y.shape}")
    print(f"Пропуски влажности до обучения: {X['Humidity(%)'].isna().sum()}")
    print(X.columns.tolist())
