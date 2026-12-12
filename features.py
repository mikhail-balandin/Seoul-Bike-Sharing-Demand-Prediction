"""Календарные и погодные признаки почасового спроса."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

TARGET_COLUMN = "Rented Bike Count"
WEATHER_COLUMNS = [
    "Temperature(°C)",
    "Humidity(%)",
    "Visibility (10m)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]


def is_day_off(data: pd.DataFrame) -> pd.Series:
    """Объединяет выходные и праздники в одну календарную группу."""
    return data["Date"].dt.day_of_week.ge(5) | data["Holiday"].eq("Holiday")


def build_calendar_features(data: pd.DataFrame) -> pd.DataFrame:
    """Возвращает фиксированную схему признаков без погодных измерений."""
    date = data["Date"].dt
    days_in_year = np.where(date.is_leap_year, 366, 365)
    angle = 2 * np.pi * (date.day_of_year - 1) / days_in_year
    features = pd.DataFrame(
        {"Year_sin": np.sin(angle), "Year_cos": np.cos(angle)}, index=data.index,
    )
    features["Hour"] = pd.Categorical(data["Hour"], categories=range(24))
    features["DayOfWeek"] = pd.Categorical(date.day_of_week, categories=range(7))
    day_off_hour = data["Hour"].where(is_day_off(data), -1)
    features["DayOff_Hour"] = pd.Categorical(day_off_hour, categories=range(-1, 24))
    return pd.get_dummies(features, dtype="int8")


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Строит одну схему признаков для обучения и прогноза."""
    weather = data[WEATHER_COLUMNS].copy()
    humidity = weather["Humidity(%)"].astype(float)
    weather["Humidity(%)"] = humidity.mask(humidity.eq(0))
    weather["IsRainy"] = weather["Rainfall(mm)"].gt(0).astype("int8")
    return weather.join(build_calendar_features(data))


def with_median_imputation(*steps):
    """Вычисляет медианы на обучающей выборке и применяет их при прогнозе."""
    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    return make_pipeline(imputer, *steps)
