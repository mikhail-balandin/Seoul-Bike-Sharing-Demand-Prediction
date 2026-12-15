"""Признаки для почасового прогноза спроса."""

import numpy as np
import pandas as pd

TARGET_COLUMN = "Rented Bike Count"
WEATHER_COLUMNS = [
    "Temperature(°C)", "Humidity(%)", "Visibility (10m)",
    "Solar Radiation (MJ/m2)", "Rainfall(mm)", "Snowfall (cm)",
]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]


def is_day_off(data):
    return data["Date"].dt.day_of_week.ge(5) | data["Holiday"].eq("Holiday")


def season_for_dates(dates):
    return ((dates.dt.month % 12) // 3).map(dict(enumerate(SEASONS))).rename("Season")


def calendar_features(data):
    date, hour = data["Date"], data["Hour"]
    days = np.where(date.dt.is_leap_year, 366, 365)
    angle = 2 * np.pi * (date.dt.day_of_year - 1) / days

    # Фиксируем все категории, чтобы прогноз работал и для одного часа.
    fields = pd.DataFrame(index=data.index)
    fields["Hour"] = pd.Categorical(hour, categories=range(24))
    fields["DayOfWeek"] = pd.Categorical(date.dt.day_of_week, categories=range(7))
    fields["DayOff_Hour"] = pd.Categorical(hour.where(is_day_off(data), -1), categories=range(-1, 24))
    cycle = pd.DataFrame({"Year_sin": np.sin(angle), "Year_cos": np.cos(angle)})
    return cycle.join(pd.get_dummies(fields, dtype="int8"))


def build_features(data):
    weather = data[WEATHER_COLUMNS].astype(float).copy()
    weather["Humidity(%)"] = weather["Humidity(%)"].replace(0, np.nan)
    weather["IsRainy"] = weather["Rainfall(mm)"].gt(0).astype("int8")
    return weather.join(calendar_features(data))
