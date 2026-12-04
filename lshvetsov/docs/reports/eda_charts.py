"""Build the shared EDA charts for the report and slides with pandas and Matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from ...paths import DATA_PATH


OUTPUT = Path(__file__).resolve().parents[1] / "presentations/seoul-bike-demand/public"
MONTHS = "Январь Февраль Март Апрель Май Июнь Июль Август Сентябрь Октябрь Ноябрь Декабрь".split()
DAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
LABELS = {
    "Rented Bike Count": "Аренды за час",
    "Hour": "Час суток",
    "Temperature(°C)": "Температура, °C",
    "Humidity(%)": "Влажность, %",
    "Wind speed (m/s)": "Скорость ветра, м/с",
    "Visibility (10m)": "Видимость, км",
    "Dew point temperature(°C)": "Точка росы, °C",
    "Solar Radiation (MJ/m2)": "Солнечная радиация, МДж/м²",
    "Rainfall(mm)": "Дождь, мм",
    "Snowfall (cm)": "Снег, см",
}


def numeric_distributions(data):
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), layout="constrained")
    for ax, (column, label) in zip(axes.flat, LABELS.items()):
        values = data[column]
        if column == "Visibility (10m)":
            values = values / 100
        bins = np.arange(-0.5, 24.5) if column == "Hour" else 30
        ax.hist(values, bins=bins, color="#247866")
        ax.set_title(label, fontsize=12, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=column == "Hour"))
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Число наблюдений, ч", fontsize=13)
    fig.savefig(OUTPUT / "numeric-distributions.png", dpi=160)
    plt.close(fig)


def calendar_demand(data):
    opened = data.loc[data["Functioning Day"].eq("Yes")]
    dates = pd.to_datetime(opened["Date"], format="%d/%m/%Y")
    groups = opened.groupby([dates.dt.to_period("M"), dates.dt.dayofweek, "Hour"])
    medians = groups["Rented Bike Count"].median()
    colors = LinearSegmentedColormap.from_list(
        "rentals", ["#f4f6e9", "#c7e3ba", "#81c4a5", "#3c9b8c", "#126978", "#133754"]
    )
    fig, axes = plt.subplots(3, 4, figsize=(14.5, 7.1), layout="constrained")
    for i, (month, table) in enumerate(medians.groupby(level=0)):
        panel = table.droplevel(0).unstack().reindex(index=range(7), columns=range(24))
        ax = axes.flat[i]
        image = ax.imshow(panel, cmap=colors, vmin=0, vmax=3500, aspect="auto",
                          interpolation="nearest")
        ax.set_title(f"{MONTHS[month.month - 1]} {month.year}", loc="left", fontsize=13)
        ax.set_yticks(range(7), DAYS if i % 4 == 0 else [""] * 7)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.tick_params(length=0, labelbottom=i >= 8, labelsize=11)
        ax.axhline(4.5, color="white", linewidth=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.supxlabel("Час суток в Сеуле", fontsize=13)
    legend = fig.colorbar(image, ax=axes, shrink=.88, pad=.02, aspect=26)
    legend.set_label("Медиана аренд за открытый час", fontsize=13)
    fig.savefig(OUTPUT / "calendar-demand.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    hourly = pd.read_csv(DATA_PATH, encoding="latin1")
    numeric_distributions(hourly)
    calendar_demand(hourly)
