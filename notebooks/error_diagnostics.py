"""Таблицы и графики для ноутбука разбора ошибок."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from features import TARGET_COLUMN, is_day_off

MIN_GROUP_SIZE = 20

SEASON_LABELS = {
    "Winter": "Зима",
    "Spring": "Весна",
    "Summer": "Лето",
    "Autumn": "Осень",
}

WEATHER_LABELS = {
    "Dry": "Сухо",
    "Rain": "Дождь",
    "Snow": "Снег",
    "Rain + snow": "Дождь + снег",
}

HOLIDAY_LABELS = {
    "Regular": "Обычный",
    "Holiday": "Праздник",
}

DAY_TYPE_LABELS = {
    "Weekday": "Будни",
    "Day off": "Выходные и праздники",
}

SEGMENT_GROUPS = [
    ("Hour", "Hour"),
    ("Season", "Seasons"),
    ("Day type", "Day type"),
    ("Holiday", "Holiday status"),
    ("Weather", "Weather"),
    ("Temperature", "Temperature band"),
    ("Actual demand", "Demand band"),
]


def build_error_results(evaluation):
    """Собирает таблицу ошибок с диагностическими признаками."""
    columns = [
        "Date",
        "Hour",
        "Seasons",
        "Holiday",
        "Temperature(°C)",
        "Rainfall(mm)",
        "Snowfall (cm)",
    ]

    results = evaluation[columns].copy()
    results["actual"] = evaluation[TARGET_COLUMN]
    results["prediction"] = evaluation["prediction"]
    results["residual"] = results["actual"] - results["prediction"]
    results["abs_error"] = results["residual"].abs()
    results["squared_error"] = results["residual"] ** 2

    results["Day type"] = np.where(
        is_day_off(results),
        "Day off",
        "Weekday",
    )

    results["Holiday status"] = np.where(
        results["Holiday"].eq("Holiday"),
        "Holiday",
        "Regular",
    )

    rain = results["Rainfall(mm)"].gt(0)
    snow = results["Snowfall (cm)"].gt(0)

    results["Weather"] = np.select(
        [
            rain & snow,
            snow,
            rain,
        ],
        [
            "Rain + snow",
            "Snow",
            "Rain",
        ],
        default="Dry",
    )

    results["Temperature band"] = pd.cut(
        results["Temperature(°C)"],
        bins=[-np.inf, 0, 10, 20, 30, np.inf],
        labels=[
            "< 0 C",
            "0-10 C",
            "10-20 C",
            "20-30 C",
            ">= 30 C",
        ],
        include_lowest=True,
    )

    results["Demand band"] = pd.cut(
        results["actual"],
        bins=[-np.inf, 300, 700, 1200, np.inf],
        labels=[
            "< 300",
            "300-700",
            "700-1200",
            "1200+",
        ],
        include_lowest=True,
    )

    return results


def summarize_errors(data, group_column):
    """Считает RMSE, MAE и bias по группе наблюдений."""
    summary = data.groupby(
        group_column,
        observed=True,
    ).agg(
        Observations=("residual", "size"),
        MeanSquaredError=("squared_error", "mean"),
        MAE=("abs_error", "mean"),
        Bias=("residual", "mean"),
    )

    summary["RMSE"] = np.sqrt(summary["MeanSquaredError"])

    summary = summary[
        ["Observations", "RMSE", "MAE", "Bias"]
    ]

    summary["Reliable"] = (
        summary["Observations"] >= MIN_GROUP_SIZE
    )

    return summary


def build_segment_table(results):
    """Собирает единую таблицу ошибок по всем разрезам."""
    tables = []

    for segment, column in SEGMENT_GROUPS:
        summary = summarize_errors(
            results,
            column,
        ).reset_index()

        summary = summary.rename(
            columns={column: "Group"}
        )

        summary.insert(0, "Segment", segment)
        tables.append(summary)

    return pd.concat(tables, ignore_index=True)


def build_calibration(results, q=10):
    """Сравнивает средний прогноз и факт по децилям прогноза."""
    calibrated = results.copy()

    calibrated["Prediction band"] = pd.qcut(
        calibrated["prediction"],
        q=q,
        duplicates="drop",
    )

    calibration = calibrated.groupby(
        "Prediction band",
        observed=True,
    ).agg(
        Observations=("residual", "size"),
        MeanPrediction=("prediction", "mean"),
        MeanActual=("actual", "mean"),
        Bias=("residual", "mean"),
        MeanSquaredError=("squared_error", "mean"),
    ).reset_index(drop=True)

    calibration.insert(
        0,
        "Decile",
        np.arange(1, len(calibration) + 1),
    )

    calibration["RMSE"] = np.sqrt(
        calibration["MeanSquaredError"]
    )

    return calibration.drop(columns="MeanSquaredError")


def build_top_errors(results, n=20):
    """Возвращает крупнейшие абсолютные ошибки."""
    top = results.nlargest(n, "abs_error").copy()
    top["Date"] = top["Date"].dt.strftime("%Y-%m-%d")

    return top[
        [
            "Date",
            "Hour",
            "Seasons",
            "actual",
            "prediction",
            "residual",
            "abs_error",
        ]
    ]


def make_figures(results, calibration):
    """Показывает диагностические графики в ноутбуке."""

    sns.set_theme(style="whitegrid")

    heatmap_data = results.pivot_table(
        index="Hour",
        columns="Seasons",
        values="squared_error",
        aggfunc=lambda values: np.sqrt(values.mean()),
    )
    heatmap_data = heatmap_data.reindex(
        columns=["Winter", "Spring", "Summer", "Autumn"]
    )

    heatmap_display = heatmap_data.rename(columns=SEASON_LABELS)

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(
        heatmap_display,
        annot=True,
        fmt=".0f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "RMSE"},
        ax=ax,
    )
    ax.set(
        title="RMSE по часам и сезонам",
        xlabel="Сезон",
        ylabel="Час",
    )
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        calibration["MeanPrediction"],
        calibration["MeanActual"],
        marker="o",
        color="#15668b",
    )
    upper = max(
        calibration["MeanPrediction"].max(),
        calibration["MeanActual"].max(),
    )
    axes[0].plot(
        [0, upper],
        [0, upper],
        linestyle="--",
        color="red",
        label="Идеал",
    )
    axes[0].set(
        title="Калибровка по децилям прогноза",
        xlabel="Средний прогноз",
        ylabel="Средний факт",
    )
    axes[0].legend()

    colors = np.where(
        calibration["Bias"] >= 0,
        "#15668b",
        "#c44e52",
    )
    axes[1].bar(
        calibration["Decile"],
        calibration["Bias"],
        color=colors,
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set(
        title="Смещение по децилям прогноза",
        xlabel="Дециль прогноза",
        ylabel="Средняя ошибка (факт − прогноз)",
    )

    fig.tight_layout()
    plt.show()
    plt.close(fig)

    segments = [
        ("Weather", "погоде", WEATHER_LABELS),
        ("Holiday status", "праздникам", HOLIDAY_LABELS),
        ("Day type", "типу дня", DAY_TYPE_LABELS),
        ("Demand band", "фактическому спросу", {}),
    ]
    orders = {
        "Weather": ["Dry", "Rain", "Snow", "Rain + snow"],
        "Holiday status": ["Regular", "Holiday"],
        "Day type": ["Weekday", "Day off"],
        "Demand band": ["< 300", "300-700", "700-1200", "1200+"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, (column, title, labels) in zip(axes.flat, segments):
        summary = summarize_errors(results, column)
        groups = [group for group in orders[column] if group in summary.index]
        summary = summary.loc[groups]
        colors = np.where(summary["Reliable"], "#15668b", "#9e9e9e")
        bars = ax.bar(
            [labels.get(group, group) for group in groups],
            summary["RMSE"],
            color=colors,
        )
        ax.bar_label(bars, labels=[f"n={count}" for count in summary["Observations"]], fontsize=8)
        ax.margins(y=0.15)

        ax.set_title(f"RMSE по {title}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)

    fig.text(
        0.5,
        0.01,
        "Серые столбцы: меньше 20 наблюдений",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout()
    plt.show()
    plt.close(fig)
