from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent


def load_prepared_data(
    data_path: str | Path = PROJECT_ROOT / "SeoulBikeData.csv",
) -> pd.DataFrame:
    """Читает почасовые данные велопроката и преобразует Date в datetime."""
    data = pd.read_csv(data_path, encoding="latin1")
    data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    return data
