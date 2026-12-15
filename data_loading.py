from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "SeoulBikeData.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip"


def load_prepared_data(data_path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Читает CSV, при отсутствии исходного файла загружает его из UCI."""
    path = Path(data_path)
    if path.resolve() == DATA_PATH and not path.exists():
        with urlopen(UCI_URL, timeout=30) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                path.write_bytes(archive.read(DATA_PATH.name))

    data = pd.read_csv(path, encoding="latin1")
    data["Date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    return data
