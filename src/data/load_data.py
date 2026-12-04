from pathlib import Path

import pandas as pd


SENSOR_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FAILURE_LABEL_COLUMNS = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_ai4i_csv(csv_path: Path | str | None = None) -> pd.DataFrame:
    project_root = get_project_root()
    resolved_path = (
        Path(csv_path)
        if csv_path is not None
        else project_root / "data" / "raw" / "ai4i2020.csv"
    )

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"AI4I CSV not found at {resolved_path}. "
            "Place the dataset in data/raw/ai4i2020.csv."
        )

    return pd.read_csv(resolved_path)
