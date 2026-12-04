import json
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from load_data import SENSOR_FEATURES, get_project_root, load_ai4i_csv


class PreprocessingResult(NamedTuple):
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    scaler: StandardScaler
    train_count: int
    validation_count: int
    test_normal_count: int
    test_failure_count: int


def preprocess_data(
    df: pd.DataFrame,
    random_seed: int = 42,
) -> PreprocessingResult:
    missing_features = [
        feature for feature in SENSOR_FEATURES if feature not in df.columns
    ]
    if missing_features:
        raise ValueError(
            f"Missing required sensor features: {', '.join(missing_features)}"
        )
    if "Machine failure" not in df.columns:
        raise ValueError("Missing required label column: Machine failure")

    feature_values = df[SENSOR_FEATURES]
    if feature_values.isna().any().any():
        raise ValueError("Sensor features contain missing values")

    normal_df = df[df["Machine failure"] == 0].copy()
    failure_df = df[df["Machine failure"] == 1].copy()

    train_normal_df, remaining_normal_df = train_test_split(
        normal_df,
        train_size=0.70,
        random_state=random_seed,
        shuffle=True,
    )
    validation_normal_df, test_normal_df = train_test_split(
        remaining_normal_df,
        train_size=0.50,
        random_state=random_seed,
        shuffle=True,
    )

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_normal_df[SENSOR_FEATURES])
    validation_scaled = scaler.transform(validation_normal_df[SENSOR_FEATURES])

    test_df = pd.concat([test_normal_df, failure_df], axis=0)
    test_df = test_df.sample(frac=1, random_state=random_seed)
    test_scaled = scaler.transform(test_df[SENSOR_FEATURES])
    test_labels = test_df["Machine failure"].to_numpy(dtype=np.int64)

    return PreprocessingResult(
        train=train_scaled,
        validation=validation_scaled,
        test=test_scaled,
        test_labels=test_labels,
        scaler=scaler,
        train_count=len(train_normal_df),
        validation_count=len(validation_normal_df),
        test_normal_count=len(test_normal_df),
        test_failure_count=len(failure_df),
    )


def save_preprocessing_outputs(result: PreprocessingResult) -> dict[str, Path]:
    project_root = get_project_root()
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    npz_path = processed_dir / "preprocessed_data.npz"
    np.savez(
        npz_path,
        train=result.train,
        validation=result.validation,
        test=result.test,
        test_labels=result.test_labels,
    )

    scaler_path = models_dir / "scaler.pkl"
    joblib.dump(result.scaler, scaler_path)

    metadata_path = processed_dir / "preprocessing_metadata.json"
    metadata = {
        "random_seed": 42,
        "sensor_features": SENSOR_FEATURES,
        "target_column": "Machine failure",
        "excluded_columns": [
            "UDI",
            "Product ID",
            "Type",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
        ],
        "scaler_fit": "normal training observations only",
        "train_count": result.train_count,
        "validation_count": result.validation_count,
        "test_normal_count": result.test_normal_count,
        "test_failure_count": result.test_failure_count,
        "test_total_count": len(result.test_labels),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return {
        "npz": npz_path,
        "scaler": scaler_path,
        "metadata": metadata_path,
    }

