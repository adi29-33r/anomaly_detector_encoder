from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from load_data import (
    FAILURE_LABEL_COLUMNS,
    SENSOR_FEATURES,
    get_project_root,
    load_ai4i_csv,
)


def validate_project_columns(df: pd.DataFrame) -> None:
    missing_features = [column for column in SENSOR_FEATURES if column not in df.columns]
    missing_labels = [
        column for column in FAILURE_LABEL_COLUMNS if column not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing sensor columns: {', '.join(missing_features)}"
        )
    if missing_labels:
        raise ValueError(
            f"Missing failure label columns: {', '.join(missing_labels)}"
        )


def generate_basic_visualizations(
    df: pd.DataFrame, reports_dir: Path
) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    for axis, feature in zip(axes, SENSOR_FEATURES):
        axis.hist(df[feature], bins=40, color="steelblue", edgecolor="white")
        axis.set_title(feature)
        axis.set_xlabel(feature)
        axis.set_ylabel("Frequency")
    fig.tight_layout()
    sensor_distribution_path = reports_dir / "sensor_distributions.png"
    fig.savefig(sensor_distribution_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(sensor_distribution_path)

    numeric_df = df[SENSOR_FEATURES]
    correlation = numeric_df.corr()
    fig, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(SENSOR_FEATURES)))
    axis.set_yticks(range(len(SENSOR_FEATURES)))
    axis.set_xticklabels(SENSOR_FEATURES, rotation=45, ha="right")
    axis.set_yticklabels(SENSOR_FEATURES)
    fig.colorbar(image, ax=axis)
    axis.set_title("Sensor Feature Correlation")
    fig.tight_layout()
    correlation_path = reports_dir / "sensor_correlation.png"
    fig.savefig(correlation_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(correlation_path)

    machine_failure_counts = df["Machine failure"].value_counts().sort_index()
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.bar(
        ["Normal", "Failure"],
        [machine_failure_counts.get(0, 0), machine_failure_counts.get(1, 0)],
        color=["tab:green", "tab:red"],
    )
    axis.set_title("Machine Failure Distribution")
    axis.set_ylabel("Observation count")
    fig.tight_layout()
    failure_path = reports_dir / "failure_distribution.png"
    fig.savefig(failure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(failure_path)

    return generated_files


def main() -> None:
    df = load_ai4i_csv()
    validate_project_columns(df)

    print("Dataset successfully loaded.")
    print(f"Dataset dimensions: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumn names:")
    for column in df.columns:
        print(f"- {column}")

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing_values = df.isna().sum()
    print(missing_values.to_string())

    duplicate_count = int(df.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_count}")

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    print("\nSelected sensor features:")
    for feature in SENSOR_FEATURES:
        print(f"- {feature}")

    print("\nFailure label columns:")
    for label in FAILURE_LABEL_COLUMNS:
        print(f"- {label}")

    project_root = get_project_root()
    reports_dir = project_root / "reports"
    generated_files = generate_basic_visualizations(df, reports_dir)

    print("\nGenerated visualizations:")
    for generated_file in generated_files:
        print(f"- {generated_file}")


if __name__ == "__main__":
    main()
