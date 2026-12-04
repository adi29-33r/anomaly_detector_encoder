import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluation"))

from isolation_forest import (
    predict_isolation_forest,
    save_isolation_forest,
    train_isolation_forest,
)
from load_data import SENSOR_FEATURES, load_ai4i_csv
from metrics import calculate_metrics
from predict import load_autoencoder, load_threshold, predict_autoencoder
from preprocessing import preprocess_data
from visualization import save_phase4_visualizations


def main() -> None:
    df = load_ai4i_csv()
    preprocessing = preprocess_data(df, random_seed=42)

    project_root = PROJECT_ROOT
    model_path = project_root / "models" / "autoencoder.pth"
    threshold_path = project_root / "models" / "threshold.json"
    if not model_path.exists() or not threshold_path.exists():
        raise FileNotFoundError(
            "Saved autoencoder assets not found. Run python train_model.py first."
        )

    autoencoder, device = load_autoencoder(model_path)
    threshold = load_threshold(threshold_path)
    autoencoder_predictions, reconstruction_errors = predict_autoencoder(
        autoencoder,
        preprocessing.test,
        threshold,
        device,
    )

    isolation_forest = train_isolation_forest(
        preprocessing.train,
        random_seed=42,
    )
    isolation_predictions, isolation_scores = predict_isolation_forest(
        isolation_forest,
        preprocessing.test,
    )
    joblib.dump(
        isolation_forest,
        project_root / "models" / "isolation_forest.pkl",
    )

    actual_labels = preprocessing.test_labels
    autoencoder_metrics = calculate_metrics(
        actual_labels,
        autoencoder_predictions,
        reconstruction_errors,
    )
    isolation_metrics = calculate_metrics(
        actual_labels,
        isolation_predictions,
        isolation_scores,
    )

    comparison_metrics = {
        "autoencoder": autoencoder_metrics._asdict(),
        "isolation_forest": isolation_metrics._asdict(),
    }
    project_root.joinpath("reports").mkdir(parents=True, exist_ok=True)
    (project_root / "reports" / "model_comparison.json").write_text(
        json.dumps(comparison_metrics, indent=2),
        encoding="utf-8",
    )

    normal_df = df[df["Machine failure"] == 0].copy()
    failure_df = df[df["Machine failure"] == 1].copy()
    train_normal_df, remaining_normal_df = __import__(
        "sklearn.model_selection", fromlist=["train_test_split"]
    ).train_test_split(
        normal_df,
        train_size=0.70,
        random_state=42,
        shuffle=True,
    )
    validation_normal_df, test_normal_df = __import__(
        "sklearn.model_selection", fromlist=["train_test_split"]
    ).train_test_split(
        remaining_normal_df,
        train_size=0.50,
        random_state=42,
        shuffle=True,
    )
    test_df = pd.concat([test_normal_df, failure_df], axis=0)
    test_df = test_df.sample(frac=1, random_state=42)
    test_df = test_df.reset_index(drop=True)

    prediction_csv = project_root / "data" / "reports" / "anomaly_predictions.csv"
    prediction_csv.parent.mkdir(parents=True, exist_ok=True)
    predictions_df = test_df[SENSOR_FEATURES].copy()
    predictions_df["Reconstruction error"] = reconstruction_errors
    predictions_df["Anomaly threshold"] = threshold
    predictions_df["Predicted class"] = np.where(
        autoencoder_predictions == 1,
        "Anomaly",
        "Normal",
    )
    predictions_df["Isolation Forest class"] = np.where(
        isolation_predictions == 1,
        "Anomaly",
        "Normal",
    )
    predictions_df["Actual failure label"] = test_df["Machine failure"].to_numpy()
    predictions_df.to_csv(prediction_csv, index=False)

    comparison_rows = []
    for model_name, metrics in (
        ("Deep Autoencoder", autoencoder_metrics),
        ("Isolation Forest", isolation_metrics),
    ):
        comparison_rows.append(
            {
                "Model": model_name,
                "Accuracy": metrics.accuracy,
                "Precision": metrics.precision,
                "Recall": metrics.recall,
                "F1-score": metrics.f1_score,
                "ROC-AUC": metrics.roc_auc,
                "False Positive Rate": metrics.false_positive_rate,
            }
        )
    pd.DataFrame(comparison_rows).to_csv(
        project_root / "reports" / "model_comparison.csv",
        index=False,
    )

    generated_files = save_phase4_visualizations(
        reports_dir=project_root / "reports",
        autoencoder_errors=reconstruction_errors,
        threshold=threshold,
        actual_labels=actual_labels,
        autoencoder_predictions=autoencoder_predictions,
        isolation_predictions=isolation_predictions,
        comparison_metrics=comparison_metrics,
    )

    print(f"Total observations tested: {len(actual_labels)}")
    normal_detected = int(np.sum(autoencoder_predictions == 0))
    anomalies_detected = int(np.sum(autoencoder_predictions == 1))
    anomaly_percentage = 100.0 * anomalies_detected / len(actual_labels)
    print(f"Normal observations detected: {normal_detected}")
    print(f"Anomalies detected: {anomalies_detected}")
    print(f"Anomaly percentage: {anomaly_percentage:.2f}%")
    print(f"Autoencoder threshold: {threshold:.6f}")

    print("\nModel performance:")
    print(pd.DataFrame(comparison_rows).to_string(index=False))

    print("\nConfusion matrices:")
    print(
        f"Deep Autoencoder: "
        f"{autoencoder_metrics.confusion_matrix}"
    )
    print(
        f"Isolation Forest: "
        f"{isolation_metrics.confusion_matrix}"
    )

    print(f"\nPredictions exported to: {prediction_csv}")
    print("Generated visualizations:")
    for generated_file in generated_files:
        print(f"- {generated_file}")


if __name__ == "__main__":
    main()
