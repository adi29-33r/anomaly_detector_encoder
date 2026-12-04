import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def save_phase4_visualizations(
    reports_dir: Path,
    autoencoder_errors: np.ndarray,
    threshold: float,
    actual_labels: np.ndarray,
    autoencoder_predictions: np.ndarray,
    isolation_predictions: np.ndarray,
    comparison_metrics: dict,
) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(autoencoder_errors, bins=50, color="steelblue", edgecolor="white")
    axis.axvline(threshold, color="tab:red", linestyle="--", label="Threshold")
    axis.set_title("Autoencoder Reconstruction Error Distribution")
    axis.set_xlabel("Mean squared reconstruction error")
    axis.set_ylabel("Count")
    axis.legend()
    fig.tight_layout()
    path = reports_dir / "reconstruction_error_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(path)

    fig, axis = plt.subplots(figsize=(7, 5))
    counts = np.bincount(autoencoder_predictions, minlength=2)
    axis.bar(["Normal", "Anomaly"], counts, color=["tab:green", "tab:red"])
    axis.set_title("Deep Autoencoder Normal vs Anomaly")
    axis.set_ylabel("Observation count")
    fig.tight_layout()
    path = reports_dir / "normal_vs_anomaly.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(path)

    history_path = reports_dir / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(history["train_losses"], label="Training loss")
        axis.plot(history["validation_losses"], label="Validation loss")
        axis.set_title("Autoencoder Training and Validation Loss")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("MSE loss")
        axis.legend()
        fig.tight_layout()
        path = reports_dir / "training_loss.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)

    for model_name, predictions in (
        ("autoencoder", autoencoder_predictions),
        ("isolation_forest", isolation_predictions),
    ):
        matrix = comparison_metrics[model_name]["confusion_matrix"]
        fig, axis = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Failure"],
            yticklabels=["Normal", "Failure"],
            ax=axis,
        )
        axis.set_title(f"{model_name.replace('_', ' ').title()} Confusion Matrix")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        fig.tight_layout()
        path = reports_dir / f"{model_name}_confusion_matrix.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        generated_files.append(path)

    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    fig, axis = plt.subplots(figsize=(9, 5))
    model_names = ["autoencoder", "isolation_forest"]
    x_positions = np.arange(len(metric_names))
    width = 0.38
    for index, model_name in enumerate(model_names):
        values = [comparison_metrics[model_name][name] for name in metric_names]
        axis.bar(
            x_positions + (index - 0.5) * width,
            values,
            width,
            label=model_name.replace("_", " ").title(),
        )
    axis.set_xticks(x_positions)
    axis.set_xticklabels(metric_names)
    axis.set_ylim(0, 1)
    axis.set_title("Model Performance Comparison")
    axis.legend()
    fig.tight_layout()
    path = reports_dir / "model_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated_files.append(path)

    return generated_files
