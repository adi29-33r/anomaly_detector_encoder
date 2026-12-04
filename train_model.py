import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from train import save_training_outputs, train_autoencoder


def main() -> None:
    project_root = PROJECT_ROOT
    processed_path = project_root / "data" / "processed" / "preprocessed_data.npz"
    if not processed_path.exists():
        raise FileNotFoundError(
            "Preprocessed data not found. Run python phase2_preprocess.py first."
        )

    with np.load(processed_path) as processed:
        train_features = processed["train"]
        validation_features = processed["validation"]

    print("Preprocessed data loaded successfully.")
    print(f"Training shape: {train_features.shape}")
    print(f"Validation shape: {validation_features.shape}")
    print("Training Deep Autoencoder on normal observations only...")

    threshold_percentile = 95.0
    result = train_autoencoder(
        train_features=train_features,
        validation_features=validation_features,
        epochs=100,
        batch_size=64,
        learning_rate=1e-3,
        random_seed=42,
        threshold_percentile=threshold_percentile,
        patience=10,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_paths = save_training_outputs(
        result,
        device=device,
        threshold_percentile=threshold_percentile,
    )

    print(f"\nEpochs trained: {result.epochs_trained}")
    print(f"Final training loss: {result.train_losses[-1]:.6f}")
    print(f"Final validation loss: {result.validation_losses[-1]:.6f}")
    print("Validation reconstruction-error thresholds:")
    for percentile, threshold in result.thresholds.items():
        print(f"- {percentile}: {threshold:.6f}")
    print(
        f"Selected threshold ({threshold_percentile:g}th percentile): "
        f"{result.final_threshold:.6f}"
    )
    print("\nModel saved successfully.")
    for output_name, output_path in output_paths.items():
        print(f"- {output_name}: {output_path}")


if __name__ == "__main__":
    main()
