import json
from pathlib import Path

import numpy as np
import torch

from autoencoder import DeepAutoencoder
from train import reconstruction_errors


def load_autoencoder(model_path: Path) -> tuple[DeepAutoencoder, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)

    model = DeepAutoencoder(
        input_features=checkpoint["input_features"],
        hidden_features=tuple(checkpoint["hidden_features"]),
        bottleneck_features=checkpoint["bottleneck_features"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device


def load_threshold(threshold_path: Path) -> float:
    with threshold_path.open("r", encoding="utf-8") as threshold_file:
        threshold_data = json.load(threshold_file)
    return float(threshold_data["final_threshold"])


def predict_autoencoder(
    model: DeepAutoencoder,
    test_features: np.ndarray,
    threshold: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    errors = reconstruction_errors(model, test_features, device)
    predictions = (errors > threshold).astype(np.int64)
    return predictions, errors
