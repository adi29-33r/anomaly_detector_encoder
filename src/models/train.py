import copy
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from autoencoder import DeepAutoencoder


class TrainingResult(NamedTuple):
    model: DeepAutoencoder
    train_losses: list[float]
    validation_losses: list[float]
    thresholds: dict[str, float]
    final_threshold: float
    epochs_trained: int


def reconstruction_errors(
    model: DeepAutoencoder,
    features: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    feature_tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
    with torch.no_grad():
        reconstructions = model(feature_tensor)
        squared_errors = (reconstructions - feature_tensor).pow(2).mean(dim=1)
    return squared_errors.detach().cpu().numpy()


def train_autoencoder(
    train_features: np.ndarray,
    validation_features: np.ndarray,
    epochs: int = 100,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    random_seed: int = 42,
    threshold_percentile: float = 95.0,
    patience: int = 10,
) -> TrainingResult:
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tensor = torch.as_tensor(
        train_features, dtype=torch.float32
    )
    validation_tensor = torch.as_tensor(
        validation_features, dtype=torch.float32
    )
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(random_seed),
    )

    model = DeepAutoencoder(input_features=train_features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()

    train_losses: list[float] = []
    validation_losses: list[float] = []
    best_validation_loss = float("inf")
    best_model_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    print(f"Training device: {device}")
    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = loss_function(reconstruction, batch)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))
        train_losses.append(train_loss)

        model.eval()
        validation_tensor_device = validation_tensor.to(device)
        with torch.no_grad():
            validation_reconstruction = model(validation_tensor_device)
            validation_loss = loss_function(
                validation_reconstruction, validation_tensor_device
            ).item()
        validation_losses.append(validation_loss)

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d}/{epochs} - "
                f"train_loss={train_loss:.6f} - "
                f"val_loss={validation_loss:.6f}"
            )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_model_state)
    validation_errors = reconstruction_errors(
        model, validation_features, device
    )

    thresholds = {
        f"{percentile}th": float(np.percentile(validation_errors, percentile))
        for percentile in (95, 97, 99)
    }
    final_threshold = thresholds[f"{threshold_percentile:g}th"]

    return TrainingResult(
        model=model,
        train_losses=train_losses,
        validation_losses=validation_losses,
        thresholds=thresholds,
        final_threshold=final_threshold,
        epochs_trained=len(train_losses),
    )


def save_training_outputs(
    result: TrainingResult,
    device: torch.device,
    threshold_percentile: float,
) -> dict[str, Path]:
    project_root = Path(__file__).resolve().parents[2]
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "autoencoder.pth"
    torch.save(
        {
            "model_state_dict": result.model.state_dict(),
            "input_features": 5,
            "hidden_features": [16, 8],
            "bottleneck_features": 3,
            "device": str(device),
        },
        model_path,
    )

    history_path = reports_dir / "training_history.json"
    history_path.write_text(
        json.dumps(
            {
                "train_losses": result.train_losses,
                "validation_losses": result.validation_losses,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    threshold_path = models_dir / "threshold.json"
    threshold_path.write_text(
        json.dumps(
            {
                "threshold_percentile": threshold_percentile,
                "final_threshold": result.final_threshold,
                "validation_percentile_thresholds": result.thresholds,
                "error_metric": "mean_squared_error",
                "basis": "normal validation reconstruction errors",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "model": model_path,
        "history": history_path,
        "threshold": threshold_path,
    }
