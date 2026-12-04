import torch
from torch import nn


class DeepAutoencoder(nn.Module):
    def __init__(
        self,
        input_features: int = 5,
        hidden_features: tuple[int, ...] = (16, 8),
        bottleneck_features: int = 3,
    ) -> None:
        super().__init__()

        encoder_sizes = [input_features, *hidden_features]
        encoder_layers: list[nn.Module] = []
        for in_features, out_features in zip(
            encoder_sizes[:-1], encoder_sizes[1:]
        ):
            encoder_layers.extend(
                [nn.Linear(in_features, out_features), nn.ReLU()]
            )

        encoder_layers.append(
            nn.Linear(hidden_features[-1], bottleneck_features)
        )
        encoder_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_sizes = [
            bottleneck_features,
            *reversed(hidden_features),
            input_features,
        ]
        decoder_layers: list[nn.Module] = []
        for in_features, out_features in zip(
            decoder_sizes[:-1], decoder_sizes[1:]
        ):
            decoder_layers.append(nn.Linear(in_features, out_features))
            if out_features != input_features:
                decoder_layers.append(nn.ReLU())

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))
