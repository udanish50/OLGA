from __future__ import annotations

import torch
from torch import nn


class MLPClassifier(nn.Module):
    def __init__(self, features: int, hidden: int = 64, layers: int = 2) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        width = features
        for _ in range(layers):
            modules += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        modules.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class FeatureCNN(nn.Module):
    def __init__(self, features: int, filters: int = 16, layers: int = 2) -> None:
        super().__init__()
        convs: list[nn.Module] = []
        in_ch = 1
        for _ in range(layers):
            convs += [nn.Conv1d(in_ch, filters, 3, padding=1), nn.ReLU()]
            in_ch = filters
        self.conv = nn.Sequential(*convs)
        self.head = nn.Linear(filters * features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x.unsqueeze(1)).flatten(1)
        return self.head(z).squeeze(-1)


class FeatureTransformer(nn.Module):
    def __init__(self, features: int, d_model: int = 64, heads: int = 2, layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, batch_first=True, dim_feedforward=d_model * 2
        )
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.embed(x.unsqueeze(-1))).mean(1)
        return self.head(z).squeeze(-1)


class AutoencoderClassifier(nn.Module):
    def __init__(self, features: int, bottleneck: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, bottleneck), nn.ReLU()
        )
        self.decoder = nn.Sequential(nn.Linear(bottleneck, 64), nn.ReLU(), nn.Linear(64, features))
        self.classifier = nn.Linear(bottleneck, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.classifier(z).squeeze(-1)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
