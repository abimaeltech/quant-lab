"""Built-in MLP and synthetic calibration data for CPU end-to-end runs."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import nn


class DemoMLP(nn.Module):
    """Small fully-connected network used by the CLI and smoke tests."""

    def __init__(
        self,
        in_features: int = 128,
        hidden: int = 256,
        out_features: int = 32,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_demo_model(seed: int = 0) -> DemoMLP:
    torch.manual_seed(seed)
    model = DemoMLP()
    model.eval()
    return model


def synthetic_batches(
    num_batches: int = 8,
    batch_size: int = 32,
    in_features: int = 128,
    seed: int = 0,
) -> Iterator[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    for _ in range(num_batches):
        yield torch.randn(batch_size, in_features, generator=generator)


def example_input(
    batch_size: int = 32,
    in_features: int = 128,
    seed: int = 1,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, in_features, generator=generator)
