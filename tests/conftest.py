"""Shared fixtures for quant-lab tests."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from quant_lab.demo import DemoMLP


@pytest.fixture
def rng() -> torch.Generator:
    generator = torch.Generator().manual_seed(123)
    return generator


@pytest.fixture
def linear() -> nn.Linear:
    torch.manual_seed(0)
    layer = nn.Linear(16, 8)
    layer.eval()
    return layer


@pytest.fixture
def mlp() -> DemoMLP:
    torch.manual_seed(0)
    model = DemoMLP(in_features=32, hidden=48, out_features=10)
    model.eval()
    return model
