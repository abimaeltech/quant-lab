"""Reconstruction metric correctness."""

from __future__ import annotations

import math

import torch
from torch import nn

from quant_lab.convert import convert_model
from quant_lab.metrics import (
    cosine_similarity,
    layer_reconstruction_report,
    model_output_metrics,
    mse,
    snr_db,
)
from quant_lab.types import QuantConfig


def test_identical_tensors_have_perfect_metrics() -> None:
    x = torch.randn(4, 6)
    assert mse(x, x) == 0.0
    assert cosine_similarity(x, x) == 1.0
    assert snr_db(x, x) == float("inf")


def test_zero_tensors() -> None:
    z = torch.zeros(8)
    assert mse(z, z) == 0.0
    assert cosine_similarity(z, z) == 1.0
    noisy = z.clone()
    noisy[0] = 1.0
    assert cosine_similarity(z, noisy) == 0.0
    assert snr_db(z, noisy) == float("-inf")


def test_known_mse_and_snr() -> None:
    ref = torch.tensor([1.0, 1.0, 1.0, 1.0])
    cand = torch.tensor([1.0, 1.0, 1.0, 0.0])
    assert abs(mse(ref, cand) - 0.25) < 1e-6
    expected_snr = 10.0 * math.log10(1.0 / 0.25)
    assert abs(snr_db(ref, cand) - expected_snr) < 1e-5


def test_model_and_layer_reports(mlp: nn.Module) -> None:
    q_model = convert_model(mlp, QuantConfig(bits=8, scheme="per-channel"))
    inputs = torch.randn(8, 32)
    output_metrics = model_output_metrics(mlp, q_model, inputs)
    assert output_metrics["mse"] >= 0.0
    assert output_metrics["cosine"] > 0.99
    assert output_metrics["snr_db"] > 20.0

    report = layer_reconstruction_report(mlp, q_model)
    assert report["summary"]["num_layers"] == 3
    assert set(report["layers"]) == {"net.0", "net.2", "net.4"}
    assert report["summary"]["cosine"] > 0.999
