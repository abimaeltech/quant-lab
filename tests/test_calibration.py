"""End-to-end activation calibration."""

from __future__ import annotations

import torch
from torch import nn

from quant_lab.calibration import calibrate_model
from quant_lab.convert import convert_model
from quant_lab.demo import synthetic_batches
from quant_lab.metrics import model_output_metrics
from quant_lab.modules import QuantizedLinear
from quant_lab.types import QuantConfig


def test_calibrate_minmax_collects_every_linear(mlp: nn.Module) -> None:
    config = QuantConfig(bits=8, observer="minmax", symmetric=True)
    data = list(synthetic_batches(num_batches=4, batch_size=8, in_features=32, seed=3))
    qparams = calibrate_model(mlp, data, config=config)
    assert set(qparams) == {"net.0", "net.2", "net.4"}
    for scale, zero in qparams.values():
        assert scale.item() > 0
        assert int(zero.item()) == 0


def test_calibrate_percentile_and_mse(mlp: nn.Module) -> None:
    data = list(synthetic_batches(num_batches=3, batch_size=8, in_features=32, seed=4))
    pct = calibrate_model(
        mlp, data, config=QuantConfig(observer="percentile", percentile=99.0)
    )
    mse = calibrate_model(mlp, data, config=QuantConfig(observer="mse"))
    assert pct.keys() == mse.keys()
    for name in pct:
        assert pct[name][0].item() > 0
        assert mse[name][0].item() > 0


def test_calibrated_activation_quantization_runs(mlp: nn.Module) -> None:
    config = QuantConfig(
        bits=8,
        scheme="per-channel",
        quantize_activations=True,
        observer="minmax",
    )
    data = list(synthetic_batches(num_batches=4, batch_size=8, in_features=32, seed=5))
    qparams = calibrate_model(mlp, data, config=config)
    q_model = convert_model(mlp, config=config, activation_qparams=qparams)
    assert all(
        isinstance(m, QuantizedLinear) and m.act_scale.numel() == 1
        for m in q_model.modules()
        if isinstance(m, QuantizedLinear)
    )
    metrics = model_output_metrics(mlp, q_model, torch.randn(8, 32))
    assert metrics["cosine"] > 0.95
    assert metrics["mse"] >= 0.0
