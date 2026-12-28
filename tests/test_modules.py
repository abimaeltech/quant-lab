"""QuantizedLinear conversion and forward behavior."""

from __future__ import annotations

import torch
from torch import nn

from quant_lab.convert import convert_model, count_quantized_linears
from quant_lab.modules import QuantizedLinear
from quant_lab.types import QuantConfig


def test_from_linear_matches_dequantized_linear(linear: nn.Linear) -> None:
    config = QuantConfig(bits=8, scheme="per-channel", symmetric=True)
    qlinear = QuantizedLinear.from_linear(linear, config)
    x = torch.randn(4, linear.in_features)
    expected = torch.nn.functional.linear(x, qlinear.dequantize_weight(), qlinear.bias)
    actual = qlinear(x)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_int4_linear_stores_packed_weights(linear: nn.Linear) -> None:
    qlinear = QuantizedLinear.from_linear(
        linear, QuantConfig(bits=4, scheme="per-group", group_size=8)
    )
    assert qlinear.packed is True
    assert qlinear.qweight.dtype == torch.uint8
    fp_bytes = linear.weight.numel() * linear.weight.element_size()
    packed_bytes = qlinear.qweight.numel() * qlinear.qweight.element_size()
    assert packed_bytes < fp_bytes / 4


def test_activation_fake_quant_changes_output(linear: nn.Linear) -> None:
    config = QuantConfig(bits=8, scheme="per-channel", quantize_activations=True)
    qlinear = QuantizedLinear.from_linear(linear, config)
    x = torch.randn(6, linear.in_features)
    without = qlinear(x)
    qlinear.set_activation_qparams(
        torch.tensor(0.05), torch.tensor(0, dtype=torch.int32)
    )
    with_quant = qlinear(x)
    assert with_quant.shape == without.shape
    assert not torch.allclose(with_quant, without)


def test_convert_model_replaces_all_linears(mlp: nn.Module) -> None:
    q_model = convert_model(mlp, QuantConfig(bits=8))
    assert count_quantized_linears(q_model) == 3
    assert not any(isinstance(m, nn.Linear) for m in q_model.modules())
    y = q_model(torch.randn(2, 32))
    assert y.shape == (2, 10)


def test_linear_without_bias() -> None:
    layer = nn.Linear(7, 5, bias=False)
    qlayer = QuantizedLinear.from_linear(layer, QuantConfig(bits=8))
    assert qlayer.bias is None
    out = qlayer(torch.randn(3, 7))
    assert out.shape == (3, 5)
