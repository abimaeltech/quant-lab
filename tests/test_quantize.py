"""INT8/INT4 quantization accuracy, schemes, and edge cases."""

from __future__ import annotations

import torch

from quant_lab.metrics import cosine_similarity, mse
from quant_lab.quantize import dequantize_tensor, fake_quantize, quantize_tensor
from quant_lab.types import QuantConfig


def _weight(rows: int = 12, cols: int = 20) -> torch.Tensor:
    torch.manual_seed(7)
    return torch.randn(rows, cols)


def test_int8_per_channel_symmetric_reconstructs_closely() -> None:
    weight = _weight()
    q = quantize_tensor(
        weight, QuantConfig(bits=8, scheme="per-channel", symmetric=True)
    )
    recon = dequantize_tensor(q)
    assert recon.shape == weight.shape
    assert q.data.dtype == torch.int8
    assert q.scales.shape[0] == weight.shape[0]
    assert mse(weight, recon) < 1e-4
    assert cosine_similarity(weight, recon) > 0.999


def test_int8_asymmetric_per_tensor() -> None:
    weight = _weight() + 1.5
    q = quantize_tensor(
        weight, QuantConfig(bits=8, scheme="per-tensor", symmetric=False)
    )
    recon = dequantize_tensor(q)
    assert q.zero_points.numel() == 1
    assert q.data.dtype == torch.uint8
    assert int(q.data.max()) <= 255
    assert mse(weight, recon) < 5e-4
    assert cosine_similarity(weight, recon) > 0.999


def test_int4_asymmetric_per_group() -> None:
    weight = _weight(rows=8, cols=18) - 0.7
    q = quantize_tensor(
        weight,
        QuantConfig(bits=4, scheme="per-group", group_size=6, symmetric=False),
    )
    recon = dequantize_tensor(q)
    assert q.packed is True
    assert recon.shape == weight.shape
    assert cosine_similarity(weight, recon) > 0.97


def test_int4_per_group_is_packed_and_accurate() -> None:
    weight = _weight(rows=10, cols=32)
    q = quantize_tensor(
        weight,
        QuantConfig(bits=4, scheme="per-group", group_size=8, symmetric=True),
    )
    recon = dequantize_tensor(q)
    assert q.packed is True
    assert q.data.dtype == torch.uint8
    # Grouped INT4 stores two values per byte, plus scale/zero-point overhead.
    assert q.data.numel() * 2 >= weight.numel()
    assert recon.shape == weight.shape
    assert mse(weight, recon) < 0.05
    assert cosine_similarity(weight, recon) > 0.98


def test_per_group_non_divisible_group_size() -> None:
    weight = _weight(rows=6, cols=10)
    q = quantize_tensor(
        weight,
        QuantConfig(bits=4, scheme="per-group", group_size=4, symmetric=True),
    )
    recon = dequantize_tensor(q)
    assert recon.shape == weight.shape
    assert torch.isfinite(recon).all()
    assert cosine_similarity(weight, recon) > 0.95


def test_zero_tensor_quantization_is_stable() -> None:
    weight = torch.zeros(4, 8)
    q = quantize_tensor(weight, QuantConfig(bits=8, scheme="per-channel"))
    recon = dequantize_tensor(q)
    assert torch.equal(recon, weight)
    assert torch.isfinite(q.scales).all()
    assert (q.scales > 0).all()


def test_per_group_beats_or_matches_per_tensor_error() -> None:
    weight = _weight(rows=16, cols=64)
    q_tensor = quantize_tensor(
        weight, QuantConfig(bits=4, scheme="per-tensor", symmetric=True)
    )
    q_group = quantize_tensor(
        weight,
        QuantConfig(bits=4, scheme="per-group", group_size=16, symmetric=True),
    )
    err_tensor = mse(weight, dequantize_tensor(q_tensor))
    err_group = mse(weight, dequantize_tensor(q_group))
    assert err_group <= err_tensor + 1e-8


def test_fake_quantize_matches_dequantized_path() -> None:
    torch.manual_seed(1)
    x = torch.randn(5, 7)
    q = quantize_tensor(x, QuantConfig(bits=8, scheme="per-tensor", symmetric=True))
    recon = dequantize_tensor(q)
    fake = fake_quantize(x, q.scales, q.zero_points, bits=8, symmetric=True)
    assert torch.allclose(recon, fake, atol=1e-6)


def test_invalid_bits_rejected() -> None:
    try:
        QuantConfig(bits=3)  # type: ignore[arg-type]
    except ValueError as exc:
        assert "bits" in str(exc)
    else:
        raise AssertionError("expected ValueError")
