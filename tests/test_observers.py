"""Calibration observer behavior."""

from __future__ import annotations

import torch

from quant_lab.observers import (
    MinMaxObserver,
    MSEObserver,
    PercentileObserver,
    build_observer,
)
from quant_lab.quantize import fake_quantize


def test_minmax_observer_covers_seen_range() -> None:
    observer = MinMaxObserver(bits=8, symmetric=True)
    observer.update(torch.tensor([-2.0, -0.5, 1.5]))
    observer.update(torch.tensor([0.25, 3.0]))
    scale, zero = observer.compute_qparams()
    assert zero.item() == 0
    assert scale.item() > 0
    # Symmetric INT8 scale is max_abs / 127.
    assert abs(scale.item() - 3.0 / 127.0) < 1e-6


def test_minmax_asymmetric_zero_point() -> None:
    observer = MinMaxObserver(bits=8, symmetric=False)
    observer.update(torch.linspace(-1.0, 3.0, steps=17))
    scale, zero = observer.compute_qparams()
    assert scale.item() > 0
    assert 0 <= int(zero.item()) <= 255


def test_percentile_observer_clips_outliers() -> None:
    observer = PercentileObserver(bits=8, symmetric=True, percentile=90.0)
    values = torch.cat([torch.linspace(-1.0, 1.0, 200), torch.tensor([50.0, -40.0])])
    observer.update(values)
    scale, _ = observer.compute_qparams()
    minmax = MinMaxObserver(bits=8, symmetric=True)
    minmax.update(values)
    minmax_scale, _ = minmax.compute_qparams()
    assert scale.item() < minmax_scale.item()


def test_mse_observer_returns_finite_params() -> None:
    torch.manual_seed(0)
    observer = MSEObserver(bits=8, symmetric=True, grid_size=16)
    observer.update(torch.randn(512) * 0.4)
    observer.update(torch.tensor([8.0, -7.5]))
    scale, zero = observer.compute_qparams()
    assert torch.isfinite(scale)
    assert scale.item() > 0
    recon = fake_quantize(torch.randn(32), scale, zero, bits=8, symmetric=True)
    assert torch.isfinite(recon).all()


def test_observer_requires_data() -> None:
    observer = MinMaxObserver()
    try:
        observer.compute_qparams()
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_build_observer_unknown_name() -> None:
    try:
        build_observer("histogram")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_empty_update_is_ignored() -> None:
    observer = MinMaxObserver()
    observer.update(torch.empty(0))
    observer.update(torch.tensor([1.0, -1.0]))
    scale, _ = observer.compute_qparams()
    assert scale.item() > 0
