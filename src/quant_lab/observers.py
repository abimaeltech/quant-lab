"""Calibration observers that estimate activation scales from data."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from quant_lab.quantize import fake_quantize
from quant_lab.types import qrange


class Observer(nn.Module, ABC):
    """Collect activation statistics and emit affine quantization parameters."""

    def __init__(
        self,
        bits: int = 8,
        symmetric: bool = True,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.symmetric = symmetric
        self.eps = eps
        self.qmin, self.qmax = qrange(bits, symmetric)
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self.num_batches = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.update(x)
        return x

    @abstractmethod
    def update(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    @abstractmethod
    def compute_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _track_minmax(self, x: torch.Tensor) -> None:
        detached = x.detach().float()
        self.min_val = torch.minimum(self.min_val, detached.amin())
        self.max_val = torch.maximum(self.max_val, detached.amax())
        self.num_batches += 1

    def _affine_from_range(
        self, min_val: torch.Tensor, max_val: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.symmetric:
            max_abs = torch.maximum(min_val.abs(), max_val.abs()).clamp_min(self.eps)
            scale = max_abs / float(self.qmax)
            zero = torch.zeros((), dtype=torch.int32, device=scale.device)
            return scale.reshape(()), zero

        min_clamped = torch.minimum(min_val, torch.zeros_like(min_val))
        max_clamped = torch.maximum(max_val, torch.zeros_like(max_val))
        scale = ((max_clamped - min_clamped) / float(self.qmax - self.qmin)).clamp_min(
            self.eps
        )
        zero = torch.round(self.qmin - min_clamped / scale).clamp(self.qmin, self.qmax)
        return scale.reshape(()), zero.to(torch.int32).reshape(())


class MinMaxObserver(Observer):
    """Classic min-max observer using the full observed range."""

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        self._track_minmax(x)

    def compute_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_batches == 0:
            raise RuntimeError("MinMaxObserver has not seen any calibration data")
        return self._affine_from_range(self.min_val, self.max_val)


class PercentileObserver(Observer):
    """Clip extreme activations using a percentile of collected samples."""

    def __init__(
        self,
        bits: int = 8,
        symmetric: bool = True,
        percentile: float = 99.99,
        max_samples: int = 100_000,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(bits=bits, symmetric=symmetric, eps=eps)
        if not 0.0 < percentile <= 100.0:
            raise ValueError("percentile must be in (0, 100]")
        self.percentile = percentile
        self.max_samples = max_samples
        self._samples: list[torch.Tensor] = []
        self._sample_count = 0

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        self._track_minmax(x)
        flat = x.detach().float().reshape(-1).cpu()
        remaining = self.max_samples - self._sample_count
        if remaining <= 0:
            return
        if flat.numel() > remaining:
            idx = torch.randperm(flat.numel())[:remaining]
            flat = flat[idx]
        self._samples.append(flat)
        self._sample_count += int(flat.numel())

    def compute_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_batches == 0 or not self._samples:
            raise RuntimeError("PercentileObserver has not seen any calibration data")
        samples = torch.cat(self._samples)
        if self.symmetric:
            clip = torch.quantile(samples.abs(), self.percentile / 100.0)
            clip = clip.clamp_min(self.eps)
            return self._affine_from_range(-clip, clip)

        tail = (100.0 - self.percentile) / 2.0
        low = torch.quantile(samples, tail / 100.0)
        high = torch.quantile(samples, 1.0 - tail / 100.0)
        return self._affine_from_range(low, high)


class MSEObserver(Observer):
    """Search a clipping range that minimizes reconstruction MSE."""

    def __init__(
        self,
        bits: int = 8,
        symmetric: bool = True,
        grid_size: int = 80,
        max_samples: int = 50_000,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(bits=bits, symmetric=symmetric, eps=eps)
        if grid_size < 2:
            raise ValueError("grid_size must be >= 2")
        self.grid_size = grid_size
        self.max_samples = max_samples
        self._samples: list[torch.Tensor] = []
        self._sample_count = 0

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        self._track_minmax(x)
        flat = x.detach().float().reshape(-1).cpu()
        remaining = self.max_samples - self._sample_count
        if remaining <= 0:
            return
        if flat.numel() > remaining:
            idx = torch.randperm(flat.numel())[:remaining]
            flat = flat[idx]
        self._samples.append(flat)
        self._sample_count += int(flat.numel())

    def compute_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_batches == 0 or not self._samples:
            raise RuntimeError("MSEObserver has not seen any calibration data")
        samples = torch.cat(self._samples)
        best_mse = float("inf")
        best = self._affine_from_range(self.min_val.cpu(), self.max_val.cpu())

        if self.symmetric:
            max_abs = torch.maximum(self.min_val.abs(), self.max_val.abs()).clamp_min(
                self.eps
            )
            for i in range(self.grid_size):
                ratio = 0.3 + 0.7 * (i / (self.grid_size - 1))
                clip = (max_abs * ratio).cpu()
                scale, zero = self._affine_from_range(-clip, clip)
                recon = fake_quantize(samples, scale, zero, self.bits, True)
                mse = torch.mean((samples - recon) ** 2).item()
                if mse < best_mse:
                    best_mse = mse
                    best = (scale, zero)
            return best

        min_val = self.min_val.cpu()
        max_val = self.max_val.cpu()
        for i in range(self.grid_size):
            ratio = 0.3 + 0.7 * (i / (self.grid_size - 1))
            # Shrink both tails toward zero while keeping the observed sign.
            low = min_val * ratio if min_val < 0 else min_val
            high = max_val * ratio if max_val > 0 else max_val
            scale, zero = self._affine_from_range(low, high)
            recon = fake_quantize(samples, scale, zero, self.bits, False)
            mse = torch.mean((samples - recon) ** 2).item()
            if mse < best_mse:
                best_mse = mse
                best = (scale, zero)
        return best


def build_observer(
    name: str,
    *,
    bits: int = 8,
    symmetric: bool = True,
    percentile: float = 99.99,
) -> Observer:
    """Factory for supported calibration observers."""
    key = name.lower()
    if key in {"minmax", "min-max", "min_max"}:
        return MinMaxObserver(bits=bits, symmetric=symmetric)
    if key in {"percentile", "pct"}:
        return PercentileObserver(bits=bits, symmetric=symmetric, percentile=percentile)
    if key in {"mse", "mse-based"}:
        return MSEObserver(bits=bits, symmetric=symmetric)
    raise ValueError(f"unknown observer: {name}")
