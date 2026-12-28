"""Shared configuration and quantized tensor containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Bits = Literal[4, 8]
Scheme = Literal["per-tensor", "per-channel", "per-group"]
ObserverName = Literal["minmax", "percentile", "mse"]


def qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    """Return inclusive integer bounds for the requested bit-width."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        return qmin, qmax
    return 0, (1 << bits) - 1


@dataclass(frozen=True)
class QuantConfig:
    """Weight (and optional activation) quantization settings."""

    bits: Bits = 8
    symmetric: bool = True
    scheme: Scheme = "per-channel"
    group_size: int = 128
    axis: int = 0
    quantize_activations: bool = False
    observer: ObserverName = "minmax"
    percentile: float = 99.99

    def __post_init__(self) -> None:
        if self.bits not in (4, 8):
            raise ValueError(f"bits must be 4 or 8, got {self.bits}")
        if self.scheme not in ("per-tensor", "per-channel", "per-group"):
            raise ValueError(f"unsupported scheme: {self.scheme}")
        if self.scheme == "per-group" and self.group_size <= 0:
            raise ValueError("group_size must be positive for per-group quantization")
        if not 0.0 < self.percentile <= 100.0:
            raise ValueError("percentile must be in (0, 100]")
        qrange(self.bits, self.symmetric)


@dataclass
class QuantizedTensor:
    """Integer weights plus the affine parameters needed to reconstruct them."""

    data: torch.Tensor
    scales: torch.Tensor
    zero_points: torch.Tensor
    bits: int
    symmetric: bool
    scheme: Scheme
    group_size: int | None
    axis: int
    orig_shape: tuple[int, ...]
    packed: bool = False
    padded_last_dim: int | None = None

    @property
    def qmin(self) -> int:
        return qrange(self.bits, self.symmetric)[0]

    @property
    def qmax(self) -> int:
        return qrange(self.bits, self.symmetric)[1]

    def nbytes(self) -> int:
        """Storage used by integer payload, scales, and zero-points."""
        total = self.data.numel() * self.data.element_size()
        total += self.scales.numel() * self.scales.element_size()
        total += self.zero_points.numel() * self.zero_points.element_size()
        return total
