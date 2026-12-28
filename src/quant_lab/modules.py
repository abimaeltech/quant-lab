"""Quantized linear layers that store INT8 or packed INT4 weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from quant_lab.quantize import dequantize_tensor, fake_quantize, quantize_tensor
from quant_lab.types import QuantConfig, QuantizedTensor


class QuantizedLinear(nn.Module):
    """Linear layer with quantized weights and optional activation fake-quant.

    Weights are stored as INT8 or nibble-packed INT4 buffers. The forward pass
    dequantizes on the fly so the module runs on any CPU PyTorch build.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: QuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or QuantConfig()
        self.register_buffer("qweight", torch.empty(0, dtype=torch.int8))
        self.register_buffer("scales", torch.empty(0))
        self.register_buffer("zero_points", torch.empty(0, dtype=torch.int32))
        self.register_buffer("act_scale", torch.empty(0))
        self.register_buffer("act_zero_point", torch.empty(0, dtype=torch.int32))
        self.packed = self.config.bits == 4
        self.orig_shape = (out_features, in_features)
        self.padded_last_dim: int | None = None
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        config: QuantConfig | None = None,
        act_qparams: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> QuantizedLinear:
        """Convert a trained ``nn.Linear`` into a quantized module."""
        config = config or QuantConfig()
        module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            config=config,
        )
        qtensor = quantize_tensor(linear.weight.detach(), config)
        module.load_quantized_weight(qtensor)
        if linear.bias is not None:
            module.bias.data.copy_(linear.bias.detach())
        if act_qparams is not None:
            module.set_activation_qparams(*act_qparams)
        return module

    def load_quantized_weight(self, qtensor: QuantizedTensor) -> None:
        self.qweight = qtensor.data.detach().clone()
        self.scales = qtensor.scales.detach().clone().float()
        self.zero_points = qtensor.zero_points.detach().clone().to(torch.int32)
        self.packed = qtensor.packed
        self.orig_shape = qtensor.orig_shape
        self.padded_last_dim = qtensor.padded_last_dim
        self.config = QuantConfig(
            bits=qtensor.bits,  # type: ignore[arg-type]
            symmetric=qtensor.symmetric,
            scheme=qtensor.scheme,
            group_size=qtensor.group_size or self.config.group_size,
            axis=qtensor.axis,
            quantize_activations=self.config.quantize_activations,
            observer=self.config.observer,
            percentile=self.config.percentile,
        )

    def set_activation_qparams(
        self, scale: torch.Tensor, zero_point: torch.Tensor
    ) -> None:
        self.act_scale = scale.detach().clone().float().reshape(())
        self.act_zero_point = zero_point.detach().clone().to(torch.int32).reshape(())

    def quantized_weight(self) -> QuantizedTensor:
        return QuantizedTensor(
            data=self.qweight,
            scales=self.scales,
            zero_points=self.zero_points,
            bits=self.config.bits,
            symmetric=self.config.symmetric,
            scheme=self.config.scheme,
            group_size=self.config.group_size
            if self.config.scheme == "per-group"
            else None,
            axis=self.config.axis,
            orig_shape=self.orig_shape,
            packed=self.packed,
            padded_last_dim=self.padded_last_dim,
        )

    def dequantize_weight(self) -> torch.Tensor:
        return dequantize_tensor(self.quantized_weight())

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.config.bits}, scheme={self.config.scheme}, "
            f"symmetric={self.config.symmetric}, packed={self.packed}, "
            f"bias={self.bias is not None}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.quantize_activations and self.act_scale.numel() > 0:
            x = fake_quantize(
                x,
                self.act_scale,
                self.act_zero_point,
                bits=self.config.bits,
                symmetric=self.config.symmetric,
            )
        weight = self.dequantize_weight().to(dtype=x.dtype, device=x.device)
        bias = (
            None if self.bias is None else self.bias.to(dtype=x.dtype, device=x.device)
        )
        return F.linear(x, weight, bias)
