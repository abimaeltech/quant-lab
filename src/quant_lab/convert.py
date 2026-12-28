"""Replace ``nn.Linear`` modules with :class:`QuantizedLinear`."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from quant_lab.modules import QuantizedLinear
from quant_lab.types import QuantConfig


def _named_linears(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    ]


def _set_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    if name == "":
        raise ValueError("cannot replace the root module")
    parent_name, _, child_name = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child_name, module)


def convert_model(
    model: nn.Module,
    config: QuantConfig | None = None,
    activation_qparams: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    inplace: bool = False,
) -> nn.Module:
    """Return a copy of ``model`` whose Linear layers are quantized."""
    config = config or QuantConfig()
    target = model if inplace else _clone_module(model)
    qparams = activation_qparams or {}
    for name, linear in _named_linears(target):
        act = qparams.get(name)
        quantized = QuantizedLinear.from_linear(linear, config, act_qparams=act)
        _set_submodule(target, name, quantized)
    return target


def quantize_model(
    model: nn.Module,
    config: QuantConfig | None = None,
    activation_qparams: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    inplace: bool = False,
) -> nn.Module:
    """Public alias for :func:`convert_model`."""
    return convert_model(
        model,
        config=config,
        activation_qparams=activation_qparams,
        inplace=inplace,
    )


def _clone_module(model: nn.Module) -> nn.Module:
    import copy

    cloned = copy.deepcopy(model)
    cloned.eval()
    return cloned


def count_quantized_linears(model: nn.Module) -> int:
    return sum(isinstance(m, QuantizedLinear) for m in model.modules())
