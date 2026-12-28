"""Hook observers onto Linear layers and run dataset calibration."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch
from torch import nn

from quant_lab.observers import Observer, build_observer
from quant_lab.types import QuantConfig


def _iter_batches(data: Iterable[Any]) -> Iterator[torch.Tensor]:
    for batch in data:
        if isinstance(batch, torch.Tensor):
            yield batch
        elif isinstance(batch, (list, tuple)):
            first = batch[0]
            if not isinstance(first, torch.Tensor):
                raise TypeError("calibration batches must contain tensors")
            yield first
        elif isinstance(batch, dict):
            if "input" in batch:
                yield batch["input"]
            elif "x" in batch:
                yield batch["x"]
            else:
                raise TypeError("dict batches must contain 'input' or 'x'")
        else:
            raise TypeError(f"unsupported calibration batch type: {type(batch)!r}")


def attach_observers(
    model: nn.Module,
    config: QuantConfig | None = None,
) -> dict[str, Observer]:
    """Register forward pre-hooks that observe Linear inputs."""
    config = config or QuantConfig()
    observers: dict[str, Observer] = {}
    handles: list[Any] = []

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        observer = build_observer(
            config.observer,
            bits=config.bits,
            symmetric=config.symmetric,
            percentile=config.percentile,
        )
        observers[name] = observer

        def _hook(
            _mod: nn.Module,
            inputs: tuple[Any, ...],
            *,
            _observer: Observer = observer,
        ) -> None:
            if not inputs:
                return
            tensor = inputs[0]
            if isinstance(tensor, torch.Tensor):
                _observer.update(tensor)

        handles.append(module.register_forward_pre_hook(_hook))

    model._quant_lab_observer_handles = handles  # type: ignore[attr-defined]
    model._quant_lab_observers = observers  # type: ignore[attr-defined]
    return observers


def detach_observers(model: nn.Module) -> None:
    handles = getattr(model, "_quant_lab_observer_handles", [])
    for handle in handles:
        handle.remove()
    if hasattr(model, "_quant_lab_observer_handles"):
        delattr(model, "_quant_lab_observer_handles")


def calibrate_model(
    model: nn.Module,
    calibration_data: Iterable[Any],
    config: QuantConfig | None = None,
    max_batches: int | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Run calibration and return per-layer activation scales / zero-points."""
    config = config or QuantConfig()
    model.eval()
    observers = attach_observers(model, config)
    try:
        with torch.inference_mode():
            for index, batch in enumerate(_iter_batches(calibration_data)):
                if max_batches is not None and index >= max_batches:
                    break
                model(batch)
    finally:
        detach_observers(model)

    qparams: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, observer in observers.items():
        qparams[name] = observer.compute_qparams()
    return qparams
