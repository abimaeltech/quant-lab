"""Real CPU memory and latency measurements."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from torch import nn


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def measure_memory(model: nn.Module) -> dict[str, Any]:
    """Measure parameter and buffer storage actually allocated by ``model``."""
    param_bytes = 0
    buffer_bytes = 0
    param_count = 0
    buffer_count = 0
    seen: set[int] = set()

    for tensor in model.parameters():
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        param_bytes += _tensor_nbytes(tensor)
        param_count += int(tensor.numel())

    for tensor in model.buffers():
        ptr = tensor.data_ptr()
        if ptr in seen or tensor.numel() == 0:
            continue
        seen.add(ptr)
        buffer_bytes += _tensor_nbytes(tensor)
        buffer_count += int(tensor.numel())

    total = param_bytes + buffer_bytes
    return {
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "total_bytes": total,
        "total_kib": total / 1024.0,
        "param_count": param_count,
        "buffer_count": buffer_count,
    }


def benchmark_latency(
    model: nn.Module,
    example_input: torch.Tensor,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, float]:
    """Measure CPU wall-clock inference latency with warmup and timed loops."""
    if warmup < 0 or iters <= 0:
        raise ValueError("warmup must be >= 0 and iters must be > 0")
    model.eval()
    device_input = example_input.detach().cpu()
    model_cpu = model.cpu()

    with torch.inference_mode():
        for _ in range(warmup):
            model_cpu(device_input)

        timings: list[float] = []
        for _ in range(iters):
            start = time.perf_counter()
            model_cpu(device_input)
            timings.append(time.perf_counter() - start)

    samples = np.asarray(timings, dtype=np.float64) * 1000.0
    return {
        "mean_ms": float(samples.mean()),
        "std_ms": float(samples.std(ddof=0)),
        "min_ms": float(samples.min()),
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "iters": float(iters),
        "warmup": float(warmup),
    }


def compare_models(
    models: dict[str, nn.Module],
    example_input: torch.Tensor,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, dict[str, Any]]:
    """Benchmark memory and latency for each named model."""
    results: dict[str, dict[str, Any]] = {}
    baseline_bytes: int | None = None
    for name, model in models.items():
        memory = measure_memory(model)
        latency = benchmark_latency(model, example_input, warmup=warmup, iters=iters)
        if baseline_bytes is None:
            baseline_bytes = memory["total_bytes"]
        compression = (
            float(baseline_bytes) / float(memory["total_bytes"])
            if memory["total_bytes"]
            else float("inf")
        )
        results[name] = {
            "memory": memory,
            "latency": latency,
            "compression_vs_first": compression,
        }
    return results
