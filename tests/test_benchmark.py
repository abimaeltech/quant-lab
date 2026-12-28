"""CPU memory and latency measurements are real and ordered."""

from __future__ import annotations

import torch

from quant_lab.benchmark import benchmark_latency, compare_models, measure_memory
from quant_lab.convert import convert_model
from quant_lab.demo import make_demo_model
from quant_lab.types import QuantConfig


def test_memory_int4_smaller_than_int8_smaller_than_fp32() -> None:
    model = make_demo_model(seed=0)
    int8 = convert_model(model, QuantConfig(bits=8, scheme="per-channel"))
    int4 = convert_model(model, QuantConfig(bits=4, scheme="per-group", group_size=32))
    fp_mem = measure_memory(model)["total_bytes"]
    int8_mem = measure_memory(int8)["total_bytes"]
    int4_mem = measure_memory(int4)["total_bytes"]
    assert fp_mem > int8_mem > int4_mem
    # Packed INT4 weights should be well below FP32 storage.
    assert int4_mem < fp_mem * 0.4


def test_latency_returns_positive_real_timings() -> None:
    model = make_demo_model(seed=1)
    inputs = torch.randn(16, 128)
    stats = benchmark_latency(model, inputs, warmup=2, iters=5)
    assert stats["mean_ms"] > 0.0
    assert stats["p50_ms"] > 0.0
    assert stats["p95_ms"] >= stats["min_ms"]
    assert stats["iters"] == 5


def test_compare_models_reports_all_variants() -> None:
    model = make_demo_model(seed=2)
    int8 = convert_model(model, QuantConfig(bits=8))
    results = compare_models(
        {"fp32": model, "int8": int8},
        torch.randn(8, 128),
        warmup=1,
        iters=3,
    )
    assert set(results) == {"fp32", "int8"}
    assert results["int8"]["compression_vs_first"] > 1.0
    assert results["fp32"]["latency"]["mean_ms"] > 0.0
