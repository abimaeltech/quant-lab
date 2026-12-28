"""Command-line interface for quant-lab."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import torch

from quant_lab.benchmark import compare_models, measure_memory
from quant_lab.calibration import calibrate_model
from quant_lab.convert import convert_model, count_quantized_linears
from quant_lab.demo import example_input, make_demo_model, synthetic_batches
from quant_lab.metrics import layer_reconstruction_report, model_output_metrics
from quant_lab.types import QuantConfig


def _add_quant_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    parser.add_argument(
        "--scheme",
        choices=("per-tensor", "per-channel", "per-group"),
        default="per-channel",
    )
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument(
        "--symmetric",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use symmetric quantization (disable with --no-symmetric).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--quantize-activations",
        action="store_true",
        help="Fake-quantize Linear inputs using calibrated activation ranges.",
    )
    parser.add_argument(
        "--observer",
        choices=("minmax", "percentile", "mse"),
        default="minmax",
    )
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--calib-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-lab",
        description=(
            "Post-training INT8/INT4 quantization with calibration, "
            "reconstruction metrics, and CPU benchmarks."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    quantize = sub.add_parser(
        "quantize", help="Quantize the demo MLP and report error."
    )
    _add_quant_flags(quantize)
    quantize.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON."
    )

    calibrate = sub.add_parser(
        "calibrate", help="Run activation calibration on the demo MLP."
    )
    _add_quant_flags(calibrate)
    calibrate.add_argument("--json", action="store_true")

    benchmark = sub.add_parser(
        "benchmark",
        help="Measure FP32 vs INT8 vs packed INT4 CPU memory and latency.",
    )
    _add_quant_flags(benchmark)
    benchmark.add_argument("--warmup", type=int, default=10)
    benchmark.add_argument("--iters", type=int, default=40)
    benchmark.add_argument("--json", action="store_true")

    report = sub.add_parser(
        "report",
        help="Run calibration, quantization, metrics, and CPU benchmarks end-to-end.",
    )
    _add_quant_flags(report)
    report.add_argument("--warmup", type=int, default=8)
    report.add_argument("--iters", type=int, default=30)
    report.add_argument("--json", action="store_true")

    return parser


def _config_from_args(args: argparse.Namespace) -> QuantConfig:
    return QuantConfig(
        bits=args.bits,
        symmetric=args.symmetric,
        scheme=args.scheme,
        group_size=args.group_size,
        quantize_activations=args.quantize_activations,
        observer=args.observer,
        percentile=args.percentile,
    )


def _format_float(value: float) -> str:
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return f"{value:.6g}"


def _print_metrics(title: str, metrics: dict[str, float]) -> None:
    print(title)
    for key, value in metrics.items():
        print(f"  {key}: {_format_float(float(value))}")


def _maybe_calibrate(
    model: torch.nn.Module, args: argparse.Namespace, config: QuantConfig
) -> dict[str, tuple[torch.Tensor, torch.Tensor]] | None:
    if not config.quantize_activations:
        return None
    data = synthetic_batches(
        num_batches=args.calib_batches,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    return calibrate_model(model, data, config=config)


def cmd_calibrate(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    model = make_demo_model(args.seed)
    data = synthetic_batches(
        num_batches=args.calib_batches,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    qparams = calibrate_model(model, data, config=config)
    payload = {
        name: {
            "scale": float(scale.reshape(-1)[0].item()),
            "zero_point": int(zp.reshape(-1)[0].item()),
        }
        for name, (scale, zp) in qparams.items()
    }
    if args.json:
        print(json.dumps({"observer": config.observer, "layers": payload}, indent=2))
        return 0
    print(f"Calibrated {len(payload)} Linear layers with {config.observer} observer")
    for name, values in payload.items():
        print(
            f"  {name}: scale={values['scale']:.6g} zero_point={values['zero_point']}"
        )
    return 0


def cmd_quantize(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    fp_model = make_demo_model(args.seed)
    act = _maybe_calibrate(fp_model, args, config)
    q_model = convert_model(fp_model, config=config, activation_qparams=act)
    inputs = example_input(batch_size=args.batch_size, seed=args.seed + 1)
    layer_report = layer_reconstruction_report(fp_model, q_model)
    output_metrics = model_output_metrics(fp_model, q_model, inputs)
    payload = {
        "config": {
            "bits": config.bits,
            "scheme": config.scheme,
            "symmetric": config.symmetric,
            "group_size": config.group_size,
            "quantize_activations": config.quantize_activations,
        },
        "quantized_linears": count_quantized_linears(q_model),
        "weights": layer_report,
        "outputs": output_metrics,
        "memory": {
            "fp32": measure_memory(fp_model),
            "quantized": measure_memory(q_model),
        },
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(
        f"Quantized {payload['quantized_linears']} Linear layers "
        f"(INT{config.bits}, {config.scheme}, "
        f"{'symmetric' if config.symmetric else 'asymmetric'})"
    )
    _print_metrics("Weight reconstruction (mean over layers):", layer_report["summary"])
    _print_metrics("Model output reconstruction:", output_metrics)
    fp_bytes = payload["memory"]["fp32"]["total_bytes"]
    q_bytes = payload["memory"]["quantized"]["total_bytes"]
    print("Memory:")
    print(f"  fp32_bytes: {fp_bytes}")
    print(f"  quantized_bytes: {q_bytes}")
    print(f"  compression: {fp_bytes / q_bytes:.3f}x")
    return 0


def _quantize_pair(
    args: argparse.Namespace,
) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    fp_model = make_demo_model(args.seed)
    int8_cfg = QuantConfig(
        bits=8,
        symmetric=args.symmetric,
        scheme=args.scheme if args.scheme != "per-group" else "per-channel",
        group_size=args.group_size,
        quantize_activations=False,
    )
    int4_cfg = QuantConfig(
        bits=4,
        symmetric=args.symmetric,
        scheme="per-group",
        group_size=args.group_size,
        quantize_activations=False,
    )
    int8_model = convert_model(fp_model, config=int8_cfg)
    int4_model = convert_model(fp_model, config=int4_cfg)
    return fp_model, int8_model, int4_model


def cmd_benchmark(args: argparse.Namespace) -> int:
    fp_model, int8_model, int4_model = _quantize_pair(args)
    inputs = example_input(batch_size=args.batch_size, seed=args.seed + 1)
    results = compare_models(
        {"fp32": fp_model, "int8": int8_model, "int4": int4_model},
        inputs,
        warmup=args.warmup,
        iters=args.iters,
    )
    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    print(
        "CPU benchmark  "
        f"batch={args.batch_size}  warmup={args.warmup}  iters={args.iters}"
    )
    print(
        f"{'model':<8} {'bytes':>10} {'KiB':>10} {'mean_ms':>10} "
        f"{'p50_ms':>10} {'p95_ms':>10} {'vs_fp32':>8}"
    )
    for name, row in results.items():
        mem = row["memory"]
        lat = row["latency"]
        print(
            f"{name:<8} {mem['total_bytes']:10d} {mem['total_kib']:10.2f} "
            f"{lat['mean_ms']:10.3f} {lat['p50_ms']:10.3f} {lat['p95_ms']:10.3f} "
            f"{row['compression_vs_first']:7.2f}x"
        )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    fp_model = make_demo_model(args.seed)
    data = list(
        synthetic_batches(
            num_batches=args.calib_batches,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    )
    act = calibrate_model(fp_model, data, config=config)
    q_config = QuantConfig(
        bits=config.bits,
        symmetric=config.symmetric,
        scheme=config.scheme,
        group_size=config.group_size,
        quantize_activations=True,
        observer=config.observer,
        percentile=config.percentile,
    )
    q_model = convert_model(fp_model, config=q_config, activation_qparams=act)
    inputs = example_input(batch_size=args.batch_size, seed=args.seed + 1)
    layer_report = layer_reconstruction_report(fp_model, q_model)
    output_metrics = model_output_metrics(fp_model, q_model, inputs)
    fp_model_b, int8_model, int4_model = _quantize_pair(args)
    bench = compare_models(
        {"fp32": fp_model_b, "int8": int8_model, "int4": int4_model},
        inputs,
        warmup=args.warmup,
        iters=args.iters,
    )
    payload: dict[str, Any] = {
        "calibration_layers": {
            name: {
                "scale": float(scale.reshape(-1)[0].item()),
                "zero_point": int(zp.reshape(-1)[0].item()),
            }
            for name, (scale, zp) in act.items()
        },
        "weights": layer_report,
        "outputs": output_metrics,
        "benchmark": bench,
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    print("quant-lab end-to-end report")
    print(
        f"config: INT{config.bits} {config.scheme} "
        f"{'symmetric' if config.symmetric else 'asymmetric'} "
        f"observer={config.observer}"
    )
    print(f"calibrated layers: {len(act)}")
    for name, values in payload["calibration_layers"].items():
        print(
            f"  {name}: scale={values['scale']:.6g} zero_point={values['zero_point']}"
        )
    _print_metrics("Weight reconstruction (mean over layers):", layer_report["summary"])
    _print_metrics("Model output reconstruction:", output_metrics)
    print("CPU memory / latency:")
    for name, row in bench.items():
        mem = row["memory"]
        lat = row["latency"]
        print(
            f"  {name}: {mem['total_bytes']} bytes, "
            f"mean {lat['mean_ms']:.3f} ms, p95 {lat['p95_ms']:.3f} ms, "
            f"{row['compression_vs_first']:.2f}x vs fp32"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {
        "quantize": cmd_quantize,
        "calibrate": cmd_calibrate,
        "benchmark": cmd_benchmark,
        "report": cmd_report,
    }
    try:
        return commands[args.command](args)
    except Exception as exc:  # pragma: no cover - CLI surface
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
