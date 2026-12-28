"""CLI smoke tests."""

from __future__ import annotations

import json

from quant_lab.cli import main


def test_help_exits_zero(capsys) -> None:
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("argparse --help should SystemExit")
    captured = capsys.readouterr()
    assert "quantize" in captured.out
    assert "benchmark" in captured.out
    assert "report" in captured.out


def test_quantize_command_prints_metrics(capsys) -> None:
    code = main(
        [
            "quantize",
            "--bits",
            "8",
            "--scheme",
            "per-channel",
            "--batch-size",
            "8",
            "--seed",
            "0",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Quantized" in out
    assert "mse" in out
    assert "compression" in out


def test_calibrate_json(capsys) -> None:
    code = main(
        [
            "calibrate",
            "--observer",
            "minmax",
            "--calib-batches",
            "2",
            "--batch-size",
            "8",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["observer"] == "minmax"
    assert "net.0" in payload["layers"]


def test_benchmark_command_runs(capsys) -> None:
    code = main(
        [
            "benchmark",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--batch-size",
            "8",
            "--group-size",
            "32",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "fp32" in out
    assert "int8" in out
    assert "int4" in out
    assert "mean_ms" in out


def test_report_command_runs(capsys) -> None:
    code = main(
        [
            "report",
            "--bits",
            "8",
            "--calib-batches",
            "2",
            "--batch-size",
            "8",
            "--warmup",
            "1",
            "--iters",
            "3",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "end-to-end report" in out
    assert "int4" in out
