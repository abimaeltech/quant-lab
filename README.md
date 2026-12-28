# quant-lab

Post-training INT8/INT4 quantization for PyTorch models, with activation calibration, reconstruction metrics, and real CPU memory/latency benchmarks.

`quant-lab` converts `torch.nn.Linear` layers to quantized modules, stores INT8 weights or nibble-packed INT4 weights, and measures how much accuracy and memory you actually trade on CPU.

## Architecture

```mermaid
flowchart LR
    A[FP32 PyTorch model] --> B[Calibration observers]
    B --> C[Activation scales / zero-points]
    A --> D[Weight quantizer]
    C --> E[QuantizedLinear conversion]
    D --> E
    E --> F[INT8 or packed INT4 model]
    F --> G[MSE / cosine / SNR]
    F --> H[CPU memory and latency]
    G --> I[CLI report]
    H --> I
```

## Features

- INT8 and INT4 affine quantization with symmetric and asymmetric ranges
- Per-tensor, per-channel, and per-group schemes, including non-divisible group sizes
- Real INT4 nibble packing so weight storage shrinks
- `QuantizedLinear` conversion for every `nn.Linear` in a model
- Min-max, percentile, and MSE calibration observers over a dataloader
- Tensor and model-output metrics: MSE, cosine similarity, and SNR (dB)
- CPU parameter/buffer memory measurement and wall-clock latency with warmup
- CLI: `quantize`, `calibrate`, `benchmark`, and `report`

## Installation

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

Requires Python 3.11+.

## CLI

```bash
quant-lab --help
quant-lab calibrate --observer minmax --calib-batches 8
quant-lab quantize --bits 8 --scheme per-channel
quant-lab quantize --bits 4 --scheme per-group --group-size 32
quant-lab benchmark --warmup 10 --iters 40
quant-lab report --bits 8 --observer mse
```

The CLI runs a built-in demo MLP on synthetic CPU batches, so every command is self-contained.

## Python API

```python
import torch
from quant_lab import (
    QuantConfig,
    calibrate_model,
    convert_model,
    layer_reconstruction_report,
    model_output_metrics,
)
from quant_lab.demo import make_demo_model, synthetic_batches

model = make_demo_model(seed=0)
config = QuantConfig(bits=8, scheme="per-channel", observer="minmax")
batches = list(synthetic_batches(num_batches=8, batch_size=32, seed=0))
act = calibrate_model(model, batches, config=config)
qmodel = convert_model(model, config=config, activation_qparams=act)

print(layer_reconstruction_report(model, qmodel)["summary"])
print(model_output_metrics(model, qmodel, torch.randn(32, 128)))
```

## Benchmarks

Numbers below were captured on this repository's CPU verification run. They are measured, not hardcoded into the library.

Captured with `quant-lab benchmark --warmup 10 --iters 40 --batch-size 32` on CPU (PyTorch 2.16.0+cpu, batch 32, demo MLP `128→256→256→32`):

| Model | Bytes | KiB | Mean latency (ms) | p50 (ms) | p95 (ms) | vs FP32 memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 428160 | 418.12 | 0.097 | 0.095 | 0.116 | 1.00x |
| INT8 per-channel | 113024 | 110.38 | 0.480 | 0.378 | 0.438 | 3.79x |
| Packed INT4 per-group | 59776 | 58.38 | 0.674 | 0.667 | 0.742 | 7.16x |

INT8 weight reconstruction on the same demo model (`quant-lab quantize --bits 8 --scheme per-channel`):

- Weight MSE `2.64434e-08`, cosine `0.999992`, SNR `48.1613` dB
- Output MSE `5.17164e-07`, cosine `0.999974`, SNR `42.8516` dB
- Memory `428160 → 113024` bytes (`3.788x`)

Packed INT4 per-group (`--bits 4 --scheme per-group --group-size 32`):

- Weight MSE `8.69933e-06`, cosine `0.997506`, SNR `22.9824` dB
- Output MSE `0.000149477`, cosine `0.992784`, SNR `18.2421` dB
- Memory `428160 → 59776` bytes (`7.163x`)

This reference implementation stores packed integer weights and dequantizes on the forward pass so it runs on stock CPU PyTorch. Memory reduction is therefore real; latency includes that dequantization work and is reported as measured.

## Project structure

```text
src/quant_lab/
  quantize.py       affine INT8/INT4 quantization and dequantization
  packing.py        INT4 nibble pack/unpack
  observers.py      min-max, percentile, and MSE calibration
  calibration.py    dataloader hooks for activation statistics
  modules.py        QuantizedLinear
  convert.py        model conversion
  metrics.py        MSE, cosine similarity, SNR
  benchmark.py      CPU memory and latency
  cli.py            quant-lab console entrypoint
tests/              behavioral tests for every public path
```

## Development

```bash
pytest -q
ruff check .
ruff format --check .
```

## License

MIT. See [LICENSE](LICENSE).
