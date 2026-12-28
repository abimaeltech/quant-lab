"""Post-training INT8/INT4 quantization toolkit."""

from quant_lab.benchmark import benchmark_latency, compare_models, measure_memory
from quant_lab.calibration import calibrate_model
from quant_lab.convert import convert_model, quantize_model
from quant_lab.metrics import (
    cosine_similarity,
    layer_reconstruction_report,
    model_output_metrics,
    mse,
    snr_db,
)
from quant_lab.modules import QuantizedLinear
from quant_lab.observers import MinMaxObserver, MSEObserver, PercentileObserver
from quant_lab.packing import pack_int4, unpack_int4
from quant_lab.quantize import dequantize_tensor, fake_quantize, quantize_tensor
from quant_lab.types import QuantConfig, QuantizedTensor

__version__ = "0.1.0"

__all__ = [
    "MSEObserver",
    "MinMaxObserver",
    "PercentileObserver",
    "QuantConfig",
    "QuantizedLinear",
    "QuantizedTensor",
    "benchmark_latency",
    "calibrate_model",
    "compare_models",
    "convert_model",
    "cosine_similarity",
    "dequantize_tensor",
    "fake_quantize",
    "layer_reconstruction_report",
    "measure_memory",
    "model_output_metrics",
    "mse",
    "pack_int4",
    "quantize_model",
    "quantize_tensor",
    "snr_db",
    "unpack_int4",
    "__version__",
]
