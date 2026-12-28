"""Tensor-level and model-level reconstruction metrics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from quant_lab.modules import QuantizedLinear


def _as_float(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().float().reshape(-1)


def mse(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Mean squared error between two tensors."""
    ref = _as_float(reference)
    cand = _as_float(candidate)
    if ref.numel() != cand.numel():
        raise ValueError("mse requires tensors with the same number of elements")
    if ref.numel() == 0:
        return 0.0
    return torch.mean((ref - cand) ** 2).item()


def cosine_similarity(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    """Cosine similarity of flattened tensors. Zero vectors return 1 if equal."""
    ref = _as_float(reference)
    cand = _as_float(candidate)
    if ref.numel() != cand.numel():
        raise ValueError("cosine similarity requires matching element counts")
    if ref.numel() == 0:
        return 1.0
    ref_norm = torch.linalg.vector_norm(ref)
    cand_norm = torch.linalg.vector_norm(cand)
    if ref_norm.item() == 0.0 and cand_norm.item() == 0.0:
        return 1.0
    if ref_norm.item() == 0.0 or cand_norm.item() == 0.0:
        return 0.0
    cosine = torch.dot(ref, cand).item() / (ref_norm.item() * cand_norm.item())
    return max(-1.0, min(1.0, cosine))


def snr_db(
    reference: torch.Tensor, candidate: torch.Tensor, eps: float = 1e-12
) -> float:
    """Signal-to-noise ratio in decibels.

    ``SNR = 10 * log10(signal_power / noise_power)``. Identical tensors yield
    ``+inf``; a zero reference with non-zero error yields ``-inf``.
    """
    ref = _as_float(reference)
    cand = _as_float(candidate)
    if ref.numel() != cand.numel():
        raise ValueError("snr requires tensors with the same number of elements")
    if ref.numel() == 0:
        return float("inf")
    signal = torch.mean(ref**2).item()
    noise = torch.mean((ref - cand) ** 2).item()
    if noise <= eps:
        return float("inf")
    if signal <= eps:
        return float("-inf")
    return float(10.0 * torch.log10(torch.tensor(signal / noise)).item())


def tensor_metrics(
    reference: torch.Tensor, candidate: torch.Tensor
) -> dict[str, float]:
    return {
        "mse": mse(reference, candidate),
        "cosine": cosine_similarity(reference, candidate),
        "snr_db": snr_db(reference, candidate),
    }


def _first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (list, tuple)) and output:
        return _first_tensor(output[0])
    raise TypeError(
        "model output must be a tensor or a non-empty tuple/list of tensors"
    )


def model_output_metrics(
    reference_model: nn.Module,
    candidate_model: nn.Module,
    inputs: torch.Tensor | Iterable[torch.Tensor],
) -> dict[str, float]:
    """Compare model outputs on one tensor or an iterable of batches."""
    reference_model.eval()
    candidate_model.eval()
    batches: list[torch.Tensor]
    if isinstance(inputs, torch.Tensor):
        batches = [inputs]
    else:
        batches = list(inputs)
    if not batches:
        raise ValueError("at least one input batch is required")

    ref_outs: list[torch.Tensor] = []
    cand_outs: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in batches:
            ref_outs.append(_first_tensor(reference_model(batch)).detach().cpu())
            cand_outs.append(_first_tensor(candidate_model(batch)).detach().cpu())
    reference = torch.cat([t.reshape(t.shape[0], -1) for t in ref_outs], dim=0)
    candidate = torch.cat([t.reshape(t.shape[0], -1) for t in cand_outs], dim=0)
    metrics = tensor_metrics(reference, candidate)
    metrics["num_batches"] = float(len(batches))
    return metrics


def layer_reconstruction_report(
    fp_model: nn.Module,
    quantized_model: nn.Module,
) -> dict[str, Any]:
    """Compare each quantized Linear weight against its FP32 source."""
    fp_linears = {
        name: module
        for name, module in fp_model.named_modules()
        if isinstance(module, nn.Linear)
    }
    layers: dict[str, dict[str, float]] = {}
    for name, module in quantized_model.named_modules():
        if not isinstance(module, QuantizedLinear):
            continue
        if name not in fp_linears:
            continue
        source = fp_linears[name].weight.detach()
        recon = module.dequantize_weight().detach()
        layers[name] = tensor_metrics(source, recon)
        layers[name]["weight_mse"] = layers[name]["mse"]

    if not layers:
        summary = {"mse": 0.0, "cosine": 1.0, "snr_db": float("inf"), "num_layers": 0.0}
    else:
        summary = {
            "mse": sum(v["mse"] for v in layers.values()) / len(layers),
            "cosine": sum(v["cosine"] for v in layers.values()) / len(layers),
            "snr_db": sum(
                v["snr_db"] for v in layers.values() if v["snr_db"] != float("inf")
            )
            / max(1, sum(1 for v in layers.values() if v["snr_db"] != float("inf"))),
            "num_layers": float(len(layers)),
        }
        if all(v["snr_db"] == float("inf") for v in layers.values()):
            summary["snr_db"] = float("inf")
    return {"layers": layers, "summary": summary}
