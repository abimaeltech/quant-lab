"""Affine quantization, dequantization, and fake-quant helpers."""

from __future__ import annotations

import torch

from quant_lab.packing import pack_int4, unpack_int4
from quant_lab.types import QuantConfig, QuantizedTensor, Scheme, qrange


def _safe_scale(numer: torch.Tensor, denom: float) -> torch.Tensor:
    scale = numer / denom
    return torch.where(scale > 0, scale, torch.ones_like(scale))


def _pad_last_dim(tensor: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    last = tensor.shape[-1]
    remainder = last % multiple
    if remainder == 0:
        return tensor, last
    pad = multiple - remainder
    padded = torch.nn.functional.pad(tensor, (0, pad))
    return padded, last


def _reshape_for_scheme(
    tensor: torch.Tensor,
    scheme: Scheme,
    axis: int,
    group_size: int,
) -> tuple[torch.Tensor, tuple[int, ...], int | None]:
    """Return a view whose last dimension is the reduction axis."""
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)

    if scheme == "per-tensor":
        return tensor.reshape(1, -1), tuple(tensor.shape), None

    if scheme == "per-channel":
        if tensor.ndim == 1:
            return tensor.reshape(-1, 1), tuple(tensor.shape), None
        axis = axis % tensor.ndim
        moved = tensor.movedim(axis, 0)
        leading = moved.shape[0]
        return moved.reshape(leading, -1), tuple(tensor.shape), None

    # per-group: groups run along the last dimension of 2-D weights by default.
    if tensor.ndim == 1:
        work = tensor.reshape(1, -1)
        orig_shape = tuple(tensor.shape)
    else:
        axis = axis % tensor.ndim
        work = tensor.movedim(axis, 0)
        orig_shape = tuple(tensor.shape)
        leading = work.shape[0]
        work = work.reshape(leading, -1)

    padded, orig_last = _pad_last_dim(work, group_size)
    n_groups = padded.shape[-1] // group_size
    grouped = padded.reshape(padded.shape[0], n_groups, group_size)
    return grouped, orig_shape, orig_last


def compute_qparams(
    tensor: torch.Tensor,
    config: QuantConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute broadcastable scales and integer zero-points."""
    qmin, qmax = qrange(config.bits, config.symmetric)
    grouped, _, _ = _reshape_for_scheme(
        tensor.detach().float(), config.scheme, config.axis, config.group_size
    )
    reduce_dims = tuple(range(1, grouped.ndim))

    if config.symmetric:
        max_abs = grouped.abs().amax(dim=reduce_dims)
        scales = _safe_scale(max_abs, float(qmax))
        zero_points = torch.zeros_like(scales, dtype=torch.int32)
        return scales, zero_points

    min_val = grouped.amin(dim=reduce_dims)
    max_val = grouped.amax(dim=reduce_dims)
    # Include zero so the reconstructed range can represent a true zero.
    min_val = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val = torch.maximum(max_val, torch.zeros_like(max_val))
    scales = _safe_scale(max_val - min_val, float(qmax - qmin))
    zero_points = torch.round(qmin - min_val / scales).clamp(qmin, qmax).to(torch.int32)
    return scales, zero_points


def _broadcast_qparams(
    grouped: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    view_shape = list(scales.shape) + [1] * (grouped.ndim - scales.ndim)
    scale_b = scales.reshape(view_shape)
    zp_b = zero_points.reshape(view_shape).to(grouped.dtype)
    return scale_b, zp_b


def _restore_shape(
    grouped: torch.Tensor,
    orig_shape: tuple[int, ...],
    scheme: Scheme,
    axis: int,
    padded_last_dim: int | None,
) -> torch.Tensor:
    if scheme == "per-tensor":
        return grouped.reshape(orig_shape)

    if scheme == "per-channel":
        if len(orig_shape) == 1:
            return grouped.reshape(orig_shape)
        leading = orig_shape[axis % len(orig_shape)]
        rest = 1
        for dim_index, size in enumerate(orig_shape):
            if dim_index != (axis % len(orig_shape)):
                rest *= size
        restored = grouped.reshape(leading, rest)
        return restored.movedim(0, axis % len(orig_shape)).reshape(orig_shape)

    # per-group
    if len(orig_shape) == 1:
        flat = grouped.reshape(-1)
        if padded_last_dim is not None:
            flat = flat[:padded_last_dim]
        return flat.reshape(orig_shape)

    axis_n = axis % len(orig_shape)
    leading = orig_shape[axis_n]
    grouped_2d = grouped.reshape(leading, -1)
    if padded_last_dim is not None:
        grouped_2d = grouped_2d[:, :padded_last_dim]
    rest_shape = [orig_shape[i] for i in range(len(orig_shape)) if i != axis_n]
    restored = grouped_2d.reshape(leading, *rest_shape)
    return restored.movedim(0, axis_n)


def quantize_tensor(
    tensor: torch.Tensor,
    config: QuantConfig | None = None,
    *,
    scales: torch.Tensor | None = None,
    zero_points: torch.Tensor | None = None,
    pack: bool | None = None,
) -> QuantizedTensor:
    """Quantize a floating-point tensor to INT8 or packed INT4."""
    config = config or QuantConfig()
    qmin, qmax = qrange(config.bits, config.symmetric)
    source = tensor.detach().float()
    if scales is None or zero_points is None:
        scales, zero_points = compute_qparams(source, config)

    grouped, orig_shape, padded_last = _reshape_for_scheme(
        source, config.scheme, config.axis, config.group_size
    )
    scale_b, zp_b = _broadcast_qparams(grouped, scales, zero_points)
    quantized = torch.round(grouped / scale_b) + zp_b
    quantized = quantized.clamp(qmin, qmax)

    should_pack = config.bits == 4 if pack is None else pack
    if should_pack:
        payload = pack_int4(quantized, qmin)
        packed = True
    elif config.symmetric:
        payload = quantized.to(torch.int8).contiguous()
        packed = False
    else:
        # Asymmetric INT8 occupies the unsigned range [0, 255].
        payload = quantized.to(torch.uint8).contiguous()
        packed = False

    return QuantizedTensor(
        data=payload,
        scales=scales.detach().clone(),
        zero_points=zero_points.detach().clone(),
        bits=config.bits,
        symmetric=config.symmetric,
        scheme=config.scheme,
        group_size=config.group_size if config.scheme == "per-group" else None,
        axis=config.axis,
        orig_shape=orig_shape,
        packed=packed,
        padded_last_dim=padded_last,
    )


def dequantize_tensor(qtensor: QuantizedTensor) -> torch.Tensor:
    """Reconstruct a float tensor from a :class:`QuantizedTensor`."""
    # Rebuild the grouped integer layout from the original shape metadata.
    placeholder = torch.zeros(qtensor.orig_shape, dtype=torch.float32)
    grouped_template, _, padded_last = _reshape_for_scheme(
        placeholder,
        qtensor.scheme,
        qtensor.axis,
        qtensor.group_size or 128,
    )
    numel = grouped_template.numel()
    if qtensor.packed:
        integers = unpack_int4(qtensor.data, numel, qtensor.qmin).reshape(
            grouped_template.shape
        )
    else:
        integers = qtensor.data.reshape(grouped_template.shape)

    scale_b, zp_b = _broadcast_qparams(
        integers.float(), qtensor.scales, qtensor.zero_points
    )
    restored = (integers.float() - zp_b) * scale_b
    return _restore_shape(
        restored,
        qtensor.orig_shape,
        qtensor.scheme,
        qtensor.axis,
        qtensor.padded_last_dim if qtensor.padded_last_dim is not None else padded_last,
    )


def fake_quantize(
    tensor: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    bits: int,
    symmetric: bool,
) -> torch.Tensor:
    """Quantize then immediately dequantize, keeping a float dtype."""
    qmin, qmax = qrange(bits, symmetric)
    scale = scales.to(dtype=tensor.dtype, device=tensor.device)
    zp = zero_points.to(dtype=tensor.dtype, device=tensor.device)
    quantized = torch.round(tensor / scale) + zp
    quantized = quantized.clamp(qmin, qmax)
    return (quantized - zp) * scale


def quantization_error(
    original: torch.Tensor, qtensor: QuantizedTensor
) -> torch.Tensor:
    """Return the dequantized reconstruction of ``original``."""
    recon = dequantize_tensor(qtensor)
    return original.detach().float() - recon
