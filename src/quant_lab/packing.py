"""Nibble packing for INT4 payloads."""

from __future__ import annotations

import torch


def pack_int4(values: torch.Tensor, qmin: int) -> torch.Tensor:
    """Pack integer values into unsigned nibbles stored two-per-byte.

    Values are shifted by ``qmin`` so the stored nibble is in ``[0, 15]``.
    An odd-length tail is padded with a zero nibble.
    """
    if values.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        values = values.to(torch.int16)
    flat = values.reshape(-1).to(torch.int16)
    unsigned = (flat - int(qmin)).clamp(0, 15).to(torch.uint8)
    if unsigned.numel() % 2 == 1:
        unsigned = torch.cat([unsigned, unsigned.new_zeros(1)])
    low = unsigned[0::2]
    high = unsigned[1::2]
    return (low | (high << 4)).contiguous()


def unpack_int4(packed: torch.Tensor, numel: int, qmin: int) -> torch.Tensor:
    """Unpack a nibble buffer back to integer values of length ``numel``."""
    if packed.dtype != torch.uint8:
        packed = packed.to(torch.uint8)
    flat = packed.reshape(-1)
    low = flat & 0x0F
    high = (flat >> 4) & 0x0F
    unsigned = torch.empty(flat.numel() * 2, dtype=torch.int16, device=packed.device)
    unsigned[0::2] = low.to(torch.int16)
    unsigned[1::2] = high.to(torch.int16)
    unsigned = unsigned[:numel]
    return (unsigned + int(qmin)).to(torch.int8)
