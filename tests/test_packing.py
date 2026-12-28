"""INT4 pack/unpack behavior."""

from __future__ import annotations

import torch

from quant_lab.packing import pack_int4, unpack_int4


def test_pack_unpack_roundtrip_even_length() -> None:
    values = torch.tensor([-8, -1, 0, 3, 7, 2, -4, 5], dtype=torch.int8)
    packed = pack_int4(values, qmin=-8)
    assert packed.dtype == torch.uint8
    assert packed.numel() == values.numel() // 2
    restored = unpack_int4(packed, values.numel(), qmin=-8)
    assert torch.equal(restored, values)


def test_pack_unpack_odd_length_and_unsigned_range() -> None:
    values = torch.tensor([0, 1, 15, 8, 4], dtype=torch.int8)
    packed = pack_int4(values, qmin=0)
    assert packed.numel() == 3  # padded tail nibble
    restored = unpack_int4(packed, values.numel(), qmin=0)
    assert torch.equal(restored, values)


def test_packed_int4_uses_half_the_bytes_of_int8() -> None:
    values = torch.arange(-8, 8, dtype=torch.int8).repeat(16)
    packed = pack_int4(values, qmin=-8)
    int8_bytes = values.numel() * values.element_size()
    packed_bytes = packed.numel() * packed.element_size()
    assert packed_bytes * 2 == int8_bytes
