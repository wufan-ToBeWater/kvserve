"""GDN temporal-state INT4 policy (geometry/labels only).

The Triton pack/unpack kernels live in ``kvserve.sglang.pd.state.int4_state``; this
module owns the numbers they must agree on (docs/12 §B).
"""
from __future__ import annotations

from dataclasses import dataclass

GDN_INT4_ENV = "QWEN_PD_INT4_GDN"


@dataclass(frozen=True)
class GDNInt4Policy:
    """Pair-wise symmetric INT4 with one scale per ``group`` values."""

    label: str = "gdn-temporal-int4-g128-v1"
    data_format: str = "qwen-gdn-int4-v1"
    group: int = 128
    pair_lanes: int = 64
    bits: int = 4
    levels: int = 7
    scale_divisor: float = 7.0
    header_bytes: int = 8
    scale_bytes: int = 4
    packed_dtype: str = "uint8"
    tile_flag: str = "GDN_TILE"
    int3_flag: str = "GDN_INT3"
    bf16_scale_flag: str = "GDN_BF16_SCALE"

    @property
    def values_per_group(self) -> int:
        return self.group

    @property
    def codes_per_pair(self) -> int:
        return self.bits


GDN_INT4 = GDNInt4Policy()

# Back-compat names used by the kernels / adapters.
GROUP = GDN_INT4.group
PAIR_LANES = GDN_INT4.pair_lanes
HEADER_BYTES = GDN_INT4.header_bytes
SCALE_BYTES = GDN_INT4.scale_bytes
SCALE_DIVISOR = GDN_INT4.scale_divisor
LABEL = GDN_INT4.label


def compact_bits(int3: bool, bf16_scale: bool) -> int:
    """Map the tune AB flags to the on-wire bit width (0 = plain INT4)."""
    if int3:
        return 3
    return 4 if bf16_scale else 0
