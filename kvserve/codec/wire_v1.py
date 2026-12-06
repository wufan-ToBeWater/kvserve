"""Shared P/D split wire contract (independent of MixHQ tables)."""
from __future__ import annotations

import hashlib

ROOM_BIT = 1 << 26
LC_CHUNK = 16384
MAX_CHUNKS = 4096
DEFAULT_ALGORITHM = "TUPL8_1 BIT_8 RZE_2"
DEFAULT_CHAIN_ID = 2753602  # from lc_opt_meta.json algorithms[DEFAULT_ALGORITHM]


def align(value: int) -> int:
    return (value + 7) & ~7


def digest(tensors) -> str:
    sha = hashlib.sha256()
    for tensor in tensors:
        sha.update(tensor.cpu().numpy())
    return sha.hexdigest()


def pack_extra(
    tokens: int,
    k_size: int,
    k_compressed: bool,
    v_size: int,
    v_compressed: bool,
    checks,
    k_mode: int = 0,
    v_mode: int = 0,
) -> list:
    """8-tuple header carried alongside the Mooncake transfer."""
    return [tokens, k_size, k_compressed, v_size, v_compressed, checks, k_mode, v_mode]


def unpack_extra(extra) -> tuple:
    if len(extra) != 8:
        raise ValueError("Invalid split LC header")
    return tuple(extra)


def lc_payload_length(wire) -> int:
    if wire.numel() < 8:
        raise ValueError("Invalid LC header")
    import torch

    return int(wire[:8].view(torch.int64).item())
