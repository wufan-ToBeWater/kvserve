"""Qwen P/D aux **state policy** (strategy only; transport lives in ``sglang/pd/state``).

Kept SGLang-free so ``scripts/check_profiles_312.py`` can validate it without a DCU.
The transfer / registration code stays in ``kvserve.sglang.pd.state`` (docs/11-12).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# Wire/state data format shared by PLE / QSA / aux payloads.
DATA_FORMAT = "qwen-pd-v1"

# State kinds as registered through SGLang's ``StateType`` enum (names, not members,
# so this module stays importable without SGLang).
STATE_KINDS = ("QWEN_PLE", "QWEN_QSA_RING", "QWEN_QSA_PAGES", "QWEN_QSA_FP8")

# Env switches: Release ``launch_worker.sh`` semantics, kept as named constants.
LC_POOL_ENV = "QWEN_PD_LC"
INT4_GDN_ENV = "QWEN_PD_INT4_GDN"


def lc_pool_enabled() -> bool:
    """Read live: ``enable()`` applies arm env after import."""
    return (os.environ.get(LC_POOL_ENV) or "").strip() == "1"


def int4_temporal_enabled() -> bool:
    return (os.environ.get(INT4_GDN_ENV) or "").strip() == "1"


@dataclass(frozen=True)
class AuxStatePolicy:
    """Geometry/labels for the aux state route.

    ``rows_per_slot`` mirrors ``register_qwen_state``: the QSA ring packs
    ``qsa_compress_ratio`` rows per KV slot while PLE/pages use one row.
    """

    data_format: str = DATA_FORMAT
    label: str = "qwen-pd-state-v1"
    ple_kind: str = "QWEN_PLE"
    ple_rows_per_slot: int = 1
    qsa_ring_kind: str = "QWEN_QSA_RING"
    qsa_pages_kind: str = "QWEN_QSA_PAGES"
    qsa_pages_rows_from_pool: bool = True
    qsa_fp8_kind: str = "QWEN_QSA_FP8"
    qsa_fp8_rows_per_slot: int = 1

    def kinds(self) -> tuple[str, ...]:
        return (self.ple_kind, self.qsa_ring_kind, self.qsa_pages_kind, self.qsa_fp8_kind)


AUX_STATE = AuxStatePolicy()


def ple_buffers(req_pool) -> list:
    """PLE payload: n-gram context plus optional short-conv slices."""
    buffers = [req_pool.ngram_pool.context]
    if req_pool.short_conv_pool.enabled:
        buffers.extend(req_pool.short_conv_pool.conv_state.unbind())
    return buffers


def qsa_ring_buffers(kv_pool) -> list:
    return [*kv_pool.qsa_key_state_buffer_pool, kv_pool.qsa_rope_position_buffer]


def qsa_ring_rows_per_slot(kv_pool) -> int:
    return kv_pool.qsa_compress_ratio


def qsa_pages_buffers(kv_pool) -> list:
    return list(kv_pool.qsa_compressed_k_buffer_pool)


def qsa_pages_rows_per_slot(kv_pool) -> int:
    """Release registers ``qsa_compressed_page_size`` rows per page slot."""
    return kv_pool.qsa_compressed_page_size


def qsa_fp8_buffers(kv_pool) -> list:
    return list(kv_pool.qsa_compressed_fp8_k_buffer_pool or ())


def has_fp8_qsa(kv_pool) -> bool:
    return bool(kv_pool.qsa_compressed_fp8_k_buffer_pool)
