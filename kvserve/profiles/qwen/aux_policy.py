"""Qwen P/D aux policy registry (3.1.2 B — strategies split out of transport).

Transport/Triton stays in ``kvserve.sglang.pd.state``; this module is the single
place that answers "which aux encoding, with which geometry, under which switch".
SGLang-free, so structural checks run without a DCU.
"""
from __future__ import annotations

from .aux_gdn import GDN_EARLY
from .aux_int4 import GDN_INT4, GDN_INT4_ENV, compact_bits
from .aux_qsa import (
    QSA_DEDUP_ENV,
    QSA_INT4,
    QSA_REPLICA,
    dedup_enabled,
    dedup_requested,
)
from .aux_state import (
    AUX_STATE,
    DATA_FORMAT,
    INT4_GDN_ENV,
    LC_POOL_ENV,
    STATE_KINDS,
    int4_temporal_enabled,
    lc_pool_enabled,
)

# kind -> encoding chosen for the shipped Qwen3.8 P/D profile.
AUX_POLICY = {
    "ple": "pass-through",
    "qsa": "int4",
    "gdn": "int4",
    "data_format": DATA_FORMAT,
}

_POLICIES = {
    "ple": AUX_STATE,
    "qsa": QSA_INT4,
    "gdn": GDN_INT4,
    "gdn_early": GDN_EARLY,
    "qsa_replica": QSA_REPLICA,
}


def aux_mode(kind: str) -> str:
    if kind not in AUX_POLICY or kind == "data_format":
        raise KeyError(kind)
    return AUX_POLICY[kind]


def policy(kind: str):
    try:
        return _POLICIES[kind]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(kind) from exc


def describe() -> dict:
    """Stable manifest for checks / logs (no environment reads)."""
    return {
        "data_format": AUX_STATE.data_format,
        "state": {
            "label": AUX_STATE.label,
            "kinds": list(STATE_KINDS),
        },
        "ple": {"mode": AUX_POLICY["ple"], "rows_per_slot": AUX_STATE.ple_rows_per_slot},
        "qsa": {
            "mode": AUX_POLICY["qsa"],
            "label": QSA_INT4.label,
            "group": QSA_INT4.group,
            "block": QSA_INT4.block,
            "bits": QSA_INT4.bits,
            "replica": QSA_REPLICA.label,
            "dedup_mode": QSA_REPLICA.dedup_mode,
        },
        "gdn": {
            "mode": AUX_POLICY["gdn"],
            "label": GDN_INT4.label,
            "group": GDN_INT4.group,
            "bits": GDN_INT4.bits,
            "early": GDN_EARLY.label,
        },
        "switches": {
            "lc_pool": LC_POOL_ENV,
            "int4_temporal": INT4_GDN_ENV,
            "qsa_dedup": QSA_DEDUP_ENV,
        },
    }


__all__ = [
    "AUX_POLICY",
    "AUX_STATE",
    "DATA_FORMAT",
    "GDN_EARLY",
    "GDN_INT4",
    "QSA_INT4",
    "QSA_REPLICA",
    "STATE_KINDS",
    "aux_mode",
    "compact_bits",
    "dedup_enabled",
    "dedup_requested",
    "describe",
    "int4_temporal_enabled",
    "lc_pool_enabled",
    "policy",
]
