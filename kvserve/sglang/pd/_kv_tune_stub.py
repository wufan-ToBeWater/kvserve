"""Minimal tune switches for adapter glue (full qwen_kv_tune → overlays / §3.1.4).

Bit-flag values match Release `qwen_kv_tune.py` so wire/pacing semantics stay stable
when `KVSERVE_TUNE_AB` / `QWEN_KV_TUNE_AB` is enabled.
"""
from __future__ import annotations

import os

def enabled() -> bool:
    """Read live: enable() / launch env may set the AB flags after import."""
    return (
        os.environ.get("KVSERVE_TUNE_AB") == "1"
        or os.environ.get("QWEN_KV_TUNE_AB") == "1"
    )


# Snapshot for external readers; active() goes through enabled().
_ENABLED = enabled()

GDN_BATCH = 1
FRAME_OVERLAP = 2
GDN_TILE = 4
QSA_TILE = 8
AUX_BUNDLE = 16
RESTORE_FENCE = 32
FRAME_FULL = 64
QSA_BATCH = 128
FRAME_SMALL = 256
GDN_EARLY = 512
GDN_BF16_SCALE = 1024
GDN_INT3 = 2048
EARLY_PUBLISH = 4096
BATCH_QSA_COMPARE = 8192
TUNE_QSA_TAIL = 16384


def active(room, flag) -> bool:
    return enabled() and bool((int(room) >> 11) & flag)


def gdn_compact_bits(room) -> int:
    if os.environ.get("QWEN_GDN_NO_COMPACT") == "1":
        return 0
    if active(room, GDN_INT3):
        return 3
    return 4 if active(room, GDN_BF16_SCALE) else 0
