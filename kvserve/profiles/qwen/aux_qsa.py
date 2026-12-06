"""QSA aux policy: INT4 page transport + TP2 exact-replica strategy.

Kernels/collectives stay in ``kvserve.sglang.pd.state``; the geometry and the
dedup/room-parity switch live here (docs/12 §B).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

QSA_DEDUP_ENV = "QWEN_BENCH_QSA_DEDUP"


@dataclass(frozen=True)
class QSAInt4Policy:
    label: str = "qsa-int4-g128-v1"
    group: int = 128
    block: int = 64
    bits: int = 4
    levels: int = 7
    scale_divisor: float = 7.0
    tile_flag: str = "QSA_TILE"
    tile_min_pages: int = 32
    tiled_groups: int = 4

    def validate_page_words(self, page_words: int) -> None:
        if page_words % self.group:
            raise ValueError("QSA INT4 requires full quantization groups per page")

    def size_per_page(self, layers: int, page_words: int) -> int:
        return layers * (page_words // self.group) * (self.block + self.scale_bytes)

    @property
    def scale_bytes(self) -> int:
        return 4


@dataclass(frozen=True)
class QSAReplicaPolicy:
    """Exact TP2 replication check / node-local fan-out."""

    label: str = "qsa-exact-tp2-v1"
    world_size: int = 2
    dtype: str = "bfloat16"
    block: int = 1024
    requires_no_fp8: bool = True
    room_parity: int = 0
    dedup_mode: str = "ab"


QSA_INT4 = QSAInt4Policy()
QSA_REPLICA = QSAReplicaPolicy()


def dedup_enabled() -> bool:
    """Read live: ``enable()`` may set ``QWEN_BENCH_QSA_DEDUP`` after import."""
    return (os.environ.get(QSA_DEDUP_ENV) or "").strip().lower() == QSA_REPLICA.dedup_mode


def dedup_requested(room) -> bool:
    return dedup_enabled() and int(room) % 2 == QSA_REPLICA.room_parity
