"""Qwen4-Exp state handoff for same-TP, no-prefix-cache SGLang P/D."""
import logging
import os
import time

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

from kvserve.profiles.qwen.aux_state import (
    AUX_STATE,
    has_fp8_qsa,
    int4_temporal_enabled,
    lc_pool_enabled,
    ple_buffers,
    qsa_fp8_buffers,
    qsa_pages_buffers,
    qsa_pages_rows_per_slot,
    qsa_ring_buffers,
    qsa_ring_rows_per_slot,
)

log = logging.getLogger(__name__)


def register_qwen_state(kv_args, kv_pool, req_pool, append_state_component):
    if not isinstance(kv_pool, QSATokenToKVPool):
        return
    if req_pool is None or not req_pool.ngram_pool.enabled:
        raise RuntimeError("Qwen P/D requires an allocated PLE N-gram pool")

    def add(kind, tensors, rows_per_slot):
        if not tensors:
            raise ValueError(f"No buffers for {kind}")
        for tensor in tensors:
            if (not tensor.is_contiguous() or tensor.shape[0] % rows_per_slot
                    or tensor.shape[0] == 0):
                raise ValueError(f"Unexpected tensor layout for {kind}: {tensor.shape}")
        item_lens = [tensor[0].nbytes * rows_per_slot for tensor in tensors]
        append_state_component(
            kv_args, kind, [tensor.data_ptr() for tensor in tensors],
            [tensor.nbytes for tensor in tensors], item_lens,
            data_format=AUX_STATE.data_format,
        )

    def state_type(name: str):
        return getattr(StateType, name)

    add(state_type(AUX_STATE.ple_kind), ple_buffers(req_pool), AUX_STATE.ple_rows_per_slot)
    add(
        state_type(AUX_STATE.qsa_ring_kind),
        qsa_ring_buffers(kv_pool),
        qsa_ring_rows_per_slot(kv_pool),
    )
    add(
        state_type(AUX_STATE.qsa_pages_kind),
        qsa_pages_buffers(kv_pool),
        qsa_pages_rows_per_slot(kv_pool),
    )
    if has_fp8_qsa(kv_pool):
        add(
            state_type(AUX_STATE.qsa_fp8_kind),
            qsa_fp8_buffers(kv_pool),
            AUX_STATE.qsa_fp8_rows_per_slot,
        )

    if lc_pool_enabled():
        kv_args.qwen_lc_pool = kv_pool
    if int4_temporal_enabled():
        kv_args.qwen_int4_temporal = kv_pool.mamba_pool.mamba_cache.temporal


def qwen_state_blocks(manager, kind, peer, src_indices, dst_indices,
                      src_ptrs, dst_ptrs, src_lens, src_sizes, dst_sizes):
    src, dst = [int(index) for index in src_indices], [int(index) for index in dst_indices]
    if (peer is None or manager.pp_size != 1 or manager.attn_tp_size != peer.dst_attn_tp_size
            or not src or len(src) != len(dst) or min(src) < 1 or min(dst) < 1):
        raise ValueError(f"Qwen P/D state route mismatch for {kind}: {src=} {dst=}")
    if (not src_ptrs or len(src_ptrs) != len(dst_ptrs)
            or src_sizes != dst_sizes or any((max(src) + 1) * size > span
                                            for size, span in zip(src_sizes, src_lens))):
        raise ValueError(f"Qwen P/D state geometry mismatch for {kind}")
    ranges = []
    for src_index, dst_index in zip(src, dst):
        if ranges:
            prev_src, prev_dst, span = ranges[-1]
            if src_index == prev_src + span and dst_index == prev_dst + span:
                ranges[-1] = (prev_src, prev_dst, span + 1)
                continue
        ranges.append((src_index, dst_index, 1))
    blocks = [
        (src_ptr + src_index * size, dst_ptr + dst_index * size, span * size)
        for src_ptr, dst_ptr, size in zip(src_ptrs, dst_ptrs, src_sizes)
        for src_index, dst_index, span in ranges
    ]
    return blocks, len(src)


def transfer_qwen_state(manager, req, kind, peer, src_indices, dst_indices,
                        src_ptrs, dst_ptrs, src_lens, src_sizes, dst_sizes):
    blocks, slots = qwen_state_blocks(manager, kind, peer, src_indices, dst_indices,
                                     src_ptrs, dst_ptrs, src_lens, src_sizes, dst_sizes)
    if os.environ.get("QWEN_PD_STATE_DIAG") == "1":
        log.info(
            "QWEN_PD_STATE_DIAG room=%d kind=%s n=%d src=[%d..%d] dst=[%d..%d] sizes=%s spans=%s blocks=%d",
            req.room, kind.value, slots, min(int(x) for x in src_indices), max(int(x) for x in src_indices),
            min(int(x) for x in dst_indices), max(int(x) for x in dst_indices),
            src_sizes, src_lens, len(blocks),
        )
    begin = time.perf_counter()
    for start in range(0, len(blocks), 256):
        rc = manager._transfer_data(req.mooncake_session_id, blocks[start:start + 256], req.room, kind.name.lower())
        if rc:
            return rc
    log.info("QWEN_PD_STATE room=%d kind=%s slots=%d bytes=%d rdma_ms=%.3f",
             req.room, kind.value, slots, sum(block[2] for block in blocks),
             (time.perf_counter() - begin) * 1e3)
    return 0
