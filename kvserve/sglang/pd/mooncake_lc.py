"""Mooncake P/D compression glue (authority: Release mooncake-package/kvserve.py).

LC runtime → CodecSession; SplitFrames + Qwen profile injection; package imports.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import msgspec
import torch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.utils.network import NetworkAddress

from kvserve.codec.session import CodecSession
from kvserve.codec.wire_v1 import DEFAULT_ALGORITHM
from kvserve.codec.pd.python.split_frames import SplitFrames, SplitOptions
from kvserve.profiles.qwen import default_qwen38
from kvserve.sglang.pd.state import qsa_replica as _qsa_replica
from kvserve.sglang.pd._kv_tune_stub import (
    FRAME_FULL,
    FRAME_OVERLAP,
    FRAME_SMALL,
    RESTORE_FENCE,
    active,
)

# Release conn.py imports LCBuffers from mooncake.kvserve — keep the name.
LCBuffers = CodecSession

logger = logging.getLogger(__name__)
REGISTRATION = b"KVSERVE_LC_V1"
READY = b"KVSERVE_LC_READY"
ACK = b"KVSERVE_LC_ACK"


def _early_restore_mode() -> str:
    """How the decode side schedules a frame restore relative to its scheduler loop.

    ``""``   → synchronous, inside the scheduler thread (默认；ACK 要等下一个 decode step)
    ``"ab"`` → Release 的 A/B 采样：只有 room % 8 == 6 走线程池
    ``"all"``→ 候选优化：全部走线程池，把 ACK 从 decode step 的节拍里解耦
    """
    return (os.environ.get("QWEN_BENCH_EARLY_RESTORE") or "").strip().lower()
ALGORITHM = DEFAULT_ALGORITHM


def _env_pipeline() -> str:
    value = (
        os.environ.get("KVSERVE_LC_PIPELINE")
        or os.environ.get("QWEN_PD_LC_PIPELINE")
        or "off"
    )
    return value.strip().lower() or "off"


def _env_trace_frame() -> bool:
    raw = os.environ.get("KVSERVE_LC_TRACE")
    if raw is None or raw.strip() == "":
        raw = os.environ.get("QWEN_PD_LC_TRACE", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


# Snapshot for external readers; runtime paths read the env live so that
# enable() / apply_arm_runtime_env() after import still take effect.
PIPELINE = _env_pipeline()
TRACE_FRAME = _env_trace_frame()


def refresh_runtime_env() -> dict[str, str]:
    """Re-read import-time constants after ``enable()`` applies arm env."""
    global PIPELINE, TRACE_FRAME
    PIPELINE = _env_pipeline()
    TRACE_FRAME = _env_trace_frame()
    return {"pipeline": PIPELINE, "trace_frame": str(TRACE_FRAME)}

def _digest(value):
    return hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
_reserved = {}


def prepare_runtime(kvc):
    """Charge the fixed codec buffers against the KV memory budget."""
    path = os.environ.get("SGLANG_KVSERVE_CONFIG")
    if not path or kvc.is_draft_worker or kvc.gpu_id in _reserved:
        return
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("SGLANG_KVSERVE_CONFIG must contain a JSON object")
    enabled = config.get("enable-compression-pipeline", False)
    if type(enabled) is not bool:
        raise ValueError("enable-compression-pipeline must be a boolean")
    if not enabled:
        return
    if set(config) - {
        "enable-compression-pipeline",
        "chunk_bytes",
        "profile",
        "head_mask_path",
        "verify_tail",
    }:
        raise ValueError("Unknown KVServe profile setting")
    profile = config.get("profile", "lossless")
    if profile not in ("lossless", "original-mixhq-lc"):
        raise ValueError("Unknown KVServe profile")
    from sglang.srt.runtime_context import get_disagg, get_memory

    disagg = get_disagg()
    if (
        disagg.disaggregation_mode not in ("prefill", "decode")
        or disagg.disaggregation_transfer_backend != "mooncake"
    ):
        raise ValueError("KVServe requires Mooncake P/D disaggregation")
    if (
        torch.version.hip is None
        or kvc.use_mla_backend
        or kvc.is_hybrid_swa
        or kvc.ps.pp_size != 1
        or kvc.ps.attn_cp_size != 1
        or kvc.ps.attn_dcp_size != 1
        or kvc.server_args.enable_hisparse
        or get_memory().enable_unified_memory
    ):
        raise ValueError("KVServe requires a DCU MHA pool with PP1 and CP1")
    if kvc.mambaish_config is not None:
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        if parse_qsa_profile(kvc.model_config.hf_text_config) is not None:
            raise ValueError(
                "This SGLang release cannot transfer QSA index state in P/D"
            )
    chunk_bytes = config.get("chunk_bytes", 16 * 1024**2)
    if type(chunk_bytes) is not int or not 0 < chunk_bytes <= 64 * 1024**2:
        raise ValueError("KVServe chunk_bytes must be in [1, 67108864]")
    mask = None
    verify_tail = config.get("verify_tail", False)
    if type(verify_tail) is not bool:
        raise ValueError("KVServe verify_tail must be a boolean")
    if profile == "original-mixhq-lc":
        if (
            kvc.ps.attn_tp_size != 1
            or kvc.kv_cache_dtype != torch.bfloat16
            or disagg.disaggregation_decode_enable_radix_cache
        ):
            raise ValueError(
                "Original MixHQ requires BF16 TP1 without decode prefix reuse"
            )
        path = config.get("head_mask_path")
        if not path:
            raise ValueError("Original MixHQ requires a model-specific head_mask_path")
        mask = json.loads(Path(path).read_text(encoding="utf-8"))
        if (
            not isinstance(mask, list)
            or not mask
            or any(
                not isinstance(row, list)
                or not row
                or any(type(x) is not bool for x in row)
                for row in mask
            )
        ):
            raise ValueError("Invalid MixHQ head mask")
    elif "head_mask_path" in config or verify_tail:
        raise ValueError(
            "KVServe head masks and tail verification require Original MixHQ"
        )
    runtime = CodecSession(kvc.gpu_id, chunk_bytes, algorithm=ALGORITHM)
    runtime.mask = mask
    runtime.verify_tail = verify_tail
    _reserved[kvc.gpu_id] = runtime


def take_runtime(gpu_id):
    return _reserved.pop(gpu_id, None)


# LCBuffers ABI lives in kvserve.codec.session.CodecSession (aliased below).


class MooncakeLC:
    """One registered staging arena per rank, with reuse gated by a restore ACK."""

    def __init__(self, manager, runtime):
        self.manager = manager
        self.runtime = runtime
        self.send_lock = threading.Lock()
        self.lock = threading.Lock()
        self.pending_ack = None
        self.rooms = {}
        self.prefill_peer = None
        self.poisoned = False
        self.mixhq = None
        self.split = None
        self.qsa_replica = None
        self.qsa_int4 = None
        self.trace_room = None
        self.extra_wire = None
        self.restore_pool = None
        self.early_restore_all = False
        self.rdma_pool = None
        self.restore_lock = threading.Lock()

    def bind(self, main_pool, draft_pool=None):
        args = self.manager.kv_args
        buffers = {}
        self.page_size = main_pool.page_size
        if self.runtime.mask is not None:
            from sglang.srt.disaggregation.mooncake.kvserve_mixhq import MixHQFrames

            if draft_pool is not None:
                raise ValueError("Original MixHQ requires a target-only KV pool")
            self.mixhq = MixHQFrames(self.runtime, self.page_size)
        for name, pool in (("target", main_pool), ("draft", draft_pool)):
            if pool is None:
                continue
            layer_ids = pool.get_kv_layer_ids()
            pool = getattr(pool, "full_kv_pool", pool)
            if pool.page_size != self.page_size:
                raise ValueError(
                    "KVServe requires matching target and draft page sizes"
                )
            for part, tensors in (
                ("k", getattr(pool, "k_buffer", [])),
                ("v", getattr(pool, "v_buffer", [])),
            ):
                if len(layer_ids) < len(tensors):
                    raise ValueError("KVServe could not identify the KV layers")
                for layer_id, tensor in zip(layer_ids, tensors):
                    buffers[tensor.data_ptr()] = (tensor, name, part, layer_id, pool)
        self.pages = []
        layout = []
        for ptr, span, page_bytes in zip(
            args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens
        ):
            if ptr not in buffers:
                raise ValueError("KVServe requires contiguous full-attention K/V pages")
            tensor, name, part, layer_id, pool = buffers[ptr]
            if (
                not tensor.is_contiguous()
                or tensor.device != self.runtime.device
                or page_bytes <= 0
                or span % page_bytes
                or span > tensor.numel() * tensor.element_size()
            ):
                raise ValueError("KVServe requires contiguous full-attention K/V pages")
            self.pages.append(
                tensor.view(torch.uint8).flatten()[:span].view(-1, page_bytes)
            )
            layout.append(
                (name, part, layer_id, str(tensor.dtype), tensor.shape[1:], page_bytes)
            )
            if self.mixhq is not None:
                self._bind_mixhq_entry(pool, tensor, part, layer_id, self.pages[-1])
        if not self.pages or len(self.pages) != len(args.kv_data_ptrs):
            raise ValueError("KVServe requires complete full-attention K/V buffers")
        self.page_bytes = sum(view.shape[1] for view in self.pages)
        self.page_capacity = min(view.shape[0] for view in self.pages)
        self.max_pages = self.runtime.raw.numel() // self.page_bytes
        if self.mixhq is not None:
            self.max_pages -= self.max_pages % self.mixhq.group_pages
            if not self.max_pages:
                raise ValueError("MixHQ chunk_bytes must hold 256 original KV tokens")
        split_fmt = os.environ.get("KVSERVE_SPLIT") or os.environ.get("QWEN_PD_SPLIT")
        if split_fmt:
            self.max_pages = min(self.max_pages, getattr(self.runtime, "split_page_limit", self.max_pages))
            self.max_pages -= self.max_pages % 4
            if not self.max_pages:
                raise ValueError("Split codec requires room for at least four pages")
            page_layout, mixhq = default_qwen38()
            self.split = SplitFrames(
                self.runtime,
                layout,
                self.pages,
                args.engine_rank,
                self.max_pages,
                args.kv_cache_dtype_str,
                tp_size=self.manager.attn_tp_size,
                page_layout=page_layout,
                mixhq=mixhq,
                options=SplitOptions.from_environ(),
            )
        if os.environ.get("KVSERVE_PD_CODEC") == "packet127":
            from kvserve.codec.pd import selection153 as _sel153  # noqa: F401  (sys.path shim)
            from kvserve.codec.pd.selection153 import qwen_packet127 as _p127
            self.split = _p127.PacketFrames(
                self.runtime, layout, self.pages, args.engine_rank, self.max_pages,
                args.kv_cache_dtype_str, tp_size=self.manager.attn_tp_size, pool=main_pool,
            )
            self.max_pages = self.split.max_pages
            # QSA 已随同一 packet 传输，按 12 层 × 4096 计一次
            self.page_bytes += 12 * 4096
            self.packet127 = True
            logger.info("KVSERVE_PD_CODEC=packet127 max_pages=%d page_bytes=%d", self.max_pages, self.page_bytes)
        if _qsa_replica.enabled():
            from kvserve.sglang.pd.state.qsa_replica import QSAReplica
            from kvserve.sglang.pd.state.qsa_int4 import QSAInt4

            if self.split is None or not self.split.mixhq or self.manager.pp_size != 1 or self.manager.attn_cp_size != 1:
                raise ValueError("QSA replication requires split MixHQ, PP1 and CP1")
            ctx = getattr(self.runtime, "qsa_context_length", None) or 20480
            self.qsa_replica = QSAReplica(main_pool, self.runtime, ctx)
            self.qsa_int4 = QSAInt4(main_pool, self.qsa_replica)
            wire = self.runtime.wire
            self.runtime.wire = torch.empty(
                wire.numel() + self.qsa_int4.size(self.max_pages) + 7,
                dtype=wire.dtype, device=wire.device,
            )
        if not self.max_pages:
            raise ValueError(
                "KVServe chunk_bytes must hold at least one complete KV page"
            )
        profile = [
            self.runtime.profile,
            self.page_size,
            self.max_pages,
            args.kv_cache_dtype_str,
            layout,
        ]
        if self.mixhq is not None:
            profile += [
                "original-mixhq-lc-v1",
                self.runtime.mask,
                self.runtime.verify_tail,
            ]
        if self.split is not None:
            profile += self.split.profile
        if self.qsa_replica is not None:
            profile += self.qsa_replica.profile + ["qsa-int4-g128-v1"]
        if os.environ.get("KVSERVE_TUNE_AB") == "1" or os.environ.get("QWEN_KV_TUNE_AB") == "1":
            profile += ["gdn-compact-bf16-int3-v1"]
        self.profile = hashlib.sha256(json.dumps(profile).encode()).hexdigest()
        wire = self.runtime.wire
        if self.manager.engine.batch_register([wire.data_ptr()], [wire.numel()]) != 0:
            raise RuntimeError("Mooncake could not register the KVServe LC arena")
        pipeline = _env_pipeline()
        if pipeline not in ("off", "on", "ab"):
            raise ValueError("Invalid Qwen KVServe pipeline mode")
        if pipeline != "off":
            if self.split is None or not self.split.mixhq:
                raise ValueError("Qwen KVServe pipeline requires split MixHQ")
            from sglang.srt.disaggregation.utils import DisaggregationMode

            self.extra_wire = torch.empty_like(wire)
            if self.manager.engine.batch_register(
                [self.extra_wire.data_ptr()], [self.extra_wire.numel()]
            ) != 0:
                raise RuntimeError("Mooncake could not register the second KVServe arena")
            self.profile = hashlib.sha256((self.profile + "-two-slots-v1").encode()).hexdigest()
        if _early_restore_mode() in ("ab", "all"):
            from sglang.srt.disaggregation.utils import DisaggregationMode

            if self.manager.disaggregation_mode == DisaggregationMode.DECODE:
                # 真正的前置条件是双 slot（extra_wire）。qsa_replica 在 TP8 上建不出来
                # （QSAReplica 要求 TP2 + BF16 连续 index pool），而 restore 路径里每个
                # qsa_replica 使用点都已做 None 保护，所以这里不再强依赖它。
                if self.extra_wire is None:
                    raise ValueError("Early restore requires the Qwen two-slot path")
                if self.qsa_replica is None:
                    logger.info(
                        "KVServe early restore without qsa_replica "
                        "(TP8 无 QSA replica；restore 路径已按 None 保护)"
                    )
                self.restore_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvserve-restore")
                self.early_restore_all = _early_restore_mode() == "all"
        logger.info(
            "KVServe LC ready: profile=%s pages_per_chunk=%d early_restore=%s",
            self.profile,
            self.max_pages,
            "off" if self.restore_pool is None else ("all" if self.early_restore_all else "ab"),
        )

    def _bind_mixhq_entry(self, pool, tensor, part, layer_id, pages):
        from sglang.srt.disaggregation.mooncake.kvserve_mixhq import MixHQEntry

        mask = self.runtime.mask
        heads = pool.head_num
        width = pool.head_dim if part == "k" else pool.v_head_dim
        if tensor.ndim == 3:
            order, shape = "nhd", (heads, width)
        elif part == "v" and not pool.use_hnd:
            order, shape = "hdn", (heads, width, self.page_size)
        else:
            order, shape = "hnd", (heads, self.page_size, width)
        if (
            tensor.dtype != torch.bfloat16
            or tuple(tensor.shape[1:]) != shape
            or width < 1
            or width & (width - 1)
            or not 0 <= layer_id < len(mask)
            or len(mask[layer_id]) != heads
        ):
            raise ValueError(
                "Original MixHQ requires BF16 NHD/HND/HCU-FA pages and a matching head mask"
            )
        self.mixhq.entries.append(
            MixHQEntry(
                pages,
                part,
                layer_id,
                mask[layer_id],
                self.page_size,
                heads,
                width,
                order,
            )
        )

    def claim_prefill(self, infos):
        active = [info for info in infos if not info["is_dummy"]]
        if len(active) != 1:
            return False
        peer = (active[0]["rank_ip"], int(active[0]["rank_port"]))
        if self.prefill_peer is None:
            self.prefill_peer = peer
        return self.prefill_peer == peer

    def registration(self):
        return REGISTRATION + msgspec.msgpack.encode(
            [
                self.profile,
                self.runtime.wire.data_ptr(),
                self.runtime.wire.numel(),
            ] + ([self.extra_wire.data_ptr()] if self.extra_wire is not None else [])
        )

    def _send_control(self, peer, tag, value):
        address = NetworkAddress(*peer)
        self.manager._send_multipart_locked(
            address.to_tcp(),
            [tag, msgspec.msgpack.encode(value)],
            is_ipv6=address.is_ipv6,
        )

    def _indices(self, pages):
        if (
            not 0 < len(pages) <= self.max_pages
            or len(set(pages)) != len(pages)
            or any(
                type(page) is not int or not 0 <= page < self.page_capacity
                for page in pages
            )
        ):
            raise ValueError("Invalid KVServe page indices")
        return torch.tensor(pages, dtype=torch.long, device=self.runtime.device)

    def _views(self, buffer, count):
        offset = 0
        for page_view in self.pages:
            width = page_view.shape[1]
            size = count * width
            yield page_view, buffer[offset : offset + size].view(count, width)
            offset += size

    def _send_first_frame(self, session, room, source, target, size):
        started = time.perf_counter_ns()
        rc = self.manager._transfer_data(session, [(source, target, size)], room, "kvserve_frame")
        return rc, started, time.perf_counter_ns()

    def _transfer_frames(self, request, peer, frames, send_states=None, first_in_flight=None):
        sequence = uuid.uuid4().hex
        addresses = [peer[1], *peer[3:]]
        payload = [
            [request.room, sequence, dst, size, compressed, self.profile,
             self.manager.local_ip, self.manager.rank_port] + extra
            for _, dst, size, compressed, extra in frames
        ]
        done, result = threading.Event(), []
        with self.lock:
            self.pending_ack = (sequence, done, result)
        try:
            skip = 0
            begin = time.perf_counter_ns()
            if first_in_flight is not None:
                second_packed = begin
                rc, begin, first_end = first_in_flight.result()
                if rc != 0:
                    raise RuntimeError(f"Mooncake first KVServe frame write failed: {rc}")
                skip = 1
                logger.info("QWEN_FRAME_OVERLAP room=%d overlapped_ms=%.3f",
                            request.room, max(0, min(first_end, second_packed) - begin) / 1e6)
            rc = self.manager._transfer_data(
                request.mooncake_session_id,
                [(frame.data_ptr(), addresses[i], size)
                 for i, (frame, _, size, _, _) in enumerate(frames) if i >= skip],
                request.room, "kvserve_frame",
            )
            if rc != 0:
                raise RuntimeError(f"Mooncake KVServe write failed: {rc}")
            transferred = time.perf_counter_ns()
            self._send_control(
                (request.endpoint, request.dst_port), READY,
                ["two-slots", payload] if len(frames) == 2 else payload[0],
            )
            notified = time.perf_counter_ns()
            state_start = state_done = 0
            state_error = None
            if send_states is not None:
                state_start = time.perf_counter_ns()
                try:
                    send_states()
                except Exception as exc:
                    state_error = exc
                state_done = time.perf_counter_ns()
            if not done.wait(60):
                raise TimeoutError("KVServe LC restoration ACK timed out")
        except Exception:
            self.poisoned = True
            raise
        finally:
            with self.lock:
                self.pending_ack = None
        status, acknowledged = result[0]
        logger.info("QWEN_READY_ACK room=%d frames=%d ready_ns=%d ack_ns=%d state_start_ns=%d state_end_ns=%d",
                    request.room, len(frames), notified, acknowledged, state_start, state_done)
        if state_error is not None:
            raise state_error
        if status == "cancelled":
            return False, 0, 0
        if status != "ok":
            raise RuntimeError(f"KVServe LC restore returned {status}")
        return True, transferred - begin, acknowledged - transferred

    def _transfer_frame(self, request, peer, frame, dst, size, compressed, extra, sequence):
        return self._transfer_frames(request, peer, [(frame, dst, size, compressed, extra)])

    @torch.inference_mode()
    def _send_split(self, request, peer, source, destination, num_kv_tokens, trace, qsa_replicated, send_states):
        runtime = self.runtime
        packed = []
        # Keep the deployed long-context profile's repeated two-slot groups.
        # The measured same-batch profile only overlaps a single pair of frames.
        tuned = os.environ.get("KVSERVE_TUNE_AB") == "1" or os.environ.get("QWEN_KV_TUNE_AB") == "1"
        limit = self.max_pages
        if tuned and not active(request.room, FRAME_FULL):
            limit = min(256, limit)
        if active(request.room, FRAME_SMALL):
            limit = min(192, limit)
        grouped = (
            self.extra_wire is not None
            and request.room % 8 in (2, 6)
            and limit < len(source)
            and (not tuned or len(source) <= 2 * limit)
        )
        raw_total = wire_total = compressed_count = 0
        pack_ns = rdma_ns = ack_ns = 0
        ack_count = 0
        begin = time.perf_counter_ns()
        first_in_flight = None
        try:
            for index, start in enumerate(range(0, len(source), limit)):
                end = start + limit
                frame = self.extra_wire if grouped and index % 2 else runtime.wire
                pack_start = time.perf_counter_ns()
                indices = self._indices(source[start:end].tolist())
                dst = destination[start:end].tolist()
                tokens = min(len(dst) * self.page_size, num_kv_tokens - start * self.page_size)
                size, compressed, extra = self.split.encode(indices, tokens, trace, request.room, frame)
                if self.qsa_replica is not None:
                    kv_size = size
                    if qsa_replicated and self.manager.attn_tp_rank == 0 and request.room % 128 == 126:
                        qsa_start = (size + 7) & ~7
                        frame[size:qsa_start].zero_()
                        qsa_bytes = self.qsa_int4.size(len(dst))
                        qsa_end = qsa_start + qsa_bytes
                        self.qsa_int4.apply(indices, frame[qsa_start:qsa_end], request.room, restore=False)
                        runtime.stream.synchronize()
                        size = qsa_end
                    extra.extend((qsa_replicated, kv_size))
                pack_ns += time.perf_counter_ns() - pack_start
                if os.environ.get("QWEN_LC_SEND_DIAG") == "1":
                    logger.info(
                        "QWEN_LC_SEND_DIAG room=%d idx=%d chunk_pages=%d tokens=%d size=%d cap=%d limit=%d grouped=%d",
                        request.room, index, len(dst), tokens, size, frame.numel(), limit, int(grouped),
                    )
                packed.append((frame, dst, size, compressed, extra))
                if grouped and index % 2 == 0 and end < len(source) and active(request.room, FRAME_OVERLAP):
                    if self.rdma_pool is None:
                        self.rdma_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvserve-rdma")
                    first_in_flight = self.rdma_pool.submit(
                        self._send_first_frame, request.mooncake_session_id, request.room,
                        frame.data_ptr(), peer[1], size,
                    )
                if not grouped or index % 2 == 1 or end >= len(source):
                    final_states = send_states if end >= len(source) else None
                    ok, rdma, ack = self._transfer_frames(
                        request, peer, packed, final_states, first_in_flight,
                    )
                    first_in_flight = None
                    if not ok:
                        return False
                    packed.clear()
                    rdma_ns += rdma
                    ack_ns += ack
                    ack_count += 1
                raw_total += len(dst) * self.page_bytes
                wire_total += size
                compressed_count += compressed
        finally:
            if first_in_flight is not None:
                # RDMA owns slot 0 until the future returns, even if encoding
                # slot 1 fails or the request is cancelled.
                self.poisoned = True
                first_in_flight.result()
        logger.info(
            "QWEN_KV_PIPE room=%d pipeline=%d pages=%d wall_ms=%.3f pack_ms=%.3f rdma_ms=%.3f ack_ms=%.3f ack_count=%d",
            request.room, grouped, len(source), (time.perf_counter_ns() - begin) / 1e6,
            pack_ns / 1e6, rdma_ns / 1e6, ack_ns / 1e6, ack_count,
        )
        logger.info("KVServe LC sent room=%s raw_bytes=%d wire_bytes=%d compressed_chunks=%d",
                    request.room, raw_total, wire_total, compressed_count)
        return True

    @torch.inference_mode()
    def send(self, request, peer, source, destination, num_kv_tokens=None, *, qsa_replicated=False, send_states=None):
        runtime = self.runtime
        with (
            self.send_lock,
            torch.cuda.device(runtime.device),
            torch.cuda.stream(runtime.stream),
        ):
            if self.poisoned:
                raise RuntimeError(
                    "KVServe LC arena is quarantined after a transport failure"
                )
            trace = _env_trace_frame() and self.trace_room in (None, request.room)
            if trace:
                self.trace_room = request.room
            raw_total = wire_total = compressed_count = 0
            quantized_tokens = tail_bytes = 0
            if (self.mixhq is not None or self.split is not None) and (
                type(num_kv_tokens) is not int
                or not (len(source) - 1) * self.page_size
                < num_kv_tokens
                <= len(source) * self.page_size
            ):
                raise ValueError("Missing or invalid MixHQ source token count")
            if self.split is not None:
                return self._send_split(request, peer, source, destination, num_kv_tokens, trace, qsa_replicated, send_states)
            for start in range(0, len(source), self.max_pages):
                end = start + self.max_pages
                indices = self._indices(source[start:end].tolist())
                dst = destination[start:end].tolist()
                raw_size = len(dst) * self.page_bytes
                extra = []
                if self.mixhq is None:
                    for pages, out in self._views(runtime.raw, len(dst)):
                        torch.index_select(pages, 0, indices, out=out)
                    raw_sha = _digest(runtime.raw[:raw_size]) if trace else ""
                    size, compressed = runtime.encode(raw_size)
                    wire_sha = _digest(runtime.wire[:size]) if trace else ""
                else:
                    tokens = min(
                        len(dst) * self.page_size,
                        num_kv_tokens - start * self.page_size,
                    )
                    raw_size = tokens * (self.page_bytes // self.page_size)
                    size, compressed, digest, quantized, tail = self.mixhq.encode(
                        indices, tokens
                    )
                    extra = [tokens, digest]
                    quantized_tokens += quantized
                    tail_bytes += tail
                sequence = uuid.uuid4().hex
                if trace and self.mixhq is None:
                    logger.info("QWEN_LC_FRAME phase=send room=%s seq=%s raw=%s wire=%s",
                                request.room, sequence, raw_sha, wire_sha)
                ok, _, _ = self._transfer_frame(
                    request, peer, runtime.wire, dst, size, compressed, extra, sequence
                )
                if not ok:
                    return False
                raw_total += raw_size
                wire_total += size
                compressed_count += compressed
            if self.mixhq is None:
                logger.info(
                    "KVServe LC sent room=%s raw_bytes=%d wire_bytes=%d compressed_chunks=%d",
                    request.room,
                    raw_total,
                    wire_total,
                    compressed_count,
                )
            else:
                logger.info(
                    "KVServe Original MixHQ sent room=%s raw_bytes=%d wire_bytes=%d "
                    "compressed_chunks=%d quantized_tokens=%d raw_tail_bytes=%d",
                    request.room,
                    raw_total,
                    wire_total,
                    compressed_count,
                    quantized_tokens,
                    tail_bytes,
                )
            return True

    def handle_ack(self, body):
        sequence, status = msgspec.msgpack.decode(body)
        with self.lock:
            pending = self.pending_ack
            if pending and pending[0] == sequence and not pending[1].is_set():
                pending[2].append((status, time.perf_counter_ns()))
                pending[1].set()

    def expect(self, room, pages):
        with self.lock:
            order = pages.tolist()
            self.rooms[room] = [set(order), set(), None, order, None]

    def handle_ready(self, body):
        message = msgspec.msgpack.decode(body)
        bundled = message[0] == "two-slots"
        frames = message[1] if bundled else [message]
        if bundled and (self.extra_wire is None or len(frames) != 2):
            raise ValueError("Unexpected two-slot KVServe transfer")
        expected = 16 if self.split is not None else (8 if self.mixhq is None else 10)
        for meta in frames:
            if len(meta) != expected + 2 * (self.qsa_replica is not None):
                raise ValueError("Invalid KVServe READY frame")
        room, sequence, _, _, _, _, host, port = frames[0][:8]
        peer = (host, port)
        if peer != self.prefill_peer:
            raise ValueError("Unexpected KVServe prefill rank")
        if any(meta[:2] != [room, sequence] or meta[6:8] != [host, port] for meta in frames):
            raise ValueError("Inconsistent KVServe READY batch")
        ready_at = time.perf_counter_ns()
        with self.lock:
            state = self.rooms.get(room)
            if state is not None and state[2] is None:
                state[2] = (frames, ready_at)
                if self._async_restore(room):
                    self.restore_pool.submit(self._restore_pending, room, state, True)
                return
        self._send_control(peer, ACK, [sequence, "cancelled"])

    def _async_restore(self, room) -> bool:
        """True when the restore (and therefore the ACK) runs off the scheduler loop."""
        return self.restore_pool is not None and (self.early_restore_all or room % 8 == 6)

    @torch.inference_mode()
    def restore(self, room):
        if not self._async_restore(room):
            self._restore_pending(room, None, False)
            return
        # 恢复已经在池里跑；这里只等它落地（同一把锁），保证 admission 之前 KV 就位。
        # 万一 READY 还没到（池里不会有任务），退回同步恢复，绝不把未恢复的页放给 decode。
        with self.restore_lock:
            state = self.rooms.get(room)
            pending = state is not None and state[2] is not None
        if pending:
            self._restore_pending(room, None, False)

    @torch.inference_mode()
    def _restore_pending(self, room, expected, early):
        # The same lock serializes scratch use and fences page release.
        # A queued task carries the room allocation it was submitted against.
        with self.restore_lock:
            with self.lock:
                state = self.rooms.get(room)
                if state is None or state[2] is None or (early and state is not expected):
                    return
                frames, ready_at = state[2]
                state[2] = None
            start = time.perf_counter_ns()
            _, sequence, _, _, _, _, host, port = frames[0][:8]
            status = "ok"
            for slot, meta in enumerate(frames):
                wire = self.runtime.wire if slot == 0 else self.extra_wire
                status = self._restore_frame(room, state, meta, wire)
                if status != "ok":
                    break
            finish = time.perf_counter_ns()
            logger.info("QWEN_RESTORE_SCHEDULE room=%d early=%d frames=%d ready_wait_ms=%.3f restore_ms=%.3f ready_ns=%d restore_end_ns=%d",
                        room, early, len(frames), (start - ready_at) / 1e6, (finish - start) / 1e6, ready_at, finish)
            self._send_control((host, port), ACK, [sequence, status])

    def _restore_frame(self, room, state, meta, wire):
        _, sequence, pages, size, compressed, profile, _, _ = meta[:8]
        runtime = self.runtime
        trace = _env_trace_frame() and self.trace_room in (None, room)
        if trace:
            self.trace_room = room
        status = "ok"
        try:
            raw_size = len(pages) * self.page_bytes
            if (
                profile != self.profile
                or type(compressed) is not bool
                or type(size) is not int
                or not 0 < size <= wire.numel()
                or not set(pages) <= state[0]
                or set(pages) & state[1]
            ):
                raise ValueError("Invalid KVServe LC frame")
            with torch.cuda.device(runtime.device), torch.cuda.stream(runtime.stream):
                indices = self._indices(pages)
                drained = False
                try:
                    if self.split is not None:
                        if self.qsa_replica is not None:
                            same, kv_size = meta[16:18]
                            if type(same) is not bool or state[4] not in (None, same):
                                raise ValueError("Inconsistent QSA replica decision")
                            state[4] = same
                        if self.qsa_int4 is not None:
                            expected_qsa = (
                                self.qsa_int4.size(len(pages))
                                if same and self.manager.attn_tp_rank == 0 and room % 128 == 126 else 0
                            )
                            if type(kv_size) is not int or not 0 < kv_size <= size:
                                raise ValueError("Invalid KV payload length")
                            if expected_qsa:
                                qsa_start = (kv_size + 7) & ~7
                                if qsa_start + expected_qsa != size:
                                    raise ValueError("Invalid combined KV and QSA INT4 frame")
                                self.qsa_int4.apply(indices, wire[qsa_start:size], room, restore=True)
                            elif kv_size != size:
                                raise ValueError("Unexpected QSA payload")
                        else:
                            kv_size = size
                        self.split.restore(indices, kv_size, meta[8:16], room, wire=wire)
                        # SplitFrames.restore fences its result on every successful
                        # branch. QSA was queued on the same stream before it.
                        drained = active(room, RESTORE_FENCE)
                    elif self.mixhq is None:
                        if size >= raw_size if compressed else size != raw_size:
                            raise ValueError("Invalid KVServe LC payload length")
                        wire_sha = _digest(runtime.wire[:size]) if trace else ""
                        raw = runtime.decode(size, raw_size, compressed)
                        raw_sha = _digest(raw[:raw_size]) if trace else ""
                        for target, src in self._views(raw, len(pages)):
                            target.index_copy_(0, indices, src)
                        if trace:
                            after = torch.cat([torch.index_select(target, 0, indices).flatten()
                                               for target in self.pages])
                            logger.info("QWEN_LC_FRAME phase=restore room=%s seq=%s raw=%s wire=%s landed=%s",
                                        room, sequence, raw_sha, wire_sha, _digest(after))
                    else:
                        quantized, tail = self.mixhq.restore(
                            indices, meta[8], size, compressed, meta[9]
                        )
                finally:
                    if not drained:
                        runtime.stream.synchronize()
            if self.mixhq is not None:
                logger.info(
                    "KVServe Original MixHQ restored room=%s quantized_tokens=%d "
                    "raw_tail_bytes=%d tail_verified=%s",
                    room,
                    quantized,
                    tail,
                    bool(tail and runtime.verify_tail),
                )
            with self.lock:
                state[1].update(pages)
        except Exception as exc:
            # If GPU writes cannot be drained, propagate the fatal device error
            # before the scheduler can recycle the destination pages.
            runtime.stream.synchronize()
            self.manager.record_failure(room, str(exc))
            self.manager.update_status(room, KVPoll.Failed)
            status = "error"
        return status

    def complete(self, room):
        with self.lock:
            state = self.rooms.get(room)
            return state is not None and state[0] == state[1]

    def distribute_qsa(self, room):
        with self.lock:
            state = self.rooms.get(room)
        if state is None or state[0] != state[1] or state[4] is None:
            raise ValueError("Missing completed KVServe frame before QSA distribution")
        if state[4]:
            self.qsa_replica.distribute(room, state[3])

    def distribute_qsa_many(self, rooms):
        items = []
        with self.lock:
            for room in rooms:
                state = self.rooms.get(room)
                if state is None or state[0] != state[1] or state[4] is None:
                    raise ValueError("Missing completed KVServe frame before QSA distribution")
                if state[4]:
                    items.append((room, state[3]))
        self.qsa_replica.distribute_many(items)

    def forget(self, room):
        # A queued task may observe the missing room. A running task must finish
        # and drain its GPU stream before the scheduler can recycle these pages.
        with self.restore_lock:
            with self.lock:
                state = self.rooms.pop(room, None)
        if state is not None and state[2] is not None:
            _, sequence, _, _, _, _, host, port = state[2][0][0][:8]
            self._send_control((host, port), ACK, [sequence, "cancelled"])
