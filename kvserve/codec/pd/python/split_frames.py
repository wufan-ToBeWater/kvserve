"""Split K/V frame engine: eats PageLayout + MixHQStrategy (no profiles.qwen import)."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import torch

from kvserve.codec.layout import MixHQStrategy, PageLayout, torch_storage_dtype
from kvserve.codec.pd.python.hadamard import hadamard
from kvserve.codec.pd.python.native_d256 import d256_enabled
from kvserve.codec.wire_v1 import align, digest, pack_extra, unpack_extra

log = logging.getLogger(__name__)
PARTS = ("k", "v")


@dataclass
class SplitOptions:
    """Ctor-side replacement for the QWEN_PD_* env constellation (env still works as fallback)."""

    format: str | None = None  # "fp8" | "mixhq"
    schedule_direct: bool | None = None
    lc_writeback: bool | None = None
    current_path: bool | None = None
    d256_service: str | None = None  # "on" | "ab" | None/off
    packed_symbols: str | None = None  # "ab" enables trial path

    @classmethod
    def from_environ(cls) -> "SplitOptions":
        return cls(
            format=os.environ.get("KVSERVE_SPLIT") or os.environ.get("QWEN_PD_SPLIT"),
            schedule_direct=(
                (os.environ.get("KVSERVE_SCHEDULE") or os.environ.get("QWEN_PD_SCHEDULE", "direct"))
                == "direct"
            ),
            lc_writeback=(
                (os.environ.get("KVSERVE_LC_WRITEBACK") or os.environ.get("QWEN_PD_LC_WRITEBACK"))
                == "1"
            ),
            current_path=(
                (os.environ.get("KVSERVE_CURRENT_PATH") or os.environ.get("QWEN_PD_CURRENT_PATH"))
                == "1"
            ),
            d256_service=os.environ.get("KVSERVE_D256_SERVICE")
            or os.environ.get("QWEN_PD_D256_SERVICE"),
            packed_symbols=os.environ.get("KVSERVE_PACKED_SYMBOLS")
            or os.environ.get("QWEN_BENCH_PACKED_SYMBOLS"),
        )

    def resolved(self) -> "SplitOptions":
        base = self.from_environ()
        return SplitOptions(
            format=self.format if self.format is not None else base.format,
            schedule_direct=(
                self.schedule_direct if self.schedule_direct is not None else base.schedule_direct
            ),
            lc_writeback=(
                self.lc_writeback if self.lc_writeback is not None else base.lc_writeback
            ),
            current_path=(
                self.current_path if self.current_path is not None else base.current_path
            ),
            d256_service=(
                self.d256_service if self.d256_service is not None else base.d256_service
            ),
            packed_symbols=(
                self.packed_symbols if self.packed_symbols is not None else base.packed_symbols
            ),
        )


class SplitFrames:
    def __init__(
        self,
        runtime,
        layout_rows,
        views,
        rank,
        max_pages,
        cache_dtype,
        *,
        tp_size: int,
        page_layout: PageLayout,
        mixhq: MixHQStrategy | None = None,
        options: SplitOptions | None = None,
    ):
        self.runtime = runtime
        self.page_layout = page_layout
        self.mixhq_strategy = mixhq
        self.fp8_dtype = torch_storage_dtype(page_layout)
        opts = (options or SplitOptions()).resolved()
        if not opts.format:
            raise ValueError("Split format required (options.format or KVSERVE_SPLIT/QWEN_PD_SPLIT)")
        self.format = opts.format
        self.mixhq = self.format == "mixhq"
        self.parallel = bool(opts.schedule_direct)
        self.rank = rank
        self.width = page_layout.width
        self.tokens = page_layout.tokens
        self.page = page_layout.page
        self.group_pages = page_layout.group_pages
        if not runtime.encode_stream_abi or not runtime.decode_stream_abi:
            raise ValueError("Split LC requires the stream-aware codec")
        if self.format not in ("fp8", "mixhq"):
            raise ValueError("Expected format fp8 or mixhq")
        if self.mixhq and mixhq is None:
            raise ValueError("mixhq format requires a MixHQStrategy (inject profile or fixture)")
        # Release always derived head from TP (even for fp8) so peer profile digests match.
        if mixhq is not None:
            self.head = mixhq.kv_head_for_rank(rank, tp_size)
        else:
            if tp_size not in (2, 4, 8) or not 0 <= rank < tp_size:
                raise ValueError("Split frames require a TP2, TP4 or TP8 rank")
            self.head = rank // (tp_size // 2)
        if cache_dtype not in page_layout.allowed_cache_dtypes:
            raise ValueError(f"Unexpected logical KV dtype: {cache_dtype}")
        self.views = {p: [] for p in PARTS}
        self.order = {}
        self.layers = {p: [] for p in PARTS}
        for (_, part, layer, dtype, shape, page_bytes), view in zip(layout_rows, views, strict=True):
            if dtype not in page_layout.allowed_dtypes:
                raise ValueError(f"Unexpected page dtype: {dtype}, {shape}")
            page_layout.validate_page_bytes(page_bytes)
            order = page_layout.order_for_shape(shape)
            if self.order.setdefault(part, order) != order:
                raise ValueError("Inconsistent layer layout")
            self.views[part].append(view)
            self.layers[part].append(int(layer))
        page_layout.validate_layers(self.layers["k"], self.layers["v"])
        self.count = len(self.layers["k"])
        # Keep Release wire/handshake shape: [label, format, head, ...].
        # Do not insert extra tokens — MooncakeLC hashes this list into the peer profile.
        self.profile = [page_layout.profile_label, self.format, self.head]
        self.signs = self._signs()
        if self.mixhq:
            levels = mixhq.levels_for_head(self.layers["k"], self.head)
            self.profile += [mixhq.name, list(zip(self.layers["k"], levels))]
            table = torch.tensor(levels, dtype=torch.bfloat16, device=runtime.device)
            self.levels = dict.fromkeys(PARTS, table.reshape(self.count, 1, 1, 1))
        self.side = torch.cuda.Stream(device=runtime.device)
        half = runtime.raw.numel() // 2
        self.arena = dict(zip(PARTS, runtime.raw.split(half), strict=True))
        worst = max_pages * self.count * self.page * self.width + self._aux(
            max_pages // self.group_pages
        )
        if worst > half:
            raise ValueError("Split staging capacity exceeded")
        cap = runtime.lib.lc_max_compressed_size(half)
        runtime.wire = torch.empty(2 * cap + 8, dtype=torch.uint8, device=runtime.device)

        self.packed = None
        if opts.packed_symbols == "ab":
            from kvserve.codec.pd.python.packed_symbols import PackedSymbols

            self.packed = PackedSymbols(runtime, half)
            self.profile += ["packed-mixhq-v1"]
        self.fused = None
        self.pack_checked = set()
        self.unpack_checked = set()
        self.lc_checked = set()
        self.encode_checked = set()
        self.lc_writeback = self.mixhq and bool(opts.lc_writeback)
        self._d256_mode = opts.d256_service
        if self.mixhq:
            from kvserve.codec.pd.python.fused_mixhq import FusedMixHQ

            self.fused = FusedMixHQ(self, current_path=opts.current_path)
            if self.lc_writeback:
                self.fused.enable_lc_writeback()
            self.profile += ["qwen-d256-fused", self.fused.digest]
            if self.fused.current:
                self.fused.enable_lc_encode()
                if opts.d256_service in ("ab", "on"):
                    if not self.lc_writeback or not self.parallel:
                        raise ValueError(
                            "D256 service requires split LC writeback and direct scheduling"
                        )
                    self.fused.enable_d256()
                    self.pair_checked = set()
                    log.info(
                        "KVSERVE_D256_SERVICE_READY rank=%d layout=%s", self.rank, self.order
                    )
                log.info(
                    "KVSERVE_CURRENT_PATH rank=%d V broadcast, LC DPP encode and ingress fused writeback",
                    self.rank,
                )

    def _signs(self):
        if self.mixhq_strategy is None:
            # fp8 path: neutral signs
            return torch.ones(
                self.count, 1, 1, self.width, device=self.runtime.device, dtype=torch.bfloat16
            )
        signs = []
        for layer in self.layers["k"]:
            rng = torch.Generator().manual_seed(
                self.mixhq_strategy.sign_seed(layer, self.head)
            )
            signs.append(torch.randint(0, 2, (self.width,), generator=rng, dtype=torch.int8))
        return (torch.stack(signs) * 2 - 1).to(self.runtime.device, torch.bfloat16).reshape(
            self.count, 1, 1, self.width
        )

    def _aux(self, groups):
        return self.count * groups * self.width * 4

    def _shape(self, pages, tokens):
        if type(tokens) is not int or not (pages - 1) * self.page < tokens <= pages * self.page:
            raise ValueError(f"Invalid valid-token count {tokens} for {pages} pages")
        groups = tokens // self.tokens if self.mixhq else 0
        group_pages = groups * self.group_pages
        symbols = self.count * (group_pages if self.mixhq else pages) * self.page * self.width
        aux = self._aux(groups)
        tail = (
            self.count * (pages - group_pages) * self.page * self.width if self.mixhq else 0
        )
        return groups, group_pages, symbols, aux, tail

    def _raw_view(self, part, offset, n):
        return self.arena[part][offset : offset + self.count * n * self.page * self.width].reshape(
            self.count, n, self.page * self.width
        )

    def _gather(self, part, indices, offset):
        payload = self._raw_view(part, offset, indices.numel())
        for src, dst in zip(self.views[part], payload.unbind(), strict=True):
            torch.index_select(src, 0, indices, out=dst)
        return payload

    def _scatter(self, part, indices, offset):
        payload = self._raw_view(part, offset, indices.numel())
        for dst, src in zip(self.views[part], payload.unbind(), strict=True):
            dst.index_copy_(0, indices, src)

    def _canonical(self, part, raw, groups):
        value = raw.view(self.fp8_dtype).to(torch.bfloat16)
        if self.order[part] == "channel":
            value = value.reshape(self.count, -1, self.width, self.page).transpose(2, 3)
        return value.reshape(self.count, groups, self.tokens, self.width).to(torch.bfloat16)

    def _quant(self, values, axis, levels):
        lo, hi = torch.aminmax(values, dim=axis, keepdim=True)
        step = (hi - lo).clamp_min(1e-5) / (levels - 1)
        codes = ((values - lo) / step).round().clamp_min(0)
        return torch.minimum(codes, levels), lo, step

    def _pack(self, part, indices, shape, candidate=False):
        groups, pages, symbols, aux, tail = shape
        if self.fused is None or not groups:
            return self._pack_reference(part, indices, shape)
        expected = None
        signature = (part, groups, bool(tail), candidate)
        if signature not in self.pack_checked:
            self._pack_reference(part, indices, shape)
            expected = self.arena[part][: symbols + aux + tail].clone()
        self.fused.run(part, indices, shape, candidate=candidate)
        if tail:
            self._gather(part, indices[pages:], symbols + aux)
        if expected is not None:
            got = self.arena[part][: symbols + aux + tail]
            if (
                not torch.equal(expected[:symbols], got[:symbols])
                or not torch.equal(
                    expected[symbols : symbols + aux].view(torch.bfloat16),
                    got[symbols : symbols + aux].view(torch.bfloat16),
                )
                or not torch.equal(expected[symbols + aux :], got[symbols + aux :])
            ):
                raise RuntimeError(f"Fused {part} pack differs from the reference")
            log.info(
                "KVSERVE_FUSED_PACK_VERIFIED rank=%d part=%s groups=%d d256=%d",
                self.rank,
                part,
                groups,
                candidate,
            )
            self.pack_checked.add(signature)

    def _pack_reference(self, part, indices, shape):
        groups, pages, symbols, aux, tail = shape
        if not self.mixhq:
            self._gather(part, indices, 0)
            return
        if groups:
            raw = torch.stack(
                [view.index_select(0, indices[:pages]) for view in self.views[part]]
            )
            transformed = hadamard(self._canonical(part, raw, groups) * self.signs)
            axis = 2 if part == "k" else 3
            codes, lo, step = self._quant(transformed, axis, self.levels[part])
            self.arena[part][:symbols].view(codes.shape).copy_(codes)
            stats = self.arena[part][symbols : symbols + aux].view(torch.bfloat16)
            a, b = stats.chunk(2)
            a.copy_(lo.flatten())
            b.copy_(step.flatten())
        if tail:
            self._gather(part, indices[pages:], symbols + aux)

    def _unpack(self, part, indices, shape):
        groups, pages, symbols, aux, tail = shape
        if self.fused is None or not groups:
            return self._unpack_reference(part, indices, shape)
        expected = None
        signature = (part, groups, bool(tail))
        if signature not in self.unpack_checked:
            self._unpack_reference(part, indices, shape)
            expected = [view.index_select(0, indices) for view in self.views[part]]
        self.fused.run(part, indices, shape, restore=True)
        if tail:
            self._scatter(part, indices[pages:], symbols + aux)
        if expected is not None:
            for ref, view in zip(expected, self.views[part], strict=True):
                got = view.index_select(0, indices)
                mismatch = (ref != got) & (((ref | got) & 0x7F) != 0)
                if mismatch.any().item():
                    raise RuntimeError(f"Fused {part} restore differs from the reference")
            log.info(
                "KVSERVE_FUSED_RESTORE_VERIFIED rank=%d part=%s groups=%d",
                self.rank,
                part,
                groups,
            )
            self.unpack_checked.add(signature)

    def _unpack_reference(self, part, indices, shape):
        groups, pages, symbols, aux, tail = shape
        if not self.mixhq:
            self._scatter(part, indices, 0)
            return
        if groups:
            stats = self.arena[part][symbols : symbols + aux].view(torch.bfloat16)
            stat_shape = (
                (self.count, groups, 1, self.width)
                if part == "k"
                else (self.count, groups, self.tokens, 1)
            )
            lo, step = (value.view(stat_shape) for value in stats.chunk(2))
            codes = self.arena[part][:symbols].reshape(
                self.count, groups, self.tokens, self.width
            )
            values = hadamard(codes.to(torch.bfloat16) * step + lo) * self.signs
            limit = torch.finfo(self.fp8_dtype).max
            values = values.clamp(-limit, limit).to(self.fp8_dtype)
            if self.order[part] == "channel":
                values = values.reshape(self.count, pages, self.page, self.width).transpose(2, 3)
            values = values.contiguous().view(torch.uint8).reshape(
                self.count, pages, self.page * self.width
            )
            for dst, src in zip(self.views[part], values.unbind(), strict=True):
                dst.index_copy_(0, indices[:pages], src)
        if tail:
            self._scatter(part, indices[pages:], symbols + aux)

    def _encode_part(self, part, shape, frame, offset, trial=False, trace=False):
        _, _, symbols, aux, tail = shape
        raw, wire = self.arena[part], frame[offset:]
        written, compressed, mode, alternative = 0, False, 0, 0
        if symbols:
            bound = self.runtime.lib.lc_max_compressed_size(symbols)
            if wire.numel() < bound + aux + tail:
                raise ValueError("Insufficient split wire capacity")
            if self.fused is not None and self.fused.current:
                written = self.fused.encode_lc(raw, symbols, wire)
                signature = (part, symbols)
                if signature not in self.encode_checked:
                    reference = torch.empty_like(wire[:bound])
                    expected = self.runtime._call(
                        self.runtime.encode_device, True, raw, symbols, reference, bound
                    )
                    if written != expected or not torch.equal(
                        wire[:written], reference[:expected]
                    ):
                        raise RuntimeError(f"Current {part} LC frame differs from the reference")
                    self.encode_checked.add(signature)
                    log.info(
                        "KVSERVE_CURRENT_ENCODE_VERIFIED rank=%d part=%s symbols=%d bytes=%d",
                        self.rank,
                        part,
                        symbols,
                        written,
                    )
            else:
                written = self.runtime._call(
                    self.runtime.encode_device, True, raw, symbols, wire, bound
                )
            compressed = written < symbols
            if not compressed:
                written = symbols
                wire[:written].copy_(raw[:symbols])
            if trial:
                written, mode, alternative = self.packed.try_encode(
                    part, raw, symbols, wire, written, trace
                )
                if mode:
                    compressed = True
        if aux + tail:
            wire[written : written + aux + tail].copy_(raw[symbols : symbols + aux + tail])
        return written, compressed, mode, alternative

    def encode(self, indices, tokens, trace, room, frame):
        try:
            return self._encode(indices, tokens, trace, room, frame)
        except BaseException:
            self.side.synchronize()
            self.runtime.stream.synchronize()
            raise

    def _encode_d256(self, indices, shape, frame, root):
        _, _, symbols, aux, tail = shape
        d256 = self.fused.d256
        self.side.wait_stream(root)
        self._pack("k", indices, shape, candidate=True)
        key = d256.stage_part("k", self.arena["k"], symbols, root)
        with torch.cuda.stream(self.side):
            self._pack("v", indices, shape, candidate=True)
            value = d256.stage_part("v", self.arena["v"], symbols, self.side)
        root.wait_stream(self.side)
        k_size, v_size = d256.finish_parts(key, value, symbols, aux + tail, frame, root)
        v_offset = align(k_size + aux + tail)
        signature = (symbols, tail)
        if signature not in self.pair_checked:
            reference = torch.empty_like(frame)
            k_ref, _, _, _ = self._encode_part("k", shape, reference, 0)
            start = align(k_ref + aux + tail)
            if start > k_ref + aux + tail:
                reference[k_ref + aux + tail : start].zero_()
            v_ref, _, _, _ = self._encode_part("v", shape, reference, start)
            size = start + v_ref + aux + tail
            if (k_size, v_size) != (k_ref, v_ref) or not torch.equal(
                frame[:size], reference[:size]
            ):
                raise RuntimeError(
                    f"D256 paired LC frame differs, rank={self.rank} shape={shape}"
                )
            self.pair_checked.add(signature)
            log.info(
                "KVSERVE_D256_PAIR_VERIFIED rank=%d symbols=%d tail=%d",
                self.rank,
                symbols,
                tail,
            )
        return k_size, v_size, v_offset

    def _encode(self, indices, tokens, trace, room, frame):
        shape = self._shape(indices.numel(), tokens)
        groups, _, symbols, aux, tail = shape
        self._last_groups, self._last_shape = groups, shape
        root = self.runtime.stream
        begin = time.perf_counter()
        candidate = (
            groups
            and hasattr(self.fused, "d256")
            and d256_enabled(room, self._d256_mode)
        )
        marks = []
        if candidate:
            k_size, v_size, v_offset = self._encode_d256(indices, shape, frame, root)
            k_compressed, v_compressed = k_size < symbols, v_size < symbols
            k_mode = v_mode = k_trial = v_trial = 0
            padding = v_offset - (k_size + aux + tail)
        else:
            event = torch.cuda.Event()
            marks = (
                [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                if trace and self.parallel
                else []
            )
            if marks:
                marks[0].record(root)
            if self.parallel:
                self.side.wait_stream(root)
            self._pack("k", indices, shape)
            if self.parallel:
                with torch.cuda.stream(self.side):
                    if marks:
                        marks[1].record(self.side)
                    self._pack("v", indices, shape)
                    if marks:
                        marks[2].record(self.side)
                    event.record(self.side)
            else:
                self._pack("v", indices, shape)
            if marks:
                marks[3].record(root)
            trial = False
            k_size, k_compressed, k_mode, k_trial = self._encode_part(
                "k", shape, frame, 0, trial, trace
            )
            if marks:
                marks[4].record(root)
            v_offset = align(k_size + aux + tail)
            padding = v_offset - (k_size + aux + tail)
            if padding:
                frame[v_offset - padding : v_offset].zero_()
            if self.parallel:
                root.wait_event(event)
            v_size, v_compressed, v_mode, v_trial = self._encode_part(
                "v", shape, frame, v_offset, trial, trace
            )
        total = v_offset + v_size + aux + tail
        if not candidate:
            root.synchronize()
        wall = (time.perf_counter() - begin) * 1000
        if marks:
            v_start, v_end, k_start, k_end = [marks[0].elapsed_time(m) for m in marks[1:]]
            overlap = max(0, min(v_end, k_end) - max(v_start, k_start)) * 1000
            log.info(
                "KVSERVE_SPLIT_OVERLAP room=%d format=%s v_front_us=%.3f k_lc_us=%.3f overlap_us=%.3f",
                room,
                self.format,
                (v_end - v_start) * 1000,
                (k_end - k_start) * 1000,
                overlap,
            )
        checks = (
            [
                digest([self.arena[p][: symbols + aux + tail] for p in PARTS]),
                digest([frame[:total]]),
            ]
            if trace
            else None
        )
        extra = pack_extra(
            tokens, k_size, k_compressed, v_size, v_compressed, checks, k_mode, v_mode
        )
        mixhq_name = self.mixhq_strategy.name if self.mixhq else "off"
        log.info(
            "KVSERVE_KV_BYTES room=%d k=%d v=%d stats=%d tail=%d alignment=%d mixhq=%s "
            "k_mode=%d v_mode=%d k_trial=%d v_trial=%d",
            room,
            k_size,
            v_size,
            2 * aux,
            2 * tail,
            padding,
            mixhq_name,
            k_mode,
            v_mode,
            k_trial,
            v_trial,
        )
        log.info(
            "KVSERVE_SPLIT_SEND room=%d format=%s pages=%d tokens=%d groups=%d raw=%d wire=%d pack_ms=%.3f",
            room,
            self.format,
            indices.numel(),
            tokens,
            groups,
            2 * self.count * indices.numel() * self.page * self.width,
            total,
            wall,
        )
        return total, k_compressed or v_compressed, extra

    def restore(self, indices, size, extra, room, *, wire=None):
        frame = self.runtime.wire if wire is None else wire
        tokens, k_size, k_compressed, v_size, v_compressed, checks, k_mode, v_mode = unpack_extra(
            extra
        )
        if any(
            type(m) is not int or m not in (0, 1, 2) or (m and self.packed is None)
            for m in (k_mode, v_mode)
        ):
            raise ValueError("Unknown MixHQ symbol format")
        shape = self._shape(indices.numel(), tokens)
        _, _, symbols, aux, tail = shape
        suffix = aux + tail
        if any(
            type(n) is not int
            or type(compressed) is not bool
            or not (0 < n < symbols if compressed else n == symbols)
            for n, compressed in ((k_size, k_compressed), (v_size, v_compressed))
        ):
            raise ValueError("Invalid split LC sizes")
        v_offset = align(k_size + suffix)
        if size != v_offset + v_size + suffix:
            raise ValueError("Invalid split LC total length")
        if checks is not None and (
            not isinstance(checks, list)
            or len(checks) != 2
            or digest([frame[:size]]) != checks[1]
        ):
            raise ValueError("Split LC wire checksum mismatch")
        begin = time.perf_counter()
        candidate = hasattr(self.fused, "d256") and d256_enabled(room, self._d256_mode)
        groups, pages, _, _, _ = shape
        if (
            candidate
            and groups
            and not tail
            and size <= frame.numel()
            and k_compressed
            and v_compressed
            and checks is None
            and not (k_mode or v_mode)
            and self.order == {"k": "token", "v": "channel"}
            and all((part, groups, False, True) in self.lc_checked for part in PARTS)
        ):
            self.fused.restore_lc_frame(indices, shape, frame, k_size, v_offset, v_size)
            log.info(
                "KVSERVE_SPLIT_RESTORE room=%d format=%s pages=%d tokens=%d wire=%d unpack_ms=%.3f lc_fused_parts=2",
                room,
                self.format,
                indices.numel(),
                tokens,
                size,
                (time.perf_counter() - begin) * 1000,
            )
            return
        fast = {}
        verify = {}
        if self.lc_writeback and groups and (k_compressed or v_compressed):
            self.fused.lc_error.zero_()
        for part, offset, used, compressed, mode in (
            ("k", 0, k_size, k_compressed, k_mode),
            ("v", v_offset, v_size, v_compressed, v_mode),
        ):
            wire_slice, raw = frame[offset:], self.arena[part]
            if mode:
                self.packed.restore(wire_slice, used, raw, symbols, mode)
            elif compressed:
                signature = (part, groups, bool(tail), candidate)
                direct = self.lc_writeback and groups and checks is None and signature in self.lc_checked
                if used < 8 or (
                    not (candidate and direct)
                    and int(wire_slice[:8].view(torch.int64).item()) != symbols
                ):
                    raise ValueError("Invalid split LC header")
                if direct:
                    fast[part] = (wire_slice, used)
                else:
                    restored = self.runtime._call(
                        self.runtime.decode_device, True, wire_slice, used, raw, symbols
                    )
                    if restored != symbols:
                        raise ValueError("Invalid split LC restored length")
                    if self.lc_writeback and groups and signature not in self.lc_checked:
                        verify[part] = (wire_slice, used, signature)
            elif symbols:
                raw[:symbols].copy_(wire_slice[:used])
            if suffix:
                raw[symbols : symbols + suffix].copy_(wire_slice[used : used + suffix])
        if checks is not None and digest(
            [self.arena[p][: symbols + suffix] for p in PARTS]
        ) != checks[0]:
            raise ValueError("Split LC restored payload checksum mismatch")
        for part in PARTS:
            if part in fast:
                self.fused.restore_lc(part, indices, shape, *fast[part], candidate=candidate)
                if tail:
                    self._scatter(part, indices[pages:], symbols + aux)
                continue
            self._unpack(part, indices, shape)
            if part in verify:
                wire_slice, used, signature = verify[part]
                selected = indices[:pages]
                expected = [view.index_select(0, selected) for view in self.views[part]]
                for view in self.views[part]:
                    view.index_fill_(0, selected, 255)
                self.fused.restore_lc(
                    part, indices, shape, wire_slice, used, candidate=candidate
                )
                if self.fused.lc_error.item() or any(
                    not torch.equal(ref, view.index_select(0, selected))
                    for ref, view in zip(expected, self.views[part], strict=True)
                ):
                    raise RuntimeError(
                        f"Fused LC write-back differs for {part}, groups={groups}"
                    )
                self.lc_checked.add(signature)
                log.info(
                    "KVSERVE_LC_WRITEBACK_VERIFIED rank=%d part=%s groups=%d tail=%d d256=%d",
                    self.rank,
                    part,
                    groups,
                    tail,
                    candidate,
                )
        if fast:
            if self.fused.lc_error.item():
                # 诊断：restore.hip decode_restore_body 的 error 码
                # 1=offset/length/payload 不符 2=expand 后长度不符 3=帧头 chunks*CS 不符
                log.error(
                    "KVSERVE_FUSED_LC_ERROR code=%d rank=%d groups=%s shape=%s",
                    int(self.fused.lc_error.item()), self.rank,
                    getattr(self, "_last_groups", "?"), getattr(self, "_last_shape", "?"),
                )
                raise ValueError("Invalid fused LC frame")
        else:
            self.runtime.stream.synchronize()
        if checks is not None:
            log.info(
                "KVSERVE_SPLIT_VERIFIED format=%s rank=%d bytes=%d",
                self.format,
                self.rank,
                size,
            )
        log.info(
            "KVSERVE_SPLIT_RESTORE room=%d format=%s pages=%d tokens=%d wire=%d unpack_ms=%.3f lc_fused_parts=%d",
            room,
            self.format,
            indices.numel(),
            tokens,
            size,
            (time.perf_counter() - begin) * 1000,
            len(fast),
        )
