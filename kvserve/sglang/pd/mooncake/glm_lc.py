"""KVServe LC transfer for GLM-5.3-Flash on the GLM SGLang fork (Mooncake P/D).

Why this is a separate module from `kvserve.sglang.pd.mooncake.kvserve`
=========================================================================

The Qwen branch and the GLM fork differ in three structural ways that a flag
cannot bridge:

1. **Where the sender hook lives.** Qwen's overlay supplies a whole `send()`
   method on a `MooncakeLC` object driven by `prefill.py`. The GLM fork enqueues
   a `TransferKVChunk`, and the actual RDMA happens inside
   `MooncakeKVManager.send_kvcache()` on a transfer worker thread. So the GLM
   seam is `send_kvcache(session_id, src_indices, dst_kv_ptrs, dst_indices,
   executor)` -- same signature, a different layer of the stack.

2. **How the receiver learns data landed.** Qwen sends a `READY` control frame
   and decode runs an explicit restore. The GLM fork RDMA-writes *straight into*
   the decode KV pages and then sends a bare `[room, status, rank]` message, so
   there is no restore step to hook -- one must be inserted, and it must run
   *before* that status message is consumed.

3. **What the payload is.** One packed MLA row per layer (656 B/token), not a
   K/V pair; plus a separate `state_*` channel for the 34 KDA layers which this
   module deliberately leaves alone.

Ordering consequence (the whole consistency argument): `send_kvcache` is what
the worker calls *before* posting `[room, KVPoll.Success, rank]`. Blocking inside
`send_kvcache` until decode has finished restoring therefore guarantees decode
marks the room `Success` only after its KV pages are valid. That is why no
page-reuse bookkeeping (Qwen's `expect`/`complete`) is needed here.

Arena layout
============

    slot s, group g  ->  wire[s * slot_bytes + region_offset[g] : ... + region_bytes[g]]

Regions are per-group because a frame always writes its header at its slice
offset 0; giving every group its own region is what keeps the target (11 MLA
layers) and the EAGLE draft (different width) frames from overwriting each other.
Both sides derive the same offsets from the validated profile, so no offsets are
put on the wire.

Left uncompressed on purpose: `state_data_ptrs` (KDA/Mamba recurrent state) and
`aux_data_ptrs`. For GLM they are a large share of the remaining bytes; they are
the next target, not this milestone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path

import msgspec

log = logging.getLogger(__name__)

REGISTRATION = b"KVSERVE_GLM_REG"
READY = b"KVSERVE_GLM_READY"
ACK = b"KVSERVE_GLM_ACK"
ALGORITHM = "TUPL8_1 BIT_8 RZE_2"

# How long a sender waits for decode to finish restoring one frame. Restore is a
# device decode plus a page scatter for a <=chunk_bytes frame, so this is
# generous on purpose; exceeding it is always fatal for the request.
ACK_TIMEOUT_S = float(os.environ.get("KVSERVE_GLM_ACK_TIMEOUT", "120"))


class GlmLCBuffers:
    """The LC device ABI plus the registered staging arena.

    Exposes the surface `kvserve.codec.pd.python.glm_mla_frames.LcCodec` expects
    (`encode_device`, `decode_device`, `encode_stream_abi`, `decode_stream_abi`,
    `_call`, `lib`, `max_compressed`).

    Deliberately does **not** allocate Qwen's `raw` mirror: the GLM front gathers
    straight into its own payload arena and feeds LC from there, so a second
    `chunk_bytes` buffer would be dead memory on a 16-card node.
    """

    @staticmethod
    def _resolve(meta_path: str | None = None):
        """Locate the LC meta and the library it names. Returns (meta, .so).

        Two failure modes this exists to prevent, both of which would only show
        up on the DCU:

        * `KVSERVE_LC_META_PATH` is what `enable.apply_lc_defaults()` sets, but
          reading only `KVSERVE_OLD_LC_META_PATH` meant the packaged meta was
          never found and the run fell through to `/opt/kvserve/`, which does not
          exist in the GLM image.
        * the packaged meta names its library *relatively*
          (`"liblc_runtime_opt.so"`). Passing that straight to `CDLL` searches
          the loader path, so it would either fail or -- much worse -- load a
          different `.so` of the same name. A codec build that is not the one
          whose hash went into the peer profile is exactly the silent mismatch
          the profile check is supposed to catch, so it must not be reachable by
          accident.
        """
        env = (
            meta_path
            or os.environ.get("KVSERVE_LC_META_PATH")
            or os.environ.get("KVSERVE_OLD_LC_META_PATH")
        )
        candidates = [Path(env)] if env else []
        try:
            from kvserve.codec.loader import native_root

            candidates.append(native_root() / "lc-build" / "lc_opt_meta.json")
        except Exception:  # noqa: BLE001 - packaging is optional here
            pass
        # Wheel install: the meta ships as package data next to the codec.
        try:
            from importlib.resources import files as _res_files

            candidates.append(_res_files("kvserve.codec").joinpath("pd/native/lc-build/lc_opt_meta.json"))
        except Exception:  # noqa: BLE001 - older pythons / partial installs
            pass
        # Legacy container path kept last so repo-mounted runs are unchanged.
        candidates.append(Path("/opt/kvserve/lc_runtime_meta.json"))

        for candidate in candidates:
            if candidate.is_file():
                meta = json.loads(candidate.read_text(encoding="utf-8"))
                library = Path(meta["library"])
                if not library.is_absolute():
                    library = candidate.parent / library
                if not library.is_file():
                    raise FileNotFoundError(
                        "KVServe GLM: LC meta %s names %r but %s does not exist"
                        % (candidate, meta["library"], library)
                    )
                return candidate, library
        raise FileNotFoundError(
            "KVServe GLM: no LC meta found. Tried %s. Set KVSERVE_LC_META_PATH."
            % [str(c) for c in candidates]
        )

    def __init__(self, gpu_id: int, chunk_bytes: int, meta_path: str | None = None):
        import ctypes

        import torch

        path, library = self._resolve(meta_path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        self.lib = ctypes.CDLL(str(library))
        self.chain = int(meta["algorithms"][ALGORITHM])
        encoder_path = os.environ.get("KVSERVE_LC_ENCODE_LIB")
        encoder = Path(encoder_path) if encoder_path else library
        self.profile = (
            hashlib.sha256(library.read_bytes()).hexdigest(),
            hashlib.sha256(encoder.read_bytes()).hexdigest(),
            self.chain,
        )
        self.encoder_lib = ctypes.CDLL(str(encoder)) if encoder_path else self.lib
        self.lib.lc_max_compressed_size.argtypes = [ctypes.c_longlong]
        self.lib.lc_max_compressed_size.restype = ctypes.c_longlong
        self.encode_stream_abi = hasattr(self.encoder_lib, "lc_encode_device_stream")
        self.decode_stream_abi = hasattr(self.lib, "lc_decode_device_stream")
        self.encode_device = (
            self.encoder_lib.lc_encode_device_stream
            if self.encode_stream_abi
            else self.encoder_lib.lc_encode_device
        )
        self.decode_device = (
            self.lib.lc_decode_device_stream
            if self.decode_stream_abi
            else self.lib.lc_decode_device
        )
        for function, stream_abi in (
            (self.encode_device, self.encode_stream_abi),
            (self.decode_device, self.decode_stream_abi),
        ):
            function.argtypes = [
                ctypes.c_ulonglong,
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.POINTER(ctypes.c_longlong),
            ] + ([ctypes.c_void_p] if stream_abi else [])
            function.restype = ctypes.c_int
        self.chunk_bytes = int(chunk_bytes)
        if self.lib.lc_max_compressed_size(chunk_bytes) < chunk_bytes:
            raise RuntimeError("Invalid KVServe LC output bound")
        self.device = torch.device("cuda", gpu_id)
        self.wire = None  # allocated by bind(), sized for the slot count
        self.stream = torch.cuda.Stream(device=self.device)

    def max_compressed(self, size: int) -> int:
        return int(self.lib.lc_max_compressed_size(size))

    def _call(self, function, stream_abi, source, size, destination, capacity):
        import ctypes

        written = ctypes.c_longlong()
        args = (
            self.chain,
            source.data_ptr(),
            size,
            destination.data_ptr(),
            capacity,
            ctypes.byref(written),
        )
        if stream_abi:
            rc = function(*args, self.stream.cuda_stream)
            self.stream.synchronize()
        else:
            import torch

            self.stream.synchronize()
            rc = function(*args)
            torch.cuda.synchronize(self.device)
        if rc or not 0 < written.value <= capacity:
            raise RuntimeError(
                f"KVServe LC {function.__name__}: rc={rc}, bytes={written.value}"
            )
        return written.value


class GlmGroup:
    """One geometry group inside `kv_args` (target MLA, then EAGLE draft MLA)."""

    __slots__ = (
        "name",
        "layers",
        "views",
        "page_bytes",
        "width",
        "pad_bytes",
        "region",
        "region_bytes",
    )

    def __init__(self, name, layers, views, page_bytes, width, pad_bytes):
        self.name = name
        self.layers = layers
        self.views = views
        self.page_bytes = page_bytes
        self.width = width
        self.pad_bytes = pad_bytes
        self.region = 0  # byte offset of this group inside one slot
        self.region_bytes = 0  # bytes reserved for it (frame bound at max_pages)


class GlmMooncakeLC:
    """Bind GLM MLA pages, register one wire arena, and move frames over Mooncake."""

    def __init__(self, manager, runtime, layout, *, slots: int | None = None):
        self.manager = manager
        self.runtime = runtime
        self.layout = layout
        self.slots = max(1, int(slots or os.environ.get("KVSERVE_GLM_SLOTS", "2")))
        self.page_size = None
        self.page_capacity = None
        self.max_pages = None
        self.groups: list[GlmGroup] = []
        self.frames = []           # [slot][group] GlmMlaFrames
        self.slot_bytes = 0
        self.profile = None
        self._peers = {}           # session_id -> (wire_ptr, wire_len)
        self._peer_lock = threading.Lock()
        self._slot_locks = [threading.Lock() for _ in range(self.slots)]
        self._slot_cursor = 0
        self._cursor_lock = threading.Lock()
        self._ack = {}             # sequence -> [event, result]
        self._ack_lock = threading.Lock()
        self._sockets = {}
        self._socket_lock = threading.Lock()
        self._poisoned = None

    # ---- bind ------------------------------------------------------------

    # ---- component ledger / completeness guards ---------------------------

    def native_channels(self, args) -> dict:
        """Bytes this arm does *not* encode, as declared by ``kv_args``.

        GLM moves more than the 11 packed MLA layers over the disaggregation
        link: NSA index pages and the KDA (mamba) recurrent/conv state are
        separate channels. Because hook 3 replaces `send_kvcache` outright, any
        channel it does not encode itself has to be proven to travel by another
        path. Silence about them is how a decode ends up reading stale KDA state
        while every byte-exact frame check still passes.

        Page-based channels are multiplied by pages, slot-based ones by
        concurrency -- the same accounting `scripts/estimate_wire.py` uses on the
        runtime probe, so the offline forecast and the in-run ledger agree.
        """
        kinds = [str(t) for t in (getattr(args, "state_types", None) or [])]
        lenses = getattr(args, "state_item_lens", None) or []
        page_based = {"NSA"}
        out = {"nsa_page": 0, "kda_slot": 0, "other_slot": 0, "aux": 0}
        for index, lens in enumerate(lenses):
            if isinstance(lens, (list, tuple)):
                total = sum(int(x) for x in lens)
            else:
                total = int(lens)
            kind = kinds[index] if index < len(kinds) else "STATE"
            if kind in page_based:
                out["nsa_page"] += total
            elif kind == "MAMBA":
                out["kda_slot"] += total
            else:
                out["other_slot"] += total
        aux = getattr(args, "aux_data_lens", None) or []
        for lens in aux:
            out["aux"] += sum(int(x) for x in lens) if isinstance(lens, (list, tuple)) else int(lens)
        return out

    def _guard_native_channels(self, args, channels: dict) -> None:
        """Fail before the first page rather than produce a half-moved request.

        `KVSERVE_GLM_STATE=external` is the operator asserting that these
        channels are transferred by the stock path (a separate call, not
        `send_kvcache`). It has to be a deliberate statement: the alternative is
        a benchmark that "works" and silently decodes from stale KDA state.
        """
        present = {name: value for name, value in channels.items() if value}
        if not present:
            return
        ack = (os.environ.get("KVSERVE_GLM_STATE") or "").strip().lower()
        if ack == "external":
            log.warning(
                "KVSERVE_GLM_STATE=external: %s left native by operator request; "
                "they must be sent outside send_kvcache",
                present,
            )
            return
        raise RuntimeError(
            "KVServe GLM: kv_args declares native transfer channels %s B that this "
            "LC arm does not encode, and hook 3 replaces send_kvcache wholesale. If "
            "the stock method also moves them, they would be silently dropped and "
            "decode would read stale KDA/NSA state. Verify which call moves them: "
            "if it is *inside* send_kvcache this arm must encode them too; if it is "
            "a separate call, set KVSERVE_GLM_STATE=external." % present
        )

    def _audit_budget(self, args, groups) -> dict:
        """Per-component native byte ledger, plus the ratio this arm can reach.

        The number that matters for a benchmark is the whole-package ratio, and
        its denominator includes everything on the wire -- compressed MLA frames
        *and* the channels left native. Printing the MLA-only ratio on its own
        overstates the win, so both are recorded here and the ceiling is computed
        from the measured shares rather than assumed.
        """
        page_size = int(args.page_size)
        mla_page = sum(int(x) for x in (getattr(args, "kv_item_lens", None) or []))
        channels = self.native_channels(args)
        nsa_page = channels["nsa_page"]
        page_bytes = mla_page + nsa_page
        pad_ceiling = self.payload_ratio()
        budget = {
            "mla_page_bytes": mla_page,
            "nsa_page_bytes": nsa_page,
            "kda_slot_bytes": channels["kda_slot"],
            "other_slot_bytes": channels["other_slot"],
            "aux_bytes": channels["aux"],
            "page_size": page_size,
            "mla_page_share": (mla_page / page_bytes) if page_bytes else 0.0,
            # What the whole package can reach if the LC payload were free: the
            # pad elision alone, diluted by the channels left native.
            "ceiling_pad_only": (page_bytes / ((mla_page / pad_ceiling) + nsa_page))
            if page_bytes
            else 1.0,
            "groups": [g.name for g in groups],
        }
        log.info(
            "KVSERVE_GLM_BUDGET covered=mla(%d B/page) native=nsa(%d B/page) "
            "kda(%d B/slot) aux(%d B) page_share=mla %.1f%% nsa %.1f%% "
            "ceiling_pad_only=%.3fx slot_channels_depend_on_concurrency=%s",
            mla_page,
            nsa_page,
            channels["kda_slot"],
            channels["aux"],
            100.0 * budget["mla_page_share"],
            100.0 * (1.0 - budget["mla_page_share"]),
            budget["ceiling_pad_only"],
            bool(channels["kda_slot"] or channels["other_slot"]),
        )
        return budget

    def bind(self, main_pool, draft_pool=None):
        """Take ownership of the MLA page views named by ``kv_args``.

        Raises -- never degrades to passthrough silently -- when the runtime
        geometry disagrees with the profile. The first real run is exactly when
        such a disagreement shows up (a different `nsa_*_backend` changes the
        packed row width), so it has to be a hard error.
        """
        import torch

        from kvserve.codec.pd.python.glm_mla_frames import GlmMlaFrames, LcCodec, TorchBufs

        args = self.manager.kv_args
        self.page_size = int(args.page_size)
        self._guard_native_channels(args, self.native_channels(args))
        pools = [("target", main_pool)]
        if draft_pool is not None:
            pools.append(("draft", draft_pool))

        by_ptr = {}
        order = []
        for name, pool in pools:
            if pool is None:
                continue
            pool = getattr(pool, "full_kv_pool", pool)
            if not hasattr(pool, "kv_buffer"):
                raise ValueError(
                    f"KVServe GLM: the {name} pool is not an MLA pool "
                    f"({type(pool).__name__} has no kv_buffer)"
                )
            layer_ids = self._layer_ids(pool)
            ptrs = [t.data_ptr() for t in pool.kv_buffer]
            if len(layer_ids) != len(ptrs):
                raise ValueError(
                    f"KVServe GLM: {name} pool reports {len(layer_ids)} layer ids "
                    f"for {len(ptrs)} kv_buffers"
                )
            for ptr, layer_id in zip(ptrs, layer_ids):
                by_ptr[ptr] = (name, int(layer_id))
            order.append((name, pool))

        positions = {int(ptr): i for i, ptr in enumerate(args.kv_data_ptrs)}
        groups: list[GlmGroup] = []
        for name, pool in order:
            ptrs = set(t.data_ptr() for t in pool.kv_buffer)
            members = [
                (int(ptr), int(span), int(item))
                for ptr, span, item in zip(
                    args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens
                )
                if int(ptr) in ptrs
            ]
            if not members:
                raise ValueError(
                    f"KVServe GLM: no MLA pages found for the {name} pool; "
                    "kv_args and the pool disagree on buffer addresses"
                )
            # kv_args order must be preserved: sender and peer both walk it.
            members.sort(key=lambda m: positions[m[0]])
            page_bytes = members[0][2]
            if any(item != page_bytes for _, _, item in members):
                raise ValueError(
                    f"KVServe GLM: {name} layers disagree on the page size: "
                    f"{sorted({item for _, _, item in members})}"
                )
            if page_bytes % self.page_size:
                raise ValueError(
                    f"KVServe GLM: {name} page size {page_bytes} B is not "
                    f"{self.page_size} whole tokens"
                )
            layers, views = [], []
            for ptr, span, _ in members:
                _, layer_id = by_ptr[ptr]
                tensor = self._tensor_for(pool, ptr)
                if (
                    not tensor.is_contiguous()
                    or tensor.device != self.runtime.device
                    or span % page_bytes
                    or span > tensor.numel() * tensor.element_size()
                ):
                    raise ValueError(
                        f"KVServe GLM: {name} layer {layer_id} is not a "
                        "contiguous page buffer"
                    )
                layers.append(layer_id)
                views.append(
                    tensor.view(torch.uint8).flatten()[:span].view(-1, page_bytes)
                )
            width = page_bytes // self.page_size
            expected = len(getattr(self.layout, "full_attn_layers", ()) or ())
            if name == "target" and expected and len(layers) != expected:
                raise ValueError(
                    "KVServe GLM: the target pool exposes %d packed MLA layers but "
                    "the profile has %d full-attention layers. Either the pool is "
                    "not this model's NSA pool or PP split the layers, and a "
                    "per-layer frame would be wrong." % (len(layers), expected)
                )
            groups.append(
                GlmGroup(name, layers, views, page_bytes, width, self._pad_for_group(name, width))
            )

        self.groups = groups
        self.budget = self._audit_budget(args, groups)
        self.page_capacity = min(min(int(v.shape[0]) for v in g.views) for g in groups)
        self._plan(self.page_capacity)
        self.runtime.wire = torch.empty(
            self.slot_bytes * self.slots, dtype=torch.uint8, device=self.runtime.device
        )

        codec = LcCodec(self.runtime)
        bufs = TorchBufs(self.runtime.device)
        self.frames = []
        for _ in range(self.slots):
            self.frames.append(
                [
                    GlmMlaFrames(
                        self.layout,
                        group.views,
                        group.layers,
                        max_pages=self.max_pages,
                        bufs=bufs,
                        codec=codec,
                        device_views=True,
                        page=self.page_size,
                        width=group.width,
                        pad_bytes=group.pad_bytes,
                    )
                    for group in groups
                ]
            )

        if (
            self.manager.engine.batch_register(
                [self.runtime.wire.data_ptr()], [self.runtime.wire.numel()]
            )
            != 0
        ):
            raise RuntimeError("Mooncake could not register the KVServe GLM arena")

        self.profile = hashlib.sha256(
            json.dumps(
                [
                    self.runtime.profile,
                    self.page_size,
                    self.max_pages,
                    self.slots,
                    self.slot_bytes,
                    [
                        [
                            g.name,
                            list(g.layers),
                            g.page_bytes,
                            g.width,
                            g.pad_bytes,
                            g.region,
                        ]
                        for g in groups
                    ],
                    self.frames[0][0].profile,
                ]
            ).encode()
        ).hexdigest()
        log.info(
            "KVSERVE_GLM_BIND profile=%s pages_per_chunk=%d slots=%d slot_bytes=%d "
            "groups=%s page_capacity=%d payload_ratio=%.3f",
            self.profile,
            self.max_pages,
            self.slots,
            self.slot_bytes,
            [(g.name, len(g.layers), g.width, g.pad_bytes, g.region) for g in groups],
            self.page_capacity,
            self.payload_ratio(),
        )
        return self

    def _layer_ids(self, pool):
        """Global layer ids if the pool exposes them, else dense local indices.

        The GLM fork's `NSATokenToKVPool` has no `get_kv_layer_ids()` (that is a
        Qwen-fork API); its `kv_buffer` is indexed 0..layer_num-1, where
        layer_num counts *full-attention* layers only. Ids are metadata here --
        the frame is per-layer-position, and both peers derive the same order
        from `kv_args` -- so a dense index is correct and the count check below
        is what actually guards the geometry.
        """
        getter = getattr(pool, "get_kv_layer_ids", None)
        if getter is not None:
            return [int(x) for x in getter()]
        start = int(getattr(pool, "start_layer", 0) or 0)
        return [start + i for i in range(len(pool.kv_buffer))]

    def _tensor_for(self, pool, ptr):
        for tensor in pool.kv_buffer:
            if tensor.data_ptr() == ptr:
                return tensor
        raise ValueError("KVServe GLM: page pointer not found in the pool")

    def _pad_for_group(self, name: str, width: int) -> int:
        """Never-written tail of a token row, or 0 when the row is fully used.

        Target: the profile knows the answer (656 = 512 + 16 + 128 pad).
        Draft: inferred, then *audited on device* by the front -- which refuses
        to elide a non-zero tail. A wrong guess is a loud error, never silent
        corruption.
        """
        profile_width = int(getattr(self.layout, "width", 0) or 0)
        profile_pad = int(getattr(self.layout, "pad_bytes", 0) or 0)
        if name == "target":
            if profile_width and width != profile_width:
                raise ValueError(
                    "KVServe GLM: target page row is %d B/token but the profile "
                    "expects %d B/token. The attention backend changed the packed "
                    "MLA layout (tilelang/trtllm do); this front cannot encode it."
                    % (width, profile_width)
                )
            return profile_pad
        # Draft pool (EAGLE): same MLA packing convention, different row width.
        return profile_pad if width == profile_width else 0

    def _plan(self, page_capacity: int) -> None:
        """Choose pages-per-chunk and per-group slot regions.

        `_chunk_bytes` grows monotonically with the page count, so the largest
        page count that fits `chunk_bytes` is found by bisection -- a linear walk
        down from a 100k-page pool would take minutes at startup.
        """
        budget = int(self.runtime.chunk_bytes)
        low, high = 0, int(page_capacity)
        while low < high:
            mid = (low + high + 1) // 2
            if self._chunk_bytes(self.groups, mid) <= budget:
                low = mid
            else:
                high = mid - 1
        if low <= 0:
            raise ValueError(
                "KVServe GLM: chunk_bytes cannot hold a single page of every group "
                "(need %d B, have %d B)"
                % (self._chunk_bytes(self.groups, 1), budget)
            )
        self.max_pages = low
        region = 0
        for group in self.groups:
            group.region = region
            group.region_bytes = self._frame_bytes(group, low)
            region += group.region_bytes
        self.slot_bytes = region

    def _frame_bytes(self, group, pages: int) -> int:
        import kvserve.codec.pd.python.glm_mla_frames as engine

        payload = pages * self.page_size * (group.width - group.pad_bytes) * len(
            group.layers
        )
        return (
            engine.HEADER.size
            + engine.DIGEST_BYTES
            + self.runtime.max_compressed(payload)
        )

    def _chunk_bytes(self, groups, pages: int) -> int:
        return sum(self._frame_bytes(g, pages) for g in groups)

    def payload_ratio(self) -> float:
        """Wire bytes per KV byte before LC: the geometric (pad) saving only."""
        raw = sum(g.width for g in self.groups)
        payload = sum(g.width - g.pad_bytes for g in self.groups)
        return raw / payload if payload else 1.0

    # ---- registration ----------------------------------------------------

    def registration(self, session_id: str) -> bytes:
        """Decode -> prefill: where to RDMA this rank's frames."""
        return REGISTRATION + msgspec.msgpack.encode(
            [
                session_id,
                self.profile,
                self.runtime.wire.data_ptr(),
                self.runtime.wire.numel(),
                self.slots,
                self.slot_bytes,
                self.max_pages,
            ]
        )

    def register_peer(self, body) -> str:
        session_id, profile, ptr, length, slots, slot_bytes, max_pages = (
            msgspec.msgpack.decode(body)
        )
        if profile != self.profile:
            raise ValueError(
                "KVServe GLM peer profile mismatch: peer=%s local=%s "
                "(page geometry, codec build or chunking differ)"
                % (profile, self.profile)
            )
        if (slots, slot_bytes, max_pages) != (self.slots, self.slot_bytes, self.max_pages):
            raise ValueError(
                "KVServe GLM peer slot geometry mismatch: peer=%s local=%s"
                % (
                    (slots, slot_bytes, max_pages),
                    (self.slots, self.slot_bytes, self.max_pages),
                )
            )
        with self._peer_lock:
            self._peers[session_id] = (int(ptr), int(length))
        log.info(
            "KVSERVE_GLM_PEER_REG session=%s ptr=0x%x bytes=%d slots=%d",
            session_id,
            ptr,
            length,
            slots,
        )
        return session_id

    # ---- prefill: send ---------------------------------------------------

    def _slot(self) -> int:
        with self._cursor_lock:
            index = self._slot_cursor
            self._slot_cursor = (self._slot_cursor + 1) % self.slots
        return index

    def send_chunk(self, session_id, src_indices, dst_indices, peer) -> int:
        """Replace the stock page RDMA with frame transfer for this chunk.

        Returns 0 on success (the Mooncake convention the caller checks). Any
        failure raises: `transfer_worker` turns that into a failed room, which is
        what we want -- a half-written KV page must never be marked Success.
        """
        import torch

        if self._poisoned is not None:
            raise RuntimeError(
                "KVServe GLM is quarantined after a transport failure: %s"
                % self._poisoned
            )
        src = [int(x) for x in src_indices]
        dst = [int(x) for x in dst_indices]
        if not src or len(src) != len(dst):
            raise ValueError("KVServe GLM: source and destination page counts differ")

        raw_total = wire_total = compressed_frames = 0
        encode_ns = restore_ns = 0
        begin = time.perf_counter_ns()
        for start in range(0, len(src), self.max_pages):
            chunk_src = src[start : start + self.max_pages]
            chunk_dst = dst[start : start + self.max_pages]
            slot = self._slot()
            with self._slot_locks[slot]:
                base = slot * self.slot_bytes
                tensors = torch.tensor(
                    chunk_src, dtype=torch.long, device=self.runtime.device
                )
                sent = []
                enc_begin = time.perf_counter_ns()
                with torch.cuda.device(self.runtime.device), torch.cuda.stream(
                    self.runtime.stream
                ):
                    for group, frame in zip(self.groups, self.frames[slot]):
                        start = base + group.region
                        wire = self.runtime.wire[start : start + group.region_bytes]
                        size, compressed, extra = frame.encode(tensors, wire=wire)
                        sent.append((group, size, compressed, extra))
                        if compressed:
                            compressed_frames += 1
                    self.runtime.stream.synchronize()
                encode_ns += time.perf_counter_ns() - enc_begin
                for group, size, _, _ in sent:
                    raw_total += (
                        len(chunk_src) * self.page_size * group.width * len(group.layers)
                    )
                    wire_total += size
                decode_ns = self._transfer(session_id, chunk_dst, sent, base, peer)
                if decode_ns:
                    restore_ns += int(decode_ns)

        # Guide formula: raw native input bytes / (compress + decompress seconds).
        # Network time is excluded on purpose -- it is what compression is meant to
        # reduce, so folding it in would make the codec look better than it is.
        # `scope=mla` states the numerator: this is the packed MLA layers only, not
        # the channels listed as native in KVSERVE_GLM_BUDGET.
        round_trip_ns = encode_ns + restore_ns
        log.info(
            "KVSERVE_GLM_SENT peer=%s pages=%d raw_bytes=%d wire_bytes=%d "
            "ratio=%.3f scope=mla compressed_frames=%d wall_ms=%.3f "
            "encode_ms=%.3f restore_ms=%.3f rt_gbs=%.2f",
            peer,
            len(src),
            raw_total,
            wire_total,
            (raw_total / wire_total) if wire_total else 0.0,
            compressed_frames,
            (time.perf_counter_ns() - begin) / 1e6,
            encode_ns / 1e6,
            restore_ns / 1e6,
            # bytes/ns is already GB/s: 1e9 B/s == 1 GB/s at 1 B/ns.
            (raw_total / round_trip_ns) if round_trip_ns else 0.0,
        )
        return 0

    def _transfer(self, session_id, dst_pages, sent, base, peer):
        with self._peer_lock:
            entry = self._peers.get(session_id)
        if entry is None:
            raise RuntimeError(
                "KVServe GLM: decode rank %r never registered its wire arena"
                % session_id
            )
        dst_ptr, dst_len = entry
        if base + self.slot_bytes > dst_len:
            raise ValueError(
                "KVServe GLM slot %d exceeds the peer arena (%d B)"
                % (base // self.slot_bytes, dst_len)
            )

        src_base = self.runtime.wire.data_ptr()
        blocks = [
            (src_base + base + group.region, dst_ptr + base + group.region, size)
            for group, size, _, _ in sent
        ]
        sequence = uuid.uuid4().hex
        done = threading.Event()
        result: list = []
        with self._ack_lock:
            self._ack[sequence] = (done, result)
        try:
            rc = self.manager._transfer_data(session_id, blocks)
            if rc != 0:
                self._poisoned = "write rc=%d" % rc
                raise RuntimeError("Mooncake KVServe GLM write failed: %s" % rc)
            self._send(
                peer,
                READY,
                msgspec.msgpack.encode(
                    [
                        sequence,
                        base,
                        dst_pages,
                        [[size, int(compressed), extra] for _, size, compressed, extra in sent],
                        self.profile,
                        self.manager.local_ip,
                        int(self.manager.rank_port),
                    ]
                ),
            )
            if not done.wait(ACK_TIMEOUT_S):
                self._poisoned = "restore ACK timeout"
                raise TimeoutError("KVServe GLM restoration ACK timed out")
        finally:
            with self._ack_lock:
                self._ack.pop(sequence, None)
        status, restore_ns = result[0] if result else ("error:no ack", None)
        if status != "ok":
            raise RuntimeError("KVServe GLM restore failed on decode: %s" % status)
        return restore_ns

    def handle_ack(self, body) -> None:
        payload = msgspec.msgpack.decode(body)
        sequence, status = payload[0], payload[1]
        # Decode reports how long its restore took, so the sender can print a
        # round-trip throughput on the *codec* clock instead of a wall clock that
        # includes the network (guide: raw bytes / (compress + decompress)).
        restore_ns = int(payload[2]) if len(payload) > 2 else None
        with self._ack_lock:
            entry = self._ack.get(sequence)
        if entry is not None:
            entry[1].append((status, restore_ns))
            entry[0].set()

    # ---- decode: restore -------------------------------------------------

    def handle_ready(self, body, peer=None) -> None:
        """Decode side: restore the frames that just landed in our wire arena."""
        import torch

        (
            sequence,
            base,
            dst_pages,
            metas,
            profile,
            host,
            port,
        ) = msgspec.msgpack.decode(body)
        peer = peer or (host, int(port))
        status = "ok"
        begin = time.perf_counter_ns()
        slot = (base // self.slot_bytes) if self.slot_bytes else 0
        try:
            if profile != self.profile:
                raise ValueError(
                    "KVServe GLM frame profile mismatch: frame=%s local=%s"
                    % (profile, self.profile)
                )
            if len(metas) != len(self.frames[0]):
                raise ValueError(
                    "KVServe GLM frame carries %d groups, local has %d"
                    % (len(metas), len(self.frames[0]))
                )
            if not 0 <= slot < self.slots or base != slot * self.slot_bytes:
                raise ValueError("KVServe GLM frame base is not a slot boundary")
            wire = self.runtime.wire
            indices = torch.tensor(
                dst_pages, dtype=torch.long, device=self.runtime.device
            )
            with torch.cuda.device(self.runtime.device), torch.cuda.stream(
                self.runtime.stream
            ):
                for group, frame, (size, compressed, extra) in zip(
                    self.groups, self.frames[slot], metas
                ):
                    start = base + group.region
                    if start + size > wire.numel():
                        raise ValueError("KVServe GLM frame exceeds the local arena")
                    frame.restore(indices, size, extra, wire=wire[start:])
                self.runtime.stream.synchronize()
        except Exception as exc:  # noqa: BLE001 - must be reported, not raised
            status = "error:%s" % exc
            log.exception("KVSERVE_GLM_RESTORE_FAIL")
        log.info(
            "KVSERVE_GLM_RESTORED pages=%d groups=%d status=%s restore_ms=%.3f",
            len(dst_pages),
            len(metas),
            status,
            (time.perf_counter_ns() - begin) / 1e6,
        )
        if peer is None:
            # Without a reply address the sender would block until the ACK
            # timeout; make that impossible rather than silently hang.
            raise RuntimeError(
                "KVServe GLM cannot ACK: no prefill address was attached to READY"
            )
        self._send(
            peer,
            ACK,
            msgspec.msgpack.encode(
                [sequence, status, (time.perf_counter_ns() - begin)]
            ),
        )

    # ---- control transport ----------------------------------------------

    def _send(self, peer, tag, payload: bytes) -> None:
        from sglang.srt.utils.network import NetworkAddress

        address = NetworkAddress(peer[0], int(peer[1]))
        key = address.to_tcp()
        with self._socket_lock:
            socket = self._sockets.get(key)
            if socket is None:
                socket = self.manager._connect(key, is_ipv6=address.is_ipv6)
                self._sockets[key] = socket
        socket.send_multipart([tag, payload])
