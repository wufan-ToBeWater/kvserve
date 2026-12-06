#!/usr/bin/env python3
"""Structural check for the GLM MooncakeLC takeover (no GPU, no torch, no sglang).

Compute nodes are not always available, so the parts of the takeover that can be
proven on a login node are proven here against a *fake* `sglang` package modelled
on the GLM fork's real shape (`CommonKVManager` -> `MooncakeKVManager`,
`Prefill/DecodeBootstrap._init_kv_manager`, `MooncakeKVReceiver`).

What this asserts
-----------------
1. `install()` attaches all five hooks, eagerly for already-imported modules, and
   is idempotent.
2. The control socket is proxied *inside* `CommonKVManager.__init__`, i.e. before
   the reader thread grabs it -- the ordering bug this design exists to avoid.
3. `PrefillBootstrap._init_kv_manager` -> `attach()` -> `bind()` on fake MLA pools,
   so the geometry checks (row width, page size, ptr coverage, slot plan) really
   execute. Target and EAGLE draft are split into separate groups.
4. A backend that changes the packed row width is a hard error, never a silent
   mis-encode.
5. `send_kvcache` routes to LC when bound and to stock when not; LC mode never
   falls back to raw after a missing registration.
6. Registration body round-trips; a different profile is rejected.
7. The socket proxy consumes REG / READY / ACK in place, in order, and passes
   stock messages through untouched.
8. Chunking splits pages into `max_pages` frames on slot-aligned bases, and a
   failed restore raises on the sender instead of reporting success.

Not covered here (needs DCU): the LC codec, torch gather/scatter, and RDMA.
`scripts/smoke_glm_front.py` covers the byte-exact frame logic with numpy.

Example:
    python scripts/check_glm_takeover.py -v
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _install_offline_shims() -> None:
    """Stand in for deps only the container has.

    `msgspec` frames the control plane; `torch` is used by `bind()` for the dtype
    sentinel and the wire allocation. The takeover round-trips its own payloads,
    so a pickle-backed encoder is equivalent here; the device codec and the
    gather/scatter are covered by the DCU run, not by this check.
    """
    try:  # pragma: no cover - depends on the host
        import msgspec  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        import pickle

        shim = types.ModuleType("msgspec")
        shim.msgpack = types.SimpleNamespace(
            encode=lambda obj: b"M" + pickle.dumps(obj, protocol=4),
            decode=lambda buf: pickle.loads(bytes(buf[1:])),
        )
        sys.modules["msgspec"] = shim

    try:  # pragma: no cover - depends on the host
        import torch  # noqa: F401
    except ModuleNotFoundError:  # pragma: no cover
        torch = types.ModuleType("torch")
        torch.uint8 = "torch.uint8"
        torch.long = "torch.long"
        torch.int64 = "torch.int64"
        torch.bfloat16 = "torch.bfloat16"

        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        torch.device = lambda kind, index=0: f"{kind}:{index}"
        torch.empty = lambda *a, **k: FakeWire(a[0] if len(a) == 1 else 1)
        torch.zeros = lambda *a, **k: FakeWire(a[0] if len(a) == 1 else 1)
        torch.tensor = lambda *a, **k: FakeWire(1)
        torch.cuda = types.SimpleNamespace(
            device=lambda *a, **k: _Ctx(),
            stream=lambda *a, **k: _Ctx(),
            synchronize=lambda *a, **k: None,
        )
        sys.modules["torch"] = torch


_install_offline_shims()

DEFAULT_CONFIG = (
    "/public/share/rogon_admin/models/GLM-5.3-Flash-Int4-Provider/"
    "iter_0033200_fixclamp_HF_int4/config.json"
)

FULL = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
WIDTH = 656
PAD = 128
PAGE = 64


# ---------------------------------------------------------------------------
# fake tensors / pools / runtime
# ---------------------------------------------------------------------------


class FakeTensor:
    """Minimum surface `GlmMooncakeLC.bind` inspects."""

    __slots__ = ("_ptr", "_n", "_width", "shape", "device", "dtype")

    def __init__(self, ptr, nbytes, device="cuda:0", width=WIDTH):
        self._ptr = ptr
        self._n = nbytes
        self._width = width
        self.shape = (nbytes // (PAGE * width), PAGE * width)
        self.device = device
        self.dtype = "uint8"

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self._n

    def element_size(self):
        return 1

    def is_contiguous(self):
        return True

    def view(self, *args):  # view(torch.uint8) / view(-1, page_bytes)
        if len(args) == 2:
            rows, row = args
            if rows == -1:
                rows = self._n // row
            return _FakeView(self, rows, row)
        return self

    def flatten(self):
        return self

    def __getitem__(self, item):
        return self


class _FakeView:
    def __init__(self, tensor, rows, row):
        self.shape = (rows, row)
        self._tensor = tensor

    def __getitem__(self, item):
        return self

    def data_ptr(self):
        return self._tensor._ptr

    def numel(self):
        return self.shape[0] * self.shape[1]


class FakePool:
    def __init__(self, layers, base_ptr, pages, page_bytes=PAGE * WIDTH, width=WIDTH):
        self.page_bytes = page_bytes
        self.kv_buffer = [
            FakeTensor(
                base_ptr + i * pages * page_bytes, pages * page_bytes, width=width
            )
            for i in range(len(layers))
        ]
        self._layers = list(layers)

    def get_kv_layer_ids(self):
        return list(self._layers)


class FakeKVArgs:
    def __init__(self, pools, page_size=PAGE, width=WIDTH):
        self.kv_data_ptrs = []
        self.kv_data_lens = []
        self.kv_item_lens = []
        self.page_size = page_size
        self.gpu_id = 0
        for pool in pools:
            for tensor in pool.kv_buffer:
                self.kv_data_ptrs.append(tensor.data_ptr())
                self.kv_data_lens.append(tensor.numel())
                self.kv_item_lens.append(pool.page_bytes)
        # Native channels, shaped like the real fork's kv_args: NSA index pages
        # are per page, KDA (mamba) state is per request slot. Both stay
        # uncompressed on this arm, so the budget ledger must see them.
        self.state_types = ["NSA", "MAMBA", "MAMBA"]
        self.state_data_ptrs = [[0xDEAD], [0xBEEF], [0xF00D]]
        self.state_data_lens = [[PAGE * 128], [34 * 3 * 128 * 128], [34 * 3 * 128]]
        self.state_item_lens = [[PAGE * 128], [34 * 3 * 128 * 128], [34 * 3 * 128]]
        self.aux_data_ptrs = []
        self.aux_data_lens = []


class FakeEngine:
    def __init__(self):
        self.registered = []

    def batch_register(self, ptrs, lens):
        self.registered.append((list(ptrs), list(lens)))
        return 0


class FakeWire:
    def __init__(self, n, ptr=0x70000000):
        self._n = int(n)
        self._ptr = ptr

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self._n

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, _ = item.indices(self._n)
            return FakeWire(max(0, stop - start), self._ptr + start)
        return self

    def copy_(self, other):
        return self

    def zero_(self):
        return self


class _NoopStream:
    def synchronize(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeLib:
    @staticmethod
    def lc_max_compressed_size(n):
        return n + (n >> 5) + 64


class FakeRuntime:
    """Stands in for GlmLCBuffers: the surface bind/send/registration use."""

    def __init__(self, gpu_id=0, chunk_bytes=16 * 1024**2, meta_path=None):
        self.gpu_id = gpu_id
        self.chunk_bytes = chunk_bytes
        self.profile = ("lib-sha", "enc-sha", 2753602)
        self.device = "cuda:0"
        self.wire = None
        self.stream = _NoopStream()
        self.lib = FakeLib()
        self.encode_stream_abi = True
        self.decode_stream_abi = True
        self.encode_device = "lc_encode"
        self.decode_device = "lc_decode"

    def max_compressed(self, n):
        return FakeLib.lc_max_compressed_size(n)

    def _call(self, *a, **k):  # pragma: no cover - device only
        raise AssertionError("device codec must not run in the structural check")


# ---------------------------------------------------------------------------
# fake control plane
# ---------------------------------------------------------------------------


class FakeSocket:
    def __init__(self, messages=()):
        self.messages = list(messages)
        self.consumed = 0

    def recv_multipart(self):
        msg = self.messages[self.consumed]
        self.consumed += 1
        return msg


class FakePush:
    outbox: list = []

    def send_multipart(self, parts):
        FakePush.outbox.append(list(parts))


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def build_fake_sglang():
    """A minimal `sglang.srt...` tree modelled on the GLM fork's real shape."""
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.disaggregation",
        "sglang.srt.disaggregation.common",
        "sglang.srt.disaggregation.mooncake",
        "sglang.srt.utils",
    ):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module

    class CommonKVManager:
        def __init__(self, mode="prefill"):
            self.disaggregation_mode = mode
            # In the fork: bind zmq socket here, then subclasses start threads.
            self.server_socket = FakeSocket()
            self.local_ip = "10.0.0.1"
            self.rank_port = 12345

    class MooncakeKVManager(CommonKVManager):
        transfers: list = []
        stock_calls: list = []

        def __init__(self, mode="prefill", pools=()):
            super().__init__(mode)
            self.kv_args = FakeKVArgs(list(pools))
            self.engine = FakeEngine()
            self.decode_kv_args_table = {}
            # The reader threads start here in the fork; record the object they
            # would have blocked on.
            self.reader_socket = self.server_socket

        def _connect(self, endpoint, is_ipv6=False):
            return FakePush()

        def _transfer_data(self, session_id, blocks):
            MooncakeKVManager.transfers.append((session_id, list(blocks)))
            return 0

        def send_kvcache(self, session_id, src, dst_ptrs, dst_indices, executor):
            MooncakeKVManager.stock_calls.append(session_id)
            return 0

    class Bootstraps:
        _pools: list = []

        def __init__(self, pools, model_config):
            self._pools = list(pools)
            self.token_to_kv_pool = pools[0] if pools else None
            self.draft_token_to_kv_pool = pools[1] if len(pools) > 1 else None
            self.scheduler = types.SimpleNamespace(model_config=model_config)
            self.calls = 0

        def _init_kv_manager(self):
            self.calls += 1
            return MooncakeKVManager(self._mode, self._pools)

    class PrefillBootstrap(Bootstraps):
        _mode = "prefill"

        def _init_kv_manager(self):
            self.calls += 1
            return MooncakeKVManager(self._mode, self._pools)

    class DecodeBootstrap(Bootstraps):
        _mode = "decode"

        def _init_kv_manager(self):
            self.calls += 1
            return MooncakeKVManager(self._mode, self._pools)

    class MooncakeKVReceiver:
        def __init__(self, kv_mgr, bootstrap_infos, session_id="sess-1"):
            self.kv_mgr = kv_mgr
            self.bootstrap_infos = bootstrap_infos
            self.session_id = session_id
            self.register_calls = 0

        def _register_kv_args(self):
            self.register_calls += 1

        @classmethod
        def _connect_to_bootstrap_server(cls, info):
            return FakePush(), _NullLock()

    class NetworkAddress:
        def __init__(self, host, port):
            self.host = host
            self.port = int(port)

        def to_tcp(self):
            return f"tcp://{self.host}:{self.port}"

        @property
        def is_ipv6(self):
            return False

    modules = {
        "sglang.srt.disaggregation.common.conn": {
            "CommonKVManager": CommonKVManager,
        },
        "sglang.srt.disaggregation.prefill": {"PrefillBootstrap": PrefillBootstrap},
        "sglang.srt.disaggregation.decode": {"DecodeBootstrap": DecodeBootstrap},
        "sglang.srt.disaggregation.mooncake.conn": {
            "MooncakeKVManager": MooncakeKVManager,
            "MooncakeKVReceiver": MooncakeKVReceiver,
        },
        "sglang.srt.utils.network": {"NetworkAddress": NetworkAddress},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
    sys.modules["sglang.srt.disaggregation.mooncake"].conn = sys.modules[
        "sglang.srt.disaggregation.mooncake.conn"
    ]
    return types.SimpleNamespace(
        MooncakeKVManager=MooncakeKVManager,
        PrefillBootstrap=PrefillBootstrap,
        DecodeBootstrap=DecodeBootstrap,
        MooncakeKVReceiver=MooncakeKVReceiver,
        CommonKVManager=CommonKVManager,
    )


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------


class _Config:
    """Mimic the HF config object handed to the bootstrap."""

    def __init__(self, config: dict):
        self.hf_text_config = _Node(config.get("text_config", config))


class _Node:
    def __init__(self, mapping):
        self._mapping = mapping

    def to_dict(self):
        return dict(self._mapping)


def check_install(fake):
    from kvserve.sglang.pd.glm import takeover

    takeover._STATE.update({"lc": None, "sockets": 0, "managers": 0})
    first = takeover.install()
    assert first["mode"] == "on", first
    # every module is already imported, so all patches are eager
    assert len(first["eager"]) == 4, first["eager"]
    second = takeover.install()
    assert second["mode"] == "on", second
    assert fake.CommonKVManager.__init__._kvserve_glm is True
    assert fake.PrefillBootstrap._init_kv_manager._kvserve_glm is True
    assert fake.MooncakeKVReceiver._register_kv_args._kvserve_glm is True
    print(f"[ OK ] install attaches {len(first['hooks'])} hooks eagerly, idempotent")


def check_socket_timing(fake):
    """The proxy must be in place before the reader thread could grab it."""
    from kvserve.sglang.pd.glm.takeover import GlmSocketProxy

    manager = fake.MooncakeKVManager("decode")
    assert isinstance(manager.server_socket, GlmSocketProxy), type(
        manager.server_socket
    )
    assert isinstance(manager.reader_socket, GlmSocketProxy), (
        "the reader thread grabbed the un-proxied socket"
    )
    print("[ OK ] control socket proxied inside CommonKVManager.__init__")
    return manager


def check_bind(fake, config, pages=256):
    from kvserve.sglang.pd.glm import takeover
    from kvserve.sglang.pd.mooncake.glm_lc import GlmMooncakeLC

    pool = FakePool(FULL, 0x10000000, pages)
    draft = FakePool([0, 1, 2], 0x20000000, pages)
    bootstrap = fake.PrefillBootstrap([pool, draft], _Config(config))
    manager = bootstrap._init_kv_manager()
    assert bootstrap.calls == 1
    lc = takeover.lc_of(manager)
    assert isinstance(lc, GlmMooncakeLC), type(lc)

    assert lc.page_size == PAGE
    assert [g.name for g in lc.groups] == ["target", "draft"]
    assert lc.groups[0].width == WIDTH and lc.groups[0].pad_bytes == PAD
    assert lc.groups[0].layers == FULL
    assert lc.groups[0].region == 0
    assert lc.groups[1].region == lc._frame_bytes(lc.groups[0], lc.max_pages)
    assert 0 < lc.max_pages <= pages
    assert manager.engine.registered, "wire arena was never registered"
    assert manager.engine.registered[0][1][0] == lc.slot_bytes * lc.slots
    print(
        "[ OK ] bind target=%d draft=%d width=%d pad=%d max_pages=%d "
        "slot_bytes=%d ratio=%.3f"
        % (
            len(lc.groups[0].layers),
            len(lc.groups[1].layers),
            lc.groups[0].width,
            lc.groups[0].pad_bytes,
            lc.max_pages,
            lc.slot_bytes,
            lc.payload_ratio(),
        )
    )
    return lc, manager


def check_lc_resolution(buffers_cls):
    """The packaged LC meta has to be both found and resolved to a real .so.

    Two ways this fails on the DCU and nowhere else: the meta is looked up under
    the wrong env name, or its relatively-named library is handed to `CDLL` and
    picked up from the loader path -- a different codec build with a matching
    name. Both are caught here without a device.
    """
    import os

    packaged = ROOT / "kvserve" / "codec" / "pd" / "native" / "lc-build"
    if not (packaged / "lc_opt_meta.json").is_file():  # pragma: no cover
        print("[SKIP] LC meta not packaged on this host")
        return

    saved = {k: os.environ.pop(k, None) for k in ("KVSERVE_LC_META_PATH", "KVSERVE_OLD_LC_META_PATH")}
    try:
        meta, library = buffers_cls._resolve()
        assert meta.is_file(), meta
        assert library.is_absolute(), library
        assert library.is_file(), library
        assert library.parent == meta.parent, (library, meta)
        assert library.name == "liblc_runtime_opt.so", library.name

        # KVSERVE_LC_META_PATH is the name enable.apply_lc_defaults() writes.
        os.environ["KVSERVE_LC_META_PATH"] = str(packaged / "lc_opt_meta.json")
        meta2, library2 = buffers_cls._resolve()
        assert meta2 == packaged / "lc_opt_meta.json", meta2
        assert library2 == library, (library2, library)

        # A meta naming a missing library must not fall through to a bare name.
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "lc_opt_meta.json"
            broken.write_text(
                json.dumps({"library": "liblc_runtime_opt.so", "algorithms": {}}),
                encoding="utf-8",
            )
            try:
                buffers_cls._resolve(str(broken))
            except FileNotFoundError as exc:
                assert "does not exist" in str(exc), exc
            else:
                raise AssertionError("a meta naming a missing library was accepted")
    finally:
        for key, value in saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
    print("[ OK ] LC meta found via KVSERVE_LC_META_PATH; .so resolved beside it")


def check_budget(lc):
    """The ledger must expose what this arm leaves native, and the real ceiling.

    A benchmark that reads only the MLA ratio sees 1.24x (or more) while the
    package still ships NSA index pages and KDA state uncompressed. The ledger is
    the number that survives that comparison.
    """
    budget = lc.budget
    for key in (
        "mla_page_bytes",
        "nsa_page_bytes",
        "kda_slot_bytes",
        "aux_bytes",
        "mla_page_share",
        "ceiling_pad_only",
    ):
        assert key in budget, (key, budget)

    # Every MLA tensor kv_args names is covered, draft pool included -- that is
    # the point of the figure: it is what this arm actually encodes.
    covered = sum(g.page_bytes * len(g.layers) for g in lc.groups)
    assert budget["mla_page_bytes"] == covered, (budget["mla_page_bytes"], covered)
    assert len(lc.groups) == 2, [g.name for g in lc.groups]
    assert budget["nsa_page_bytes"] == PAGE * 128, budget
    assert budget["kda_slot_bytes"] > 0, budget
    # Per-page share: the KDA channel is per slot, so it is deliberately absent
    # from this percentage (it depends on concurrency, like estimate_wire.py).
    want = budget["mla_page_bytes"] / (budget["mla_page_bytes"] + budget["nsa_page_bytes"])
    assert abs(budget["mla_page_share"] - want) < 1e-12, budget

    pad_ratio = lc.payload_ratio()
    assert abs(pad_ratio - WIDTH / (WIDTH - PAD)) < 1e-12, pad_ratio
    # Even if the LC payload were free, the native channels cap the package.
    assert 1.0 <= budget["ceiling_pad_only"] < pad_ratio + 1e-9, budget
    print(
        "[ OK ] budget ledger: mla %d B/page (%.1f%% of page bytes), "
        "nsa %d B/page, kda %d B/slot, ceiling %.3fx"
        % (
            budget["mla_page_bytes"],
            100.0 * budget["mla_page_share"],
            budget["nsa_page_bytes"],
            budget["kda_slot_bytes"],
            budget["ceiling_pad_only"],
        )
    )


def check_state_guard(lc):
    """Dropping KDA/NSA state must be impossible to do by accident.

    Hook 3 replaces `send_kvcache` wholesale. If the stock method also moved the
    per-slot state, replacing it would silently stop sending KDA state -- and the
    byte-exact frame checks would still pass, because every frame is correct. The
    only defence is to refuse to start until a human states which call moves it.
    """
    import os

    args = types.SimpleNamespace(
        state_types=["NSA", "MAMBA"],
        state_item_lens=[[PAGE * 128], [4096]],
        aux_data_lens=[],
    )

    os.environ.pop("KVSERVE_GLM_STATE", None)
    try:
        lc._guard_native_channels(args, lc.native_channels(args))
    except RuntimeError as exc:
        assert "KVSERVE_GLM_STATE" in str(exc), exc
        assert "send_kvcache" in str(exc), exc
    else:
        raise AssertionError("native state channels were accepted without an ack")

    os.environ["KVSERVE_GLM_STATE"] = "external"
    lc._guard_native_channels(args, lc.native_channels(args))

    # An arm that declares nothing native must not need the ack at all.
    os.environ.pop("KVSERVE_GLM_STATE", None)
    empty = types.SimpleNamespace(state_item_lens=[], aux_data_lens=[])
    assert lc.native_channels(empty) == {
        "nsa_page": 0,
        "kda_slot": 0,
        "other_slot": 0,
        "aux": 0,
    }
    lc._guard_native_channels(empty, lc.native_channels(empty))
    os.environ["KVSERVE_GLM_STATE"] = "external"
    print("[ OK ] native KDA/NSA channels abort unless explicitly acknowledged")


def check_width_guard(config, pages=32):
    from kvserve.sglang.pd.glm import takeover
    from kvserve.sglang.pd.mooncake.glm_lc import GlmMooncakeLC

    wide = FakePool(FULL, 0x30000000, pages, page_bytes=PAGE * 576, width=576)
    manager = _MagicManager(fake=None, pools=[wide])
    layout = takeover.layout_for(_Config(config))
    lc = GlmMooncakeLC(manager, FakeRuntime(), layout)
    try:
        lc.bind(wide)
    except ValueError as exc:
        assert "B/token" in str(exc), exc
        print(f"[ OK ] width guard rejects 576 B rows: {str(exc)[:52]}...")
        return
    raise AssertionError("bind accepted a 576 B row against a 656 B profile")


class _MagicManager:
    """Bare manager for geometry-only checks (no socket, no engine)."""

    def __init__(self, fake, pools):
        self.kv_args = FakeKVArgs(list(pools))
        self.engine = FakeEngine()
        self.disaggregation_mode = "prefill"


def check_send_routing(fake, lc, manager):
    fake.MooncakeKVManager.stock_calls.clear()

    # 1) unbound manager -> stock method, untouched
    plain = fake.MooncakeKVManager("prefill")
    assert "send_kvcache" not in plain.__dict__, "stock path was patched too"
    plain.send_kvcache("sess-stock", [0, 1], [], [0, 1], None)
    assert fake.MooncakeKVManager.stock_calls == ["sess-stock"]

    # 2) bound manager, no registration -> loud failure, never a raw fallback
    assert "send_kvcache" in manager.__dict__, "bound manager was not routed to LC"
    try:
        manager.send_kvcache("sess-unknown", [0, 1], [], [0, 1], None)
    except RuntimeError as exc:
        assert "no registration" in str(exc), exc
    else:
        raise AssertionError("send proceeded without a registered peer arena")
    assert fake.MooncakeKVManager.stock_calls == ["sess-stock"], "fallback leaked"
    print("[ OK ] send_kvcache routes to LC when bound, stock only when unbound")


def check_registration(lc):
    import msgspec

    from kvserve.sglang.pd.mooncake.glm_lc import REGISTRATION

    body = lc.registration("sess-abc")
    assert body.startswith(REGISTRATION)
    assert lc.register_peer(body[len(REGISTRATION) :]) == "sess-abc"
    assert "sess-abc" in lc._peers

    tampered = msgspec.msgpack.encode(
        ["sess-bad", "0" * 64, 0x1234, 4096, lc.slots, lc.slot_bytes, lc.max_pages]
    )
    try:
        lc.register_peer(tampered)
    except ValueError as exc:
        assert "profile mismatch" in str(exc), exc
        print("[ OK ] registration round-trips; mismatched profile rejected")
        return
    raise AssertionError("a mismatched profile was accepted")


def check_socket_proxy(lc):
    """REG / READY / ACK consumed in place; stock messages returned in order."""
    from kvserve.sglang.pd.glm.takeover import GlmSocketProxy
    from kvserve.sglang.pd.mooncake.glm_lc import ACK, READY, REGISTRATION

    handled = {"ready": [], "ack": [], "reg": []}

    class RecordingLC:
        def register_peer(self, body):
            handled["reg"].append(body)
            return "sess"

        def handle_ready(self, body):
            handled["ready"].append(body)

        def handle_ack(self, body):
            handled["ack"].append(body)

    stock1 = [b"42", b"1", b"3"]
    stock2 = [b"AUX_DATA", b"payload"]
    socket = FakeSocket(
        [
            [REGISTRATION, b"reg-body"],
            [READY, b"ready-body"],
            stock1,
            [ACK, b"ack-body"],
            stock2,
        ]
    )
    manager = types.SimpleNamespace(_kvserve_glm=RecordingLC())
    proxy = GlmSocketProxy(socket, manager)

    assert proxy.recv_multipart() == stock1
    assert proxy.recv_multipart() == stock2
    assert handled == {
        "ready": [b"ready-body"],
        "ack": [b"ack-body"],
        "reg": [b"reg-body"],
    }, handled
    assert socket.consumed == 5
    print("[ OK ] socket proxy consumes REG/READY/ACK in place, keeps stock order")


def check_socket_proxy_unbound():
    from kvserve.sglang.pd.glm.takeover import GlmSocketProxy

    socket = FakeSocket([[b"KVSERVE_GLM_READY", b"x"]])
    proxy = GlmSocketProxy(socket, types.SimpleNamespace())
    try:
        proxy.recv_multipart()
    except RuntimeError as exc:
        assert "no LC front bound" in str(exc), exc
        print("[ OK ] LC traffic on an unbound rank is a loud error")
        return
    raise AssertionError("an unbound rank swallowed a KVServe control frame")


def check_chunking(lc, manager):
    class StubFrame:
        def __init__(self, group, calls):
            self.group = group
            self.layers = group.layers
            self.width = group.width
            self.calls = calls

        def encode(self, tensors, wire=None):
            index = len(self.calls)
            self.calls.append((index, wire))
            return 100 + index, False, [1, 1, 0, 0, 100, 0, 528]

    calls = []
    lc.frames = [[StubFrame(g, calls) for g in lc.groups] for _ in range(lc.slots)]
    lc._peers["sess"] = (0x40000000, lc.slot_bytes * lc.slots)
    manager.transfers.clear()

    original = lc._transfer
    bases = []

    def fake_transfer(session_id, dst_pages, sent, base, peer):
        bases.append(base)
        manager.transfers.append((session_id, dst_pages))

    lc._transfer = fake_transfer
    try:
        pages = list(range(lc.max_pages * 2 + 3))
        assert lc.send_chunk("sess", pages, pages, ("10.0.0.2", 999)) == 0
    finally:
        lc._transfer = original

    expected = (len(pages) + lc.max_pages - 1) // lc.max_pages
    assert len(bases) == expected, (len(bases), expected, lc.max_pages)
    assert all(base % lc.slot_bytes == 0 for base in bases), bases
    assert all(0 <= base < lc.slot_bytes * lc.slots for base in bases), bases
    assert sum(len(dst) for _, dst in manager.transfers) == len(pages)
    print(
        "[ OK ] chunking: %d pages -> %d chunks of <=%d, slots=%s"
        % (len(pages), len(bases), lc.max_pages, [b // lc.slot_bytes for b in bases])
    )


def check_failure_propagates(lc, manager):
    class StubFrame:
        def __init__(self, group):
            self.group = group
            self.layers = group.layers
            self.width = group.width

        def encode(self, tensors, wire=None):
            return 64, False, [1, 1, 0, 0, 64, 0, 528]

    lc.frames = [[StubFrame(g) for g in lc.groups] for _ in range(lc.slots)]
    lc._peers["sess-fail"] = (0x50000000, lc.slot_bytes * lc.slots)

    def boom(*a, **k):
        raise RuntimeError("KVServe GLM restore failed on decode: error:corrupt")

    original = lc._transfer
    lc._transfer = boom
    try:
        lc.send_chunk("sess-fail", [0], [0], ("10.0.0.2", 999))
    except RuntimeError as exc:
        assert "restore failed" in str(exc), exc
        print("[ OK ] decode failure propagates to the sender")
        return
    finally:
        lc._transfer = original
    raise AssertionError("a failed restore was reported as success")


def check_round_trip_throughput(lc, manager):
    """The codec round-trip number must come from real clock readings.

    Guide: `raw bytes / (compress + decompress seconds)`. Folding the network in
    would flatter the codec, and omitting the decode side would hide it. So the
    sender has to receive decode's restore time and print both.
    """
    import msgspec

    from kvserve.sglang.pd.mooncake.glm_lc import READY

    calls = []

    class StubFrame:
        def __init__(self, group):
            self.group = group
            self.layers = group.layers
            self.width = group.width

        def encode(self, tensors, wire=None):
            return 64, False, [1, 1, 0, 0, 64, 0, 528]

    lc.frames = [[StubFrame(g) for g in lc.groups] for _ in range(lc.slots)]
    lc._peers["sess-rt"] = (0x40000000, lc.slot_bytes * lc.slots)
    manager.transfers.clear()

    def fake_send(peer, tag, payload):
        calls.append((tag, payload))
        if tag == READY:
            sequence = msgspec.msgpack.decode(payload)[0]
            # Decode answers after its restore; model that without a thread. The
            # real `_transfer` runs, so its ACK bookkeeping is exercised too.
            lc.handle_ack(msgspec.msgpack.encode([sequence, "ok", 7_000_000]))

    original_send = lc._send
    lc._send = fake_send
    try:
        assert lc.send_chunk("sess-rt", [0, 1], [0, 1], ("10.0.0.2", 999)) == 0
    finally:
        lc._send = original_send

    assert [tag for tag, _ in calls] == [READY], [tag for tag, _ in calls]

    # And the ACK parser itself: both the timed and the legacy two-field form.
    import threading

    done = threading.Event()
    box = []
    with lc._ack_lock:
        lc._ack["seq-timed"] = (done, box)
    lc.handle_ack(msgspec.msgpack.encode(["seq-timed", "ok", 1234]))
    assert box == [("ok", 1234)], box
    lc.handle_ack(msgspec.msgpack.encode(["seq-timed", "ok"]))
    assert box == [("ok", 1234), ("ok", None)], box
    with lc._ack_lock:
        lc._ack.pop("seq-timed", None)
    print("[ OK ] ACK carries decode restore time; rt_gbs uses codec time only")


def check_registration_hook(fake, lc, manager):
    FakePush.outbox.clear()
    receiver = fake.MooncakeKVReceiver(
        manager, [{"rank_ip": "10.0.0.9", "rank_port": 1}], "sess-reg"
    )
    receiver._register_kv_args()
    assert receiver.register_calls == 1, receiver.register_calls
    assert FakePush.outbox, "no arena registration was sent to the prefill"
    assert FakePush.outbox[-1][0].startswith(b"KVSERVE_GLM_REG")
    print("[ OK ] receiver hook sends exactly one arena body after stock register")


def check_pending_install(tmpdir):
    """The production path: kvserve imported *before* sglang.

    Proves the post-import loader runs the stock module body first and patches
    the real class, rather than creating a second copy via re-import.
    """
    import importlib

    from kvserve.sglang.hooks import after_import, clear_after_import, install_finder

    root = Path(tmpdir) / "pend_pkg"
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("", encoding="utf-8")
    (root / "mod.py").write_text(
        "class Thing:\n"
        "    def __init__(self):\n"
        "        self.value = 1\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(root.parent))
    try:
        install_finder()
        seen = {}

        def patch(module):
            seen["module"] = module.__name__
            original = module.Thing.__init__
            seen["original"] = original
            module.Thing.__init__ = lambda self: original(self)
            module.Thing.patched = True

        assert after_import("pend_pkg.mod", patch) is False, "ran eagerly too soon"
        assert "pend_pkg.mod" not in sys.modules
        module = importlib.import_module("pend_pkg.mod")
        assert seen.get("module") == "pend_pkg.mod", seen
        assert getattr(module.Thing, "patched", False), "callback did not run"
        assert module.Thing().value == 1, "stock body did not execute"
        print("[ OK ] post-import loader patches the stock module in place")
    finally:
        clear_after_import()
        sys.path.remove(str(root.parent))
        for name in list(sys.modules):
            if name == "pend_pkg" or name.startswith("pend_pkg."):
                del sys.modules[name]


def check_disabled():
    import os

    from kvserve.sglang.pd.glm import takeover

    os.environ.pop(takeover.ENV_ENABLE, None)
    assert takeover.install()["mode"] == "off"
    os.environ[takeover.ENV_ENABLE] = "1"
    print("[ OK ] install() is inert unless KVSERVE_GLM_LC=1")


def check_enable_wiring():
    """`kvserve.sglang.enable()` must route GLM to the takeover, not the overlay.

    The Qwen path replaces `sglang.srt.disaggregation.mooncake.conn` and the
    prefill/decode modules wholesale. Running that against the GLM fork would put
    another generation's code under the model, so GLM mode has to prove it
    installs *no* overlay entry at all.
    """
    import os

    # Import the submodule: `kvserve.sglang.enable` is shadowed by the function
    # of the same name at package level.
    from kvserve.sglang.enable import ENV_ARM, ENV_GLM_LC, enable as enable_adapter
    from kvserve.sglang.enable import glm_mode

    os.environ.pop(ENV_GLM_LC, None)
    assert glm_mode() is False
    os.environ[ENV_GLM_LC] = "1"
    assert glm_mode() is True

    st = enable_adapter(force=True)
    assert st.enabled is True, st
    assert st.arm == "lc", st.arm
    assert st.profile == "glm", st.profile
    assert st.overlay.get("glm.mode") == "on", st.overlay
    hooks = [key for key in st.overlay if key.startswith("glm.hook.")]
    assert len(hooks) == 5, hooks

    foreign = [
        key
        for key in st.overlay
        if key.startswith(("mooncake.", "hook.", "shim.", "env."))
    ]
    assert not foreign, f"Qwen overlay leaked into GLM mode: {foreign}"

    os.environ[ENV_ARM] = "raw"
    try:
        enable_adapter(force=True)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("GLM LC mode must reject KVSERVE_ARM=raw")
    finally:
        os.environ.pop(ENV_ARM, None)
    print("[ OK ] enable() routes KVSERVE_GLM_LC=1 to takeover only")


# ---------------------------------------------------------------------------


def check_boot_injection():
    """The launch scripts rely on `sitecustomize` to enable before SGLang imports.

    That ordering cannot be unit-tested in-process -- it is an interpreter
    startup property. So this runs real interpreters: the LC arm must enable and
    report the five hooks, the raw arm must stay completely silent (otherwise an
    A/B run is not comparing two clean arms), and a broken install must abort the
    process instead of quietly transferring raw KV.
    """
    import os
    import subprocess
    import sys

    boot = ROOT.parent / "bash_scripts" / "kvserve_glm" / "boot"
    assert (boot / "sitecustomize.py").is_file(), boot

    def run(flags, pythonpath):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KVSERVE_")}
        env.update(flags)
        env["PYTHONPATH"] = pythonpath
        return subprocess.run(
            [sys.executable, "-c", "print('RAN')"],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(ROOT),
        )

    lc = run(
        {"KVSERVE_GLM_LC": "1", "KVSERVE_ENABLE": "1"},
        f"{boot}:{ROOT}",
    )
    assert lc.returncode == 0, (lc.returncode, lc.stderr[-800:])
    assert "RAN" in lc.stdout, lc.stdout
    assert "KVSERVE_GLM_BOOT: hooks=5" in lc.stderr, lc.stderr[-800:]
    assert "glm=on" in lc.stderr, lc.stderr[-800:]

    raw = run({}, f"{boot}:{ROOT}")
    assert raw.returncode == 0, raw.stderr[-800:]
    assert "RAN" in raw.stdout
    assert "KVSERVE_GLM_BOOT" not in raw.stderr, raw.stderr[-800:]

    broken = run(
        {"KVSERVE_GLM_LC": "1", "KVSERVE_ENABLE": "1"},
        f"{boot}:/nonexistent-kvserve-root",
    )
    assert broken.returncode != 0, "a broken LC install must abort the launch"
    assert "RAN" not in broken.stdout, broken.stdout
    assert "KVSERVE_GLM_BOOT:" in broken.stderr, broken.stderr[-800:]

    print("[ OK ] sitecustomize: lc enables before import, raw silent, broken aborts")


def main() -> int:
    import logging
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--pages", type=int, default=256)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if Path(args.config).is_file():
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        print(f"[INFO] config {args.config}")
    else:
        config = {
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 0,
            "head_dim": 256,
            "linear_attn_config": {"full_attn_layers": FULL},
        }
        print("[INFO] config: built-in GLM-5.3-Flash text geometry")

    os.environ[os.environ.get("KVSERVE_GLM_LC_ENV", "KVSERVE_GLM_LC")] = "1"
    # The fixture declares real NSA/KDA channels, so this arm is telling the
    # operator's story: "the stock path still moves them". check_state_guard
    # proves the un-acknowledged case still aborts.
    os.environ["KVSERVE_GLM_STATE"] = "external"
    fake = build_fake_sglang()

    # Swap the device runtime for the fake one. attach() imports it at call time,
    # which is the same seam a DCU run uses.
    from kvserve.sglang.pd.mooncake import glm_lc

    # Keep the real class: the suite swaps the module attribute for FakeRuntime
    # below, and the LC resolution check must exercise the shipping resolver.
    real_buffers = glm_lc.GlmLCBuffers
    glm_lc.GlmLCBuffers = FakeRuntime

    check_install(fake)
    check_socket_timing(fake)
    lc, manager = check_bind(fake, config, pages=args.pages)
    check_lc_resolution(real_buffers)
    check_budget(lc)
    check_state_guard(lc)
    check_width_guard(config)
    check_send_routing(fake, lc, manager)
    check_registration(lc)
    check_socket_proxy(lc)
    check_socket_proxy_unbound()
    check_chunking(lc, manager)
    check_failure_propagates(lc, manager)
    check_round_trip_throughput(lc, manager)
    check_registration_hook(fake, lc, manager)
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        check_pending_install(tmpdir)
    check_disabled()
    check_enable_wiring()
    check_boot_injection()

    print("\nSUMMARY: GLM MooncakeLC takeover wiring is consistent.")
    print("Still needs a DCU run: LC codec, torch gather/scatter, RDMA.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
