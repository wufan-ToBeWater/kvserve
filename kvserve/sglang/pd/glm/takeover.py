"""Takeover points that wire `GlmMooncakeLC` into the unmodified GLM SGLang fork.

Four hooks, no file replacement
===============================

The Qwen release integrates by bind-mounting whole replacement modules over
`sglang.srt.disaggregation.prefill/decode/conn`. That is not viable here: the GLM
fork's `prefill.py` (2815 lines) and `decode.py` (3893 lines) are another
generation, so a Qwen overlay mounted over them breaks the model path. Instead
this module attaches at four narrow seams, all existing attributes:

+---+--------------------------------------+------------------------------------+
| # | seam                                 | why here                           |
+===+======================================+====================================+
| 1 | `CommonKVManager.__init__`           | the PULL socket is created here and |
|   | (wrapped; original still runs)       | the reader threads start *later*,   |
|   |                                      | so the proxy must be in place now   |
+---+--------------------------------------+------------------------------------+
| 2 | `Prefill/DecodeBootstrap`            | last point where both the KV pool   |
|   | `._init_kv_manager` (wrapped)        | and the manager exist               |
+---+--------------------------------------+------------------------------------+
| 3 | `MooncakeKVManager.send_kvcache`     | the exact call that moves KV pages, |
|   | (replaced per instance)              | and it returns before the room is   |
|   |                                      | marked Success                      |
+---+--------------------------------------+------------------------------------+
| 4 | `MooncakeKVReceiver._register_kv_args`| the only moment decode knows which |
|   | (wrapped; original still runs)       | prefills to tell about its arena    |
+---+--------------------------------------+------------------------------------+

Why hook 1 is `__init__` and not "replace `server_socket` after the fact": that
would be a real bug, not a style choice. `MooncakeKVManager.__init__` starts the
prefill bootstrap thread and the decode thread, and each immediately blocks
inside `self.server_socket.recv_multipart()`. Re-binding the attribute afterwards
leaves that pending call reading the *old* socket object, so the first KVServe
ACK/READY would be delivered to the stock parser and crash on its fixed field
positions. Wrapping at `__init__` puts the proxy in the path before any thread
grabs the socket.

Why `recv_multipart` at all: both loops dispatch on `msg[0]`, so consuming the
KVServe control frames inside recv keeps the restore strictly ordered before the
`[room, Success, rank]` message that follows it -- without duplicating either
loop or touching their staging/aux/hisparse branches.

Failure policy: hooks install only when `KVSERVE_GLM_LC=1`, and any attach
failure raises. A half-installed takeover that silently fell back to raw transfer
would be indistinguishable from a compression regression.
"""

from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger(__name__)

ENV_ENABLE = "KVSERVE_GLM_LC"
_STATE = {"lc": None, "sockets": 0, "managers": 0}

_COMMON_CONN = "sglang.srt.disaggregation.common.conn"
_MOONCAKE_CONN = "sglang.srt.disaggregation.mooncake.conn"
_BOOTSTRAPS = (
    ("sglang.srt.disaggregation.prefill", "PrefillBootstrap"),
    ("sglang.srt.disaggregation.decode", "DecodeBootstrap"),
)


def _enabled() -> bool:
    value = (os.environ.get(ENV_ENABLE) or "").strip().lower()
    return value in ("1", "true", "yes", "on")


def lc_of(manager):
    return getattr(manager, "_kvserve_glm", None)


# ---------------------------------------------------------------------------
# hook 1: control-plane socket, installed before the reader threads start
# ---------------------------------------------------------------------------


class GlmSocketProxy:
    """Wrap the manager's PULL socket, consuming KVServe frames in place.

    Holds the *manager*, not the LC object: the socket exists before `attach()`
    does, so the LC front is resolved on each call.
    """

    __slots__ = ("_socket", "_manager")

    def __init__(self, socket, manager):
        self._socket = socket
        self._manager = manager

    def __getattr__(self, name):
        return getattr(self._socket, name)

    def _lc(self):
        lc = lc_of(self._manager)
        if lc is None:
            raise RuntimeError(
                "KVServe GLM control frame arrived but this rank has no LC front "
                "bound. KVSERVE_GLM_LC=1 must match on the prefill and decode side."
            )
        return lc

    def recv_multipart(self, *args, **kwargs):
        from kvserve.sglang.pd.mooncake.glm_lc import ACK, READY, REGISTRATION

        while True:
            msg = self._socket.recv_multipart(*args, **kwargs)
            if not msg:
                return msg
            tag = msg[0]
            if tag == READY:
                self._lc().handle_ready(msg[1])
                continue
            if tag == ACK:
                self._lc().handle_ack(msg[1])
                continue
            if tag == REGISTRATION:
                self._lc().register_peer(msg[1])
                continue
            return msg


def _patch_common_conn(module) -> None:
    cls = getattr(module, "CommonKVManager", None)
    if cls is None:
        raise RuntimeError("KVServe GLM: CommonKVManager is missing")
    original = getattr(cls, "__init__", None)
    if original is None:
        raise RuntimeError("KVServe GLM: CommonKVManager.__init__ is missing")
    if getattr(original, "_kvserve_glm", False):
        return

    def __init__(self, *args, _original=original, **kwargs):
        _original(self, *args, **kwargs)
        socket = getattr(self, "server_socket", None)
        if socket is None:
            raise RuntimeError("KVServe GLM: no server_socket after manager init")
        if not isinstance(socket, GlmSocketProxy):
            self.server_socket = GlmSocketProxy(socket, self)
            _STATE["sockets"] += 1

    __init__._kvserve_glm = True
    cls.__init__ = __init__
    log.info("KVSERVE_GLM_HOOK CommonKVManager.__init__ (control socket)")


# ---------------------------------------------------------------------------
# hook 2: bind at manager creation
# ---------------------------------------------------------------------------


def attach(manager, pool, draft_pool, model_config) -> None:
    """Bind the LC front to a freshly created manager. Raises on any mismatch."""
    from kvserve.sglang.pd.mooncake.glm_lc import GlmLCBuffers, GlmMooncakeLC

    if lc_of(manager) is not None:
        return
    if pool is None:
        raise ValueError("KVServe GLM: the bootstrap has no token_to_kv_pool")
    layout = layout_for(model_config)
    gpu_id = int(getattr(manager.kv_args, "gpu_id", 0))
    chunk_bytes = int(os.environ.get("KVSERVE_GLM_CHUNK_BYTES", str(16 * 1024**2)))
    runtime = GlmLCBuffers(gpu_id, chunk_bytes)
    lc = GlmMooncakeLC(manager, runtime, layout)
    lc.bind(pool, draft_pool)
    manager._kvserve_glm = lc
    install_send_hook(manager)
    _STATE["lc"] = lc
    _STATE["managers"] += 1
    log.info(
        "KVSERVE_GLM_ATTACH role=%s gpu=%d profile=%s",
        getattr(manager, "disaggregation_mode", "?"),
        gpu_id,
        lc.profile,
    )


def layout_for(model_config):
    """Read the *serving* text config. Never a hardcoded constant."""
    from kvserve.profiles.glm.layout_glm53_mla_nsa import glm53_layout_from_hf_config

    hf = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if hf is None:
        raise ValueError("KVServe GLM: no HF config on the scheduler model_config")
    config = hf.to_dict() if hasattr(hf, "to_dict") else dict(hf)
    layout = glm53_layout_from_hf_config(config)
    log.info(
        "KVSERVE_GLM_LAYOUT width=%d payload=%d pad=%d layers=%s",
        layout.width,
        layout.payload_bytes,
        layout.pad_bytes,
        list(layout.full_attn_layers),
    )
    return layout


def _patch_bootstrap(module_name: str, class_name: str):
    def patch(module):
        cls = getattr(module, class_name, None)
        if cls is None:
            raise RuntimeError(f"KVServe GLM: {module_name}.{class_name} is missing")
        original = getattr(cls, "_init_kv_manager", None)
        if original is None:
            raise RuntimeError(
                f"KVServe GLM: {class_name}._init_kv_manager is missing"
            )
        if getattr(original, "_kvserve_glm", False):
            return

        def _init_kv_manager(self, _original=original):
            manager = _original(self)
            attach(
                manager,
                getattr(self, "token_to_kv_pool", None),
                getattr(self, "draft_token_to_kv_pool", None),
                self.scheduler.model_config,
            )
            return manager

        _init_kv_manager._kvserve_glm = True
        cls._init_kv_manager = _init_kv_manager
        log.info("KVSERVE_GLM_HOOK %s._init_kv_manager", class_name)

    return patch


# ---------------------------------------------------------------------------
# hook 3: send path
# ---------------------------------------------------------------------------


def install_send_hook(manager) -> None:
    """Hook 3. Per instance, so an LC-off rollout keeps the stock method."""
    cls = type(manager)
    original = cls.send_kvcache
    if getattr(original, "_kvserve_glm", False):
        return

    def send_kvcache(
        self,
        mooncake_session_id,
        prefill_kv_indices,
        dst_kv_ptrs,
        dst_kv_indices,
        executor,
        _original=original,
    ):
        lc = lc_of(self)
        if lc is None:
            return _original(
                self,
                mooncake_session_id,
                prefill_kv_indices,
                dst_kv_ptrs,
                dst_kv_indices,
                executor,
            )
        info = self.decode_kv_args_table.get(mooncake_session_id)
        if info is None:
            raise RuntimeError(
                "KVServe GLM: no registration for session %r" % mooncake_session_id
            )
        return lc.send_chunk(
            mooncake_session_id,
            prefill_kv_indices,
            dst_kv_indices,
            (info.endpoint, int(info.dst_port)),
        )

    send_kvcache._kvserve_glm = True
    send_kvcache._kvserve_original = original
    manager.send_kvcache = send_kvcache.__get__(manager, cls)
    log.info("KVSERVE_GLM_HOOK MooncakeKVManager.send_kvcache")


# ---------------------------------------------------------------------------
# hook 4: decode -> prefill arena registration
# ---------------------------------------------------------------------------


def _patch_receiver(module) -> None:
    cls = getattr(module, "MooncakeKVReceiver", None)
    if cls is None:
        raise RuntimeError("KVServe GLM: MooncakeKVReceiver is missing")
    original = getattr(cls, "_register_kv_args", None)
    if original is None:
        raise RuntimeError("KVServe GLM: MooncakeKVReceiver._register_kv_args is missing")
    if getattr(original, "_kvserve_glm", False):
        return

    def _register_kv_args(self, _original=original):
        _original(self)
        lc = lc_of(self.kv_mgr)
        if lc is None:
            return
        body = lc.registration(self.session_id)
        for bootstrap_info in self.bootstrap_infos or []:
            sock, lock = self._connect_to_bootstrap_server(bootstrap_info)
            with lock:
                sock.send_multipart([body])

    _register_kv_args._kvserve_glm = True
    cls._register_kv_args = _register_kv_args
    log.info("KVSERVE_GLM_HOOK MooncakeKVReceiver._register_kv_args")


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def install() -> dict:
    """Install every hook, before or after `sglang` is imported.

    Uses the product's post-import registry, so this may run from a process that
    imports `kvserve.sglang` first (the supported launch shape) -- the patches
    land when SGLang imports the modules, never on a re-imported copy.
    """
    if not _enabled():
        return {"mode": "off", "reason": f"{ENV_ENABLE} is not 1"}

    from kvserve.sglang.hooks import after_import, install_finder

    install_finder()
    targets = [
        (_COMMON_CONN, _patch_common_conn),
        (_MOONCAKE_CONN, _patch_receiver),
    ]
    for module_name, class_name in _BOOTSTRAPS:
        targets.append((module_name, _patch_bootstrap(module_name, class_name)))

    eager = []
    for module_name, callback in targets:
        if after_import(module_name, callback):
            eager.append(module_name)
    log.info(
        "KVSERVE_GLM_INSTALL pending=%s eager=%s",
        sorted(set(name for name, _ in targets) - set(eager)),
        eager,
    )
    return {
        "mode": "on",
        "hooks": [
            "CommonKVManager.__init__",
            "PrefillBootstrap._init_kv_manager",
            "DecodeBootstrap._init_kv_manager",
            "MooncakeKVManager.send_kvcache",
            "MooncakeKVReceiver._register_kv_args",
        ],
        "eager": eager,
        "state": dict(_STATE),
    }


def uninstall() -> None:
    """Remove the post-import callbacks (patched classes stay patched)."""
    from kvserve.sglang.hooks import clear_after_import

    clear_after_import()
