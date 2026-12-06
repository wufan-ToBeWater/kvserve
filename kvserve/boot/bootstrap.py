"""Interpreter-level activation for spawn() workers (opt-in).

SGLang's schedulers are started with ``multiprocessing`` ``spawn``, so they get a
fresh interpreter that never saw the parent's ``enable()``. Two ways to make
those children install the shims:

* a ``sitecustomize``/``.pth`` on ``sys.path`` that calls :func:`install`
  (``kvserve_boot.pth`` shipped with this package is exactly that, and it is
  **not** installed automatically), or
* the legacy ``harness/pd/boot/sitecustomize.py`` which delegates here first.

Everything is gated on ``KVSERVE_ENABLE``: with the switch off this module does
one ``os.environ.get`` and returns, so the process behaves like stock SGLang.
"""
from __future__ import annotations

import os
import sys

_INSTALLED = False


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def should_install() -> bool:
    return _truthy(os.environ.get("KVSERVE_ENABLE"))


def install(force: bool = False) -> bool:
    """Install the adapter shims once; return True when they are active."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if not (force or should_install()):
        return False
    # Must run before kvserve.sglang pulls in SGLang/tvm_ffi.
    try:
        import kvserve_tvm_prebuild

        kvserve_tvm_prebuild.ensure()
    except Exception as exc:  # noqa: BLE001 — a missing addon only costs an allocator
        print(f"KVSERVE_BOOT: tvm-ffi prebuild skipped: {exc!r}", file=sys.stderr, flush=True)
    try:
        import kvserve.sglang  # noqa: F401  # side effect: enable()
    except Exception as exc:  # noqa: BLE001 — abort launch rather than run raw
        print(f"KVSERVE_BOOT: enable failed: {exc!r}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
    _INSTALLED = True
    try:
        from kvserve.sglang import status

        st = status()
        print(
            f"KVSERVE_BOOT: enabled={st.enabled} arm={st.arm} "
            f"profile={st.profile} shim.decode={st.overlay.get('shim.decode', '?')}",
            file=sys.stderr,
            flush=True,
        )
    except Exception:  # noqa: BLE001
        print("KVSERVE_BOOT: enabled", file=sys.stderr, flush=True)
    return True
