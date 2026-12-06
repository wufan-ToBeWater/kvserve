"""Interpreter bootstrap so spawn() workers enable kvserve before SGLang.

SGLang engine uses ``multiprocessing`` start method ``spawn``. The parent that
runs ``harness.pd.entry_sglang`` enables shims, but child schedulers start a
fresh interpreter and would otherwise import stock
``HybridMambaDecodeReqToTokenPool`` (no PLE / ``ngram_pool.context``). Put this
directory first on ``PYTHONPATH`` so every process with ``KVSERVE_ENABLE=1``
installs shims at startup.
"""
from __future__ import annotations

import os
import sys


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


if _truthy("KVSERVE_ENABLE"):
    # Must run before kvserve.sglang pulls in SGLang/tvm_ffi (see module doc).
    try:
        import kvserve_tvm_prebuild

        kvserve_tvm_prebuild.ensure()
    except Exception as exc:  # noqa: BLE001 — a missing addon only costs an allocator
        print(f"KVSERVE_BOOT: tvm-ffi prebuild skipped: {exc!r}", file=sys.stderr, flush=True)
    try:
        import kvserve.sglang  # noqa: F401  # side-effect: enable()
    except Exception as exc:  # noqa: BLE001 — abort launch rather than run raw
        print(
            f"KVSERVE_BOOT: enable failed: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2) from exc
    else:
        # One line so logs show workers actually took the shim path.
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
