"""Interpreter bootstrap so spawn() workers enable kvserve before SGLang.

优先委托 :func:`kvserve.boot.bootstrap.install`（与 ``.pth`` / ``kvserve-launch``
共用一份逻辑）；如果 kvserve 包不可导入（例如只挂载了 harness），退回原来的内联实现。

只有 ``KVSERVE_ENABLE`` 为真时才做任何事，因此关闭开关时与原生解释器一致。
"""
from __future__ import annotations

import os
import sys


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _legacy() -> None:
    try:
        import kvserve_tvm_prebuild

        kvserve_tvm_prebuild.ensure()
    except Exception as exc:  # noqa: BLE001
        print(f"KVSERVE_BOOT: tvm-ffi prebuild skipped: {exc!r}", file=sys.stderr, flush=True)
    try:
        import kvserve.sglang  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"KVSERVE_BOOT: enable failed: {exc!r}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc


if _truthy("KVSERVE_ENABLE"):
    try:
        from kvserve.boot import bootstrap

        bootstrap.install(force=True)
    except SystemExit:
        raise
    except Exception:
        _legacy()
