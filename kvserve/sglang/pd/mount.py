"""Helpers to expose product P/D glue on historical import paths."""
from __future__ import annotations

import sys
from pathlib import Path


def shim_pd_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "shims" / "hygon_0_5_18" / "pd"


def mooncake_overlay_dir() -> Path:
    return Path(__file__).resolve().parent / "mooncake"


def prepend_sys_path(*paths: Path) -> list[str]:
    """Prepend directories for flat overlay modules (shim forks)."""
    added = []
    for path in paths:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
            added.append(text)
    return added


def install_flat_shim_path() -> list[str]:
    """Make hygon shim pd/ importable as flat modules (prefill, conn, …)."""
    return prepend_sys_path(shim_pd_dir())


def mooncake_package_hint() -> str:
    """Prefer ``kvserve.sglang.enable()``; mount/PYTHONPATH is transitional only."""
    return (
        "Preferred: `KVSERVE_ENABLE=1` then `import kvserve.sglang` / "
        "`from kvserve.sglang import enable; enable(force=True)` "
        "(aliases `sglang.srt.disaggregation.mooncake.*` → product mooncake). "
        "Transitional: PYTHONPATH/meta_path at "
        f"{mooncake_overlay_dir()} or import MooncakeLC from kvserve.sglang.pd."
    )
