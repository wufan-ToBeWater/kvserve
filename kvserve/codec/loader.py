"""Resolve packaged native libraries without /capture absolute paths."""
from __future__ import annotations

import os
from functools import lru_cache
from importlib import resources
from pathlib import Path


ENV_NATIVE_DIR = "KVSERVE_NATIVE_DIR"


@lru_cache(maxsize=1)
def native_root() -> Path:
    """Return the directory that contains `d256/`, `legacy/`, `lc-build/`."""
    override = os.environ.get(ENV_NATIVE_DIR)
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{ENV_NATIVE_DIR} is not a directory: {path}")
        return path
    # Prefer the installed package path; fall back to source tree layout.
    try:
        base = resources.files("kvserve.codec")
        candidate = Path(str(base)) / "pd" / "native"
        if candidate.is_dir():
            return candidate.resolve()
    except (TypeError, FileNotFoundError, ModuleNotFoundError):
        pass
    here = Path(__file__).resolve().parent
    candidate = here / "pd" / "native"
    if candidate.is_dir():
        return candidate
    raise FileNotFoundError("kvserve codec native directory not found")


def native_path(*parts: str) -> Path:
    path = native_root().joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"native asset missing: {path}")
    return path


def d256_libs() -> tuple[Path, Path, Path]:
    root = native_root() / "d256"
    return (
        root / "libqwen-fused-page-base.so",
        root / "libqwen-pair.so",
        root / "libqwen-restore.so",
    )


def legacy_lib(name: str) -> Path:
    return native_path("legacy", name)


def default_lc_meta_path() -> Path:
    """Packaged LC meta used when env meta paths are unset (Release-compatible)."""
    return native_root() / "lc-build" / "lc_opt_meta.json"
