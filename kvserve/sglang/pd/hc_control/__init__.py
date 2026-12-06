"""Prefill HC control-plane files (mode JSON, coalesce-ms)."""
from __future__ import annotations

import os
from importlib import resources
from pathlib import Path

ENV_HC_CONTROL_DIR = "KVSERVE_HC_CONTROL_DIR"


def hc_control_root() -> Path:
    override = os.environ.get(ENV_HC_CONTROL_DIR)
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{ENV_HC_CONTROL_DIR} is not a directory: {path}")
        return path
    try:
        base = resources.files("kvserve.sglang.pd")
        candidate = Path(str(base)) / "hc_control"
        if candidate.is_dir() and (candidate / "mode.json").exists():
            return candidate.resolve()
    except (TypeError, FileNotFoundError, ModuleNotFoundError):
        pass
    here = Path(__file__).resolve().parent
    if (here / "mode.json").exists():
        return here
    raise FileNotFoundError("kvserve hc_control directory not found")


def hc_control_path(*parts: str) -> Path:
    path = hc_control_root().joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"hc_control asset missing: {path}")
    return path
