"""Minimal harness runtime helpers (P/D; no Store launch dependency)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def env_arm(default: str = "lc") -> str:
    value = (
        os.environ.get("KVSERVE_ARM")
        or os.environ.get("QWEN_PD_ARM")
        or default
    ).strip().lower()
    if value in ("raw", "0", "off", "fp8"):
        return "raw"
    if value in ("lc", "1", "on", "lossy", "mixhq"):
        return "lc"
    raise ValueError(f"invalid arm {value!r}; expected raw|lc")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path(name: str = "split_mixhq.json") -> Path:
    return repo_root() / "harness" / "pd" / "configs" / name
