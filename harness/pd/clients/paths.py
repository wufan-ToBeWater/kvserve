"""Data-root helpers for P/D clients (no third-party deps)."""
from __future__ import annotations

import os
from pathlib import Path

_CLIENTS_DIR = Path(__file__).resolve().parent
_PD_DIR = _CLIENTS_DIR.parent


def data_roots() -> list[Path]:
    """Search order: KVSERVE_PD_DATA → harness/pd/data → Release benchmarks/data."""
    roots: list[Path] = []
    env = os.environ.get("KVSERVE_PD_DATA")
    if env:
        roots.append(Path(env).expanduser().resolve())
    roots.append((_PD_DIR / "data").resolve())
    flash_root = _PD_DIR.parents[2]  # …/KVServe_GLM-5.3-Flash
    roots.append((flash_root / "KVServe_DCU_Release" / "benchmarks" / "data").resolve())
    out: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            out.append(root)
    return out


def resolve_data_file(*parts: str) -> Path:
    tried: list[str] = []
    for root in data_roots():
        path = root.joinpath(*parts)
        tried.append(str(path))
        if path.is_file():
            return path
    raise FileNotFoundError(
        "missing data file "
        + "/".join(parts)
        + "; set KVSERVE_PD_DATA or place under harness/pd/data. tried="
        + repr(tried)
    )
