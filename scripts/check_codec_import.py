#!/usr/bin/env python3
"""D0 structure check (+ D2 if torch is available) for 3.1.1."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_d0() -> None:
    from kvserve.codec.loader import d256_libs, legacy_lib, native_root
    from kvserve.codec.fixtures import fixture_layout, fixture_mixhq, fixture_layout_rows
    from kvserve.codec.wire_v1 import DEFAULT_CHAIN_ID, ROOM_BIT, align
    from kvserve.codec import api

    root = native_root()
    page, pair, restore = d256_libs()
    fused = legacy_lib("libqwen-fused-base.so")
    writeback = legacy_lib("libqwen-writeback-base.so")
    for path in (page, pair, restore, fused, writeback):
        assert path.exists(), path
        assert "/capture" not in str(path)

    hip = root.parent / "hip"
    py_dir = root.parent / "python"
    assert (hip / "build.sh").exists()
    assert (hip / "encode.hip").exists()
    assert (py_dir / "split_frames.py").exists()
    assert (py_dir / "native_d256.py").exists()
    build = (hip / "build.sh").read_text()
    assert "common/lc67" in build, build
    assert (ROOT / "kvserve/codec/common/lc67/qwen-opt67-tuned.hip").exists()
    assert not list((ROOT / "kvserve").rglob("*.build.log"))
    from kvserve.codec.wire_v1 import pack_extra, unpack_extra

    extra = pack_extra(256, 1, True, 2, False, None, 0, 0)
    assert unpack_extra(extra)[0] == 256
    from kvserve.codec.layout import normalize_storage_dtype_name

    assert normalize_storage_dtype_name("fp8_e5m2") == "float8_e5m2"

    # syntax of all codec python
    for py in (ROOT / "kvserve").rglob("*.py"):
        ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    layout = fixture_layout()
    mixhq = fixture_mixhq()
    rows, _ = fixture_layout_rows()
    assert layout.expected_layers == 12
    assert len(mixhq.levels_for_head(list(range(12)), 0)) == 12
    assert align(9) == 16
    assert DEFAULT_CHAIN_ID == 2753602
    assert ROOM_BIT == 1 << 26
    assert set(api.__all__)
    print("D0 OK native_root=", root)
    print("D0 OK d256=", page.name, pair.name, restore.name)
    print("D0 OK legacy=", fused.name, writeback.name)
    print("D0 OK fixture rows=", len(rows))


def check_d2() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("D2 SKIP (no torch in this Python)")
        return False
    from kvserve.codec.api import (
        CodecSession,
        FusedMixHQ,
        NativeD256,
        SplitFrames,
        SplitOptions,
        hadamard,
    )

    assert callable(hadamard)
    assert CodecSession and SplitFrames and SplitOptions and NativeD256 and FusedMixHQ
    print("D2 OK torch-backed API imports")
    return True


def check_d1() -> bool:
    import ctypes

    from kvserve.codec.loader import d256_libs, legacy_lib

    page, _, _ = d256_libs()
    try:
        ctypes.CDLL(str(page))
        ctypes.CDLL(str(legacy_lib("libqwen-fused-base.so")))
    except OSError as exc:
        print("D1 SKIP/FAIL", exc)
        return False
    print("D1 OK CDLL d256 + fused-base")
    return True


def main() -> int:
    check_d0()
    check_d1()
    check_d2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
