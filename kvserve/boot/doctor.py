"""``kvserve-doctor``: print what the installed package will actually use.

Cheap, read-only, safe to run in any container:

    python -m kvserve.boot.doctor        # or: kvserve-doctor
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

KEYS = (
    "KVSERVE_ENABLE",
    "KVSERVE_ARM",
    "KVSERVE_PROFILE",
    "SGLANG_KVSERVE_CONFIG",
    "KVSERVE_PD_CODEC",
    "KVSERVE_PD_CONTEXT_LENGTH",
    "QWEN_PD_INT4_GDN",
    "QWEN_BENCH_PIPELINE",
    "QWEN_BENCH_FRAME_MIB",
    "QWEN_BENCH_EARLY_RESTORE",
    "KVSERVE_DECODE_GRAPH_ARGS",
)


def _digest(path: Path) -> str:
    try:
        return hashlib.md5(path.read_bytes()).hexdigest()[:12]
    except OSError:
        return "missing"


def main() -> int:
    import kvserve

    print(f"kvserve {kvserve.__version__}  ({Path(kvserve.__file__).parent})")
    try:
        import sglang

        print(f"sglang   {getattr(sglang, '__version__', '?')}  ({Path(sglang.__file__).parent})")
    except Exception as exc:  # noqa: BLE001 — doctor must not fail
        print(f"sglang   unavailable: {exc!r}")

    print("\nswitch:")
    for key in KEYS:
        print(f"  {key}={os.environ.get(key, '<unset>')}")

    try:
        from kvserve.sglang import status

        st = status()
        print(f"\nadapter: enabled={st.enabled} arm={st.arm} profile={st.profile}")
        for key, value in sorted(st.overlay.items()):
            print(f"  {key}={value}")
    except Exception as exc:  # noqa: BLE001
        print(f"\nadapter: status unavailable: {exc!r}")

    print("\nnative:")
    try:
        from kvserve.codec.loader import native_root

        root = Path(native_root())
        for name in ("lc-build", "d256", "legacy", "packet127"):
            sub = root / name
            if not sub.is_dir():
                continue
            libs = sorted(sub.glob("*.so"))
            if not libs:
                continue
            print(f"  {name}: {len(libs)} libs")
            for lib in libs[:4]:
                print(f"    {lib.name} md5={_digest(lib)} {lib.stat().st_size}B")
    except Exception as exc:  # noqa: BLE001
        print(f"  unavailable: {exc!r}")

    if "KVSERVE_ENABLE" not in os.environ:
        print("\nhint: set KVSERVE_ENABLE=1 to activate kvserve (off = stock sglang)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
