#!/usr/bin/env python3
"""P/D page-level verify entry: formal Qwen profile + CodecSession / SplitFrames.

Delegates to ``scripts/smoke_profile_qwen.py`` so M1 smoke and harness stay one path.
Needs DCU + torch with float8_e5m2. For structure-only checks use
``scripts/check_harness_314.py``.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts" / "smoke_profile_qwen.py"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not SMOKE.is_file():
        raise SystemExit(f"missing smoke entry: {SMOKE}")
    sys.argv = [str(SMOKE), *argv]
    sys.path.insert(0, str(ROOT))
    runpy.run_path(str(SMOKE), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
