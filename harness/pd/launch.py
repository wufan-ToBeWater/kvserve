#!/usr/bin/env python3
"""No-mount P/D launcher helper: export env and optionally exec a command.

Always prefers ``import kvserve.sglang`` before any ``sglang`` import in the child.
Does **not** bind-mount lc-overlay / mooncake-package (docs/14 / docs/13).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.common.runtime import default_config_path  # noqa: E402
from harness.pd.run_pd import apply_env, build_plan  # noqa: E402


PRELUDE = (
    "import kvserve.sglang; "
    "from kvserve.sglang import status; "
    "print('KVSERVE', status()); "
)


def build_environ(args: argparse.Namespace) -> dict[str, str]:
    ns = argparse.Namespace(
        arm=args.arm,
        profile=args.profile,
        config=args.config,
        overlays=args.overlays,
        requests=1,
        rounds=1,
        length=2048,
        output=64,
    )
    plan = build_plan(ns)
    apply_env(plan)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in [str(ROOT), env.get("PYTHONPATH", "")] if p
    )
    env["KVSERVE_HARNESS_MOUNT"] = "0"
    return env, plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("raw", "lc"), default=os.environ.get("KVSERVE_ARM", "lc"))
    parser.add_argument("--profile", default=os.environ.get("KVSERVE_PROFILE", "auto"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--overlays", action="store_true")
    parser.add_argument("--print-env", action="store_true")
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Optional command after -- (exec'd with enable env)",
    )
    args = parser.parse_args()
    if args.config is None:
        args.config = default_config_path(
            "raw_disabled.json" if args.arm == "raw" else "split_mixhq.json"
        )

    env, plan = build_environ(args)
    if args.print_env:
        interesting = (
            "SGLANG_KVSERVE_CONFIG",
            "PYTHONPATH",
            "QWEN_PD_LC",
            "QWEN_PD_INT4_GDN",
            "QWEN_PD_LC_PIPELINE",
            "QWEN_PD_SPLIT",
            "QWEN_PD_CALIBRATE",
            "QWEN_PD_LC_TRACE",
            "KVSERVE_LC_TRACE",
            "QWEN_PD_LC_WRITEBACK",
            "QWEN_PD_CURRENT_PATH",
            "QWEN_PD_SCHEDULE",
            "QWEN_PD_D256_SERVICE",
            "QWEN_D256_PAGE_BASE",
            "QWEN_BENCH_QSA_DEDUP",
        )
        for key in sorted(
            k
            for k in env
            if k.startswith("KVSERVE") or k in interesting
        ):
            print(f"{key}={env[key]}")
        print(f"# plan={plan}")
        return 0

    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("No command given; use --print-env or pass a command after --", file=sys.stderr)
        print("Example:", file=sys.stderr)
        print(
            "  ./harness/pd/launch_worker.sh --arm lc -- "
            "python -c \"import kvserve.sglang; print('ok')\"",
            file=sys.stderr,
        )
        return 0

    # Ensure child sees product on path and enable runs before user code when using python -c
    if cmd[0] == "python" or cmd[0].endswith("python3"):
        if len(cmd) >= 3 and cmd[1] == "-c":
            cmd = [cmd[0], "-c", PRELUDE + cmd[2], *cmd[3:]]
    os.execvpe(cmd[0], cmd, env)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
