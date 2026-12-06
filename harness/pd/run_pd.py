#!/usr/bin/env python3
"""Build a P/D harness plan (scene=pd, arm=raw|lc) for no-mount packaging runs."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.common.runtime import default_config_path, write_json  # noqa: E402


def build_plan(args: argparse.Namespace) -> dict:
    arm = args.arm
    profile = args.profile
    if arm == "raw" and profile in ("auto", "mixhq-qsa-pipeline", "mixhq-direct"):
        # Align with Release launch_worker raw profile naming when left on auto.
        if args.profile == "auto":
            profile = "fp8-qsa-raw"
    elif arm == "lc" and profile == "auto":
        profile = "mixhq-qsa-pipeline"

    config = Path(args.config).resolve() if args.config else default_config_path(
        "raw_disabled.json" if arm == "raw" else "split_mixhq.json"
    )
    return {
        "scene": "pd",
        "arm": arm,
        "profile": profile,
        "kvserve_enable": True,
        "sglang_kvserve_config": str(config),
        "overlays": "on" if args.overlays else "off",
        "mount": False,
        "requests": args.requests,
        "rounds": args.rounds,
        "length": args.length,
        "output": args.output,
        "note": "Import kvserve.sglang before sglang; do not FILE_MAP bind-mount.",
    }


def apply_env(plan: dict) -> None:
    os.environ["KVSERVE_ENABLE"] = "1"
    os.environ["KVSERVE_ARM"] = plan["arm"]
    os.environ["KVSERVE_PROFILE"] = plan["profile"]
    os.environ["SGLANG_KVSERVE_CONFIG"] = plan["sglang_kvserve_config"]
    if plan["overlays"] == "on":
        os.environ["KVSERVE_OVERLAYS"] = "1"
    else:
        os.environ.pop("KVSERVE_OVERLAYS", None)
    # Same Release LC/raw defaults as enable() (QWEN_PD_LC / INT4 / pipeline / …).
    from kvserve.sglang.enable import apply_arm_runtime_env

    apply_arm_runtime_env(plan["arm"], plan["profile"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("raw", "lc"), default="lc")
    parser.add_argument("--profile", default="auto")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("."))
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--output", type=int, default=64)
    parser.add_argument("--overlays", action="store_true", help="Declare overlays=on (not default M2)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-env", action="store_true", help="Write env into current process")
    args = parser.parse_args()

    plan = build_plan(args)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.work_dir / "harness_plan.json"
    write_json(plan_path, plan)
    if args.apply_env:
        apply_env(plan)
    print(json.dumps({"plan_path": str(plan_path), "plan": plan}, indent=2))
    if args.dry_run:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
