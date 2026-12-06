#!/usr/bin/env python3
"""Qualify a P/D harness run: arm, enable markers, optional request success.

Product-oriented (no Docker cgroup). Release ``benchmarks/common/qualify.py`` remains
the heavy formal checker for mount-era runs; this gate is for no-mount packaging.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from harness.common.runtime import env_arm, read_json, write_json  # noqa: E402


def _load_plan(work: Path) -> dict:
    for name in ("PLAN.json", "harness_plan.json", "plan.json"):
        path = work / name
        if path.is_file():
            return read_json(path)
    return {
        "scene": "pd",
        "arm": env_arm(),
        "profile": os.environ.get("KVSERVE_PROFILE", "auto"),
    }


def qualify(work: Path, *, arm: str | None = None) -> dict:
    work = work.resolve()
    plan = _load_plan(work)
    expected_arm = (arm or plan.get("arm") or env_arm()).lower()
    if expected_arm in ("fp8", "off", "0"):
        expected_arm = "raw"
    if expected_arm in ("lossy", "mixhq", "1", "on"):
        expected_arm = "lc"

    checks: dict[str, dict] = {}
    errors: list[str] = []

    def check(key: str, ok: bool, detail=None) -> None:
        checks[key] = {"passed": bool(ok), "detail": detail}
        if not ok:
            errors.append(key)

    check("scene_pd", plan.get("scene", "pd") == "pd", plan.get("scene"))
    check("arm_raw_or_lc", expected_arm in ("raw", "lc"), expected_arm)

    collect_path = work / "harness_collect.json"
    if collect_path.is_file():
        collected = read_json(collect_path)
    else:
        from harness.common.collect import collect

        collected = collect(work)

    hits = collected.get("binding_hits") or []
    if expected_arm == "lc":
        check(
            "lc_binding_evidence",
            bool(hits),
            f"hits={collected.get('binding_hit_count', 0)}",
        )
    else:
        # raw: binding optional; still record whether compression markers appeared
        check(
            "raw_arm_selected",
            expected_arm == "raw",
            {"binding_hits": len(hits)},
        )

    # Optional client success: JSONL request events without error
    client_candidates = [
        work / "client.log",
        work / "client.jsonl",
        *sorted(work.glob("*.jsonl")),
    ]
    requests = []
    for path in client_candidates:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "request" and not row.get("warmup"):
                requests.append(row)
        if requests:
            break

    if requests:
        failed = [r for r in requests if r.get("error") or r.get("status") == "error"]
        check("client_requests_ok", not failed, {"n": len(requests), "failed": len(failed)})
    else:
        checks["client_requests_ok"] = {
            "passed": True,
            "detail": "skipped (no client JSONL yet)",
        }

    # overlays warning: if work dir notes overlays=on, flag for report discipline
    overlays_on = (
        os.environ.get("KVSERVE_OVERLAYS", "").strip().lower() in ("1", "true", "yes", "on")
        or (work / "overlays.on").exists()
    )
    checks["overlays_declared"] = {
        "passed": True,
        "detail": "overlays=on" if overlays_on else "overlays=off (default M2 path)",
    }

    result = {
        "work_dir": str(work),
        "plan": plan,
        "expected_arm": expected_arm,
        "checks": checks,
        "errors": errors,
        "passed": not errors,
        "overlays": "on" if overlays_on else "off",
    }
    write_json(work / "harness_qualify.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("raw", "lc"), default=None)
    args = parser.parse_args()
    if not args.work_dir.is_dir():
        raise SystemExit(f"work-dir not found: {args.work_dir}")
    result = qualify(args.work_dir, arm=args.arm)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
