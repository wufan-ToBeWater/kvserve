#!/usr/bin/env python3
"""Collect P/D run evidence from a work directory (product / no-mount path).

Looks for client logs, prefill/decode logs, and binding markers from kvserve enable
/ MooncakeLC. Does not require Docker (unlike Release ``collect_pd.py``).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BIND_PATTERNS = (
    re.compile(r"KVSERVE_ENABLE", re.I),
    re.compile(r"KVServe LC ready", re.I),
    re.compile(r"MooncakeLC", re.I),
    re.compile(r"kvserve_runtime_bound", re.I),
    re.compile(r"mooncake overlay installed", re.I),
)


def _iter_logs(work: Path) -> list[Path]:
    names = (
        "client.log",
        "client.jsonl",
        "prefill.log",
        "decode.log",
        "worker.log",
        "sglang.log",
    )
    found = [work / n for n in names if (work / n).is_file()]
    found.extend(sorted(work.glob("*-prefill.log")))
    found.extend(sorted(work.glob("*-decode.log")))
    found.extend(sorted(work.glob("*.jsonl")))
    # de-dupe
    uniq: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        path = path.resolve()
        if path not in seen:
            seen.add(path)
            uniq.append(path)
    return uniq


def collect(work: Path) -> dict:
    work = work.resolve()
    logs = _iter_logs(work)
    hits: list[dict] = []
    for path in logs:
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in BIND_PATTERNS:
            for match in pat.finditer(text):
                line_start = text.rfind("\n", 0, match.start()) + 1
                line_end = text.find("\n", match.end())
                if line_end < 0:
                    line_end = len(text)
                hits.append(
                    {
                        "file": str(path.relative_to(work)),
                        "pattern": pat.pattern,
                        "line": text[line_start:line_end][:500],
                    }
                )
    report = {
        "work_dir": str(work),
        "log_files": [str(p.relative_to(work)) for p in logs],
        "binding_hits": hits,
        "binding_hit_count": len(hits),
    }
    out = work / "harness_collect.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["wrote"] = str(out)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.work_dir.is_dir():
        raise SystemExit(f"work-dir not found: {args.work_dir}")
    report = collect(args.work_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
