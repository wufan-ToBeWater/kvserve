#!/usr/bin/env python3
"""Check the four ACK-decoupling acceptance criteria for one sample directory.

Report thresholds come from REPORT_KVSERVE_AB_20261203.md §9.2:

    ready_wait_ms p50      ~254 ms  ->  <= 10 ms
    ack_ms per request     ~4 s / 12.4 s -> <= 1 s
    prefill forward round1 ~3-5.9 s -> toward raw (~2.8 s)
    TTFT p50 round1        ~5 s / 8 s -> toward raw (~4.5 s)

Usage:
    python -m harness.pd.analyze.early_restore_check --dir runs/matrix/lc_early/s1
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

RESTORE = re.compile(r"QWEN_RESTORE_SCHEDULE room=(\d+).*?ready_wait_ms=([\d.]+) restore_ms=([\d.]+)")
PIPE = re.compile(r"QWEN_KV_PIPE room=(\d+).*?wall_ms=([\d.]+) pack_ms=([\d.]+) rdma_ms=([\d.]+) ack_ms=([\d.]+)")
PREFILL = re.compile(
    r"ReqTimeStats\(.*?bootstrap_room=(\d+).*?input_len=(\d+), cached_input_len=(\d+), "
    r"output_len=\d+.*?type=prefill\).*?bootstrap_duration=([\d.]+)ms, "
    r"queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms"
)


def p50(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    d = args.dir

    rows = [json.loads(line) for line in (d / "qwen-client-ab.jsonl").read_text().splitlines()
            if line.startswith("{")]
    reqs = {r["room"]: r for r in rows if r.get("event") == "request" and not r.get("warmup")}
    def round_of(r):
        return r.get("tag") or ("round%d" % (int(r["round"]) + 1) if "round" in r else "")

    round1 = [r for r in reqs.values() if round_of(r).startswith("round1")]
    round2 = [r for r in reqs.values() if round_of(r).startswith("round2")]

    decode = d / "qwen-decode.log"
    wait, restore = [], []
    if decode.exists():
        for line in decode.read_text(errors="replace").splitlines():
            m = RESTORE.search(line)
            if m and int(m.group(1)) in reqs:
                wait.append(float(m.group(2)))
                restore.append(float(m.group(3)))

    ack_per_room: dict[int, float] = {}
    pre = d / "qwen-prefill.log"
    if pre.exists():
        for line in pre.read_text(errors="replace").splitlines():
            m = PIPE.search(line)
            if m and int(m.group(1)) in reqs:
                ack_per_room[int(m.group(1))] = ack_per_room.get(int(m.group(1)), 0.0) + float(m.group(5))

    cold_forward = []
    if pre.exists():
        for line in pre.read_text(errors="replace").splitlines():
            m = PREFILL.search(line)
            if m and int(m.group(1)) in reqs:
                cached = int(m.group(3))
                if cached < 16000:  # round1: ~7.7k tokens really computed
                    cold_forward.append(float(m.group(6)))

    ttft_r1 = [r["ttft_ms"] for r in round1]
    ttft_r2 = [r["ttft_ms"] for r in round2]

    result = {
        "dir": str(d),
        "requests": len(reqs),
        "ready_wait_ms_p50": p50(wait),
        "ready_wait_ms_p95": (sorted(wait)[max(0, int(len(wait) * 0.95) - 1)] if wait else None),
        "restore_ms_p50": p50(restore),
        "ack_ms_per_request_p50": p50(list(ack_per_room.values())),
        "prefill_forward_cold_p50_ms": p50(cold_forward),
        "ttft_p50_round1_ms": p50(ttft_r1),
        "ttft_p50_round2_ms": p50(ttft_r2),
        "checks": {
            "ready_wait<=10ms": (p50(wait) is not None and p50(wait) <= 10),
            "ack<=1000ms": (p50(list(ack_per_room.values())) is not None
                            and p50(list(ack_per_room.values())) <= 1000),
            "prefill_forward<=3200ms": (p50(cold_forward) is not None and p50(cold_forward) <= 3200),
            "ttft_round1<=5200ms": (p50(ttft_r1) is not None and p50(ttft_r1) <= 5200),
        },
    }
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"== {d}")
        print(f"  ready_wait p50 {result['ready_wait_ms_p50']:.1f} ms | restore p50 {result['restore_ms_p50']:.2f} ms")
        print(f"  ack/request p50 {result['ack_ms_per_request_p50']:.0f} ms | prefill forward cold p50 {result['prefill_forward_cold_p50_ms']:.0f} ms")
        print(f"  TTFT p50 round1 {result['ttft_p50_round1_ms']:.0f} ms | round2 {result['ttft_p50_round2_ms']:.0f} ms")
        verdict = all(result["checks"].values())
        print(f"  判据: {result['checks']} => {'全部通过' if verdict else '未全部通过'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
