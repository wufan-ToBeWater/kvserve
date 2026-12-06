#!/usr/bin/env python3
"""P/D A/B byte + latency comparison from ``KVCOMM_RDMA`` traces.

Pairs a Prefill log (``QWEN_KV_COMM_TRACE=1``) with the client JSONL produced
by ``client_qwen.py ab`` so the two arms can be compared on the same requests:

* wire bytes by component (``kind=``) → compression ratio;
* ``ttft_ms`` p50/p95 and ``output_tok_s`` from the client summaries;
* ``rdma_active_ms`` (union of transfer intervals) as the transfer-time proxy.

Usage::

    python -m harness.pd.analyze.ab_compare \
        --prefill-log runs/ab-lc/qwen-prefill.log \
        --client-jsonl runs/ab-lc/qwen-client-ab.jsonl \
        --arm lc --out runs/ab-lc/ab.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path

PATTERN = re.compile(
    r"KVCOMM_RDMA room=(-?\d+) rank=(\d+) kind=(\S+) bytes=(\d+) paced=(\d+) "
    r"queued_ns=(\d+) service_begin_ns=(\d+) service_end_ns=(\d+) "
    r"start_ns=(\d+) end_ns=(\d+) status=(-?\d+)"
)


def union_ns(intervals) -> int:
    total = 0
    current = 0
    for start, end in sorted(intervals):
        if end > current:
            total += end - max(start, current)
            current = end
    return total


def read_rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def parse_trace(path: Path) -> list[tuple]:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = PATTERN.search(line)
        if not m:
            continue
        room, rank, kind, nbytes, paced, queued, svc_b, svc_e, start, end, rc = m.groups()
        rows.append((
            int(room), int(rank), kind, int(nbytes), int(paced), int(queued),
            int(svc_b), int(svc_e), int(start), int(end), int(rc),
        ))
    return rows


def summarize(prefill_log: Path, client_jsonl: Path, arm: str) -> dict:
    rows = read_rows(client_jsonl)
    requests = [r for r in rows if r.get("event") == "request" and not r.get("warmup")]
    summaries = [r for r in rows if r.get("event") == "summary" and not r.get("warmup")]
    trace = parse_trace(prefill_log)

    rooms = {r["room"] for r in requests}
    matched = [t for t in trace if t[0] in rooms]
    unattributed = [t for t in trace if t[0] == -1]

    kinds: collections.Counter = collections.Counter()
    per_room: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for room, rank, kind, nbytes, *_ in matched:
        kinds[kind] += nbytes
        per_room[room][kind] += nbytes

    ttft = sorted(r["ttft_ms"] for r in requests)
    tpot = sorted(r["tpot_ms"] for r in requests)

    def pct(values: list[float], q: int) -> float | None:
        if not values:
            return None
        index = max(0, (q * len(values) + 99) // 100 - 1)
        return values[index]

    rounds = []
    for s in summaries:
        rounds.append({
            "tag": s.get("tag"),
            "jct_s": s.get("jct_s"),
            "output_tok_s": s.get("output_tok_s"),
            "ttft_p50_ms": s.get("ttft_p50_ms"),
            "ttft_p95_ms": s.get("ttft_p95_ms"),
            "requests": s.get("requests"),
        })

    result = {
        "arm": arm,
        "prefill_log": str(prefill_log),
        "client_jsonl": str(client_jsonl),
        "requests": len(requests),
        "rooms": len(rooms),
        "trace_rows": len(trace),
        "matched_trace_rows": len(matched),
        "unattributed_trace_rows": len(unattributed),
        "paced_rows": sum(1 for t in matched if t[4]),
        "wire_bytes": sum(kinds.values()),
        "wire_bytes_by_kind": dict(kinds),
        "wire_bytes_per_request_mean": (
            sum(kinds.values()) / len(requests) if requests else None
        ),
        "bytes_per_room_mean": (
            statistics.mean(sum(c.values()) for c in per_room.values())
            if per_room else None
        ),
        "rdma_active_ms": union_ns([(t[8], t[9]) for t in matched]) / 1e6,
        "rdma_active_ms_per_request": (
            union_ns([(t[8], t[9]) for t in matched]) / 1e6 / len(per_room)
            if per_room else None
        ),
        "ttft_p50_ms": pct(ttft, 50),
        "ttft_p95_ms": pct(ttft, 95),
        "ttft_mean_ms": statistics.mean(ttft) if ttft else None,
        "tpot_p50_ms": pct(tpot, 50),
        "rounds": rounds,
        "output_tok_s_mean": (
            statistics.mean(r["output_tok_s"] for r in rounds
                            if r["output_tok_s"] is not None)
            if rounds else None
        ),
        "status_ok": all(t[10] == 0 for t in matched),
    }
    return result


def compare(raw: dict, lc: dict) -> dict:
    def ratio(a, b):
        if not a or not b:
            return None
        return b / a

    def delta(a, b):
        if a in (None, 0) or b is None:
            return None
        return (b - a) / a

    return {
        "wire_bytes": {"raw": raw["wire_bytes"], "lc": lc["wire_bytes"],
                       "compression_ratio": ratio(lc["wire_bytes"], raw["wire_bytes"])},
        "rdma_active_ms_per_request": {
            "raw": raw["rdma_active_ms_per_request"],
            "lc": lc["rdma_active_ms_per_request"],
            "ratio": ratio(raw["rdma_active_ms_per_request"],
                           lc["rdma_active_ms_per_request"]),
        },
        "ttft_p50_ms": {"raw": raw["ttft_p50_ms"], "lc": lc["ttft_p50_ms"],
                        "change": delta(raw["ttft_p50_ms"], lc["ttft_p50_ms"])},
        "ttft_p95_ms": {"raw": raw["ttft_p95_ms"], "lc": lc["ttft_p95_ms"],
                        "change": delta(raw["ttft_p95_ms"], lc["ttft_p95_ms"])},
        "output_tok_s": {"raw": raw["output_tok_s_mean"],
                         "lc": lc["output_tok_s_mean"],
                         "change": delta(raw["output_tok_s_mean"],
                                         lc["output_tok_s_mean"])},
        "by_kind": {"raw": raw["wire_bytes_by_kind"],
                    "lc": lc["wire_bytes_by_kind"]},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill-log", type=Path, required=True)
    parser.add_argument("--client-jsonl", type=Path, required=True)
    parser.add_argument("--arm", choices=("raw", "lc"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare-with", type=Path,
                        help="previous arm JSON to diff against")
    args = parser.parse_args()

    result = summarize(args.prefill_log, args.client_jsonl, args.arm)
    payload: dict = {"single": result}
    if args.compare_with:
        previous = json.loads(args.compare_with.read_text())
        other = previous.get("single", previous)
        raw, lc = (other, result) if result["arm"] == "lc" else (result, other)
        payload["compare"] = compare(raw, lc)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
