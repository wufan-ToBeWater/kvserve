#!/usr/bin/env python3
"""Phase-level latency budget for one P/D arm, straight from the run logs.

No hardware needed: it parses the artifacts a run already left behind, so the
same numbers can be re-derived from ``runs/report-20261203/*`` at any time.

    python -m harness.pd.analyze.phase_budget --dir runs/report-20261203/raw
    python -m harness.pd.analyze.phase_budget --dir runs/report-20261203/lc-pipeline-on --json

Reported phases (p50 unless noted):

* client      ``ttft_ms`` / ``prefill.e2e`` / ``decode.e2e``
* prefill     ``forward_duration`` (chunked forward, LC encode included on lc arm)
* decode      ``transfer_duration`` (admission wait for KV) / ``forward_duration``
* LC send     ``QWEN_KV_PIPE`` wall/pack/rdma/ack (only on the lc arm)
* GDN         ``GDN_INT4_SEND`` pack_ms / rdma_ms (only on the lc arm)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

# decode 行：bootstrap, alloc_wait, transfer, queue, forward
DECODE_STATS = re.compile(
    r"ReqTimeStats\(.*?bootstrap_room=(\d+).*?input_len=(\d+), cached_input_len=(\d+), "
    r"output_len=(\d+).*?type=decode\).*?bootstrap_duration=([\d.]+)ms, "
    r"alloc_wait_duration=([\d.]+)ms, transfer_duration=([\d.]+)ms, "
    r"queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms"
)
# prefill 行：没有 transfer_duration（bootstrap, queue, forward）
PREFILL_STATS = re.compile(
    r"ReqTimeStats\(.*?bootstrap_room=(\d+).*?input_len=(\d+), cached_input_len=(\d+), "
    r"output_len=(\d+).*?type=prefill\).*?bootstrap_duration=([\d.]+)ms, "
    r"queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms"
)
PIPE = re.compile(
    r"QWEN_KV_PIPE room=(\d+).*?pipeline=(\d+) pages=(\d+) wall_ms=([\d.]+) "
    r"pack_ms=([\d.]+) rdma_ms=([\d.]+) ack_ms=([\d.]+) ack_count=(\d+)"
)
GDN = re.compile(r"GDN_INT4_SEND .*?pack_ms=([\d.]+) rdma_ms=([\d.]+) status=(-?\d+)")


def fmt(value, scale=1.0):
    return "—" if value is None else f"{value * scale:.0f}"


def p50(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def parse_stats(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"prefill": [], "decode": []}
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        d = DECODE_STATS.search(line)
        if d:
            room, input_len, cached, out_len = (int(d.group(i)) for i in range(1, 5))
            if input_len >= 8000:  # skip the 512-token smoke
                out["decode"].append({
                    "room": room, "cached": cached, "output_len": out_len,
                    "bootstrap_ms": float(d.group(5)),
                    "alloc_wait_ms": float(d.group(6)),
                    "transfer_ms": float(d.group(7)),
                    "queue_ms": float(d.group(8)),
                    "forward_ms": float(d.group(9)),
                })
            continue
        p = PREFILL_STATS.search(line)
        if p:
            room, input_len, cached, out_len = (int(p.group(i)) for i in range(1, 5))
            if input_len >= 8000:
                out["prefill"].append({
                    "room": room, "cached": cached, "output_len": out_len,
                    "bootstrap_ms": float(p.group(5)),
                    "alloc_wait_ms": None,
                    "transfer_ms": None,
                    "queue_ms": float(p.group(6)),
                    "forward_ms": float(p.group(7)),
                })
    return out


def pipe_totals(path: Path) -> dict:
    per_room: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = PIPE.search(line)
            if not m:
                continue
            room = int(m.group(1))
            slot = per_room.setdefault(room, {"chunks": 0, "wall": 0.0, "pack": 0.0, "rdma": 0.0, "ack": 0.0})
            slot["chunks"] += 1
            slot["wall"] += float(m.group(4))
            slot["pack"] += float(m.group(5))
            slot["rdma"] += float(m.group(6))
            slot["ack"] += float(m.group(7))
    return per_room


def gdn(path: Path) -> dict:
    pack, rdma, bad = [], [], 0
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            m = GDN.search(line)
            if not m:
                continue
            pack.append(float(m.group(1)))
            rdma.append(float(m.group(2)))
            if m.group(3) != "0":
                bad += 1
    return {"n": len(pack), "pack_p50_ms": p50(pack), "rdma_p50_ms": p50(rdma), "status_nonzero": bad}


def client(path: Path) -> dict:
    rows = []
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "request" and not row.get("warmup"):
                rows.append(row)
    ttft = [r["ttft_ms"] for r in rows if "ttft_ms" in r]
    # client_qwen(ab) 有 prefill/decode 嵌套；coalesced/prefix 是扁平 schema
    pre = [r["prefill"]["meta_info"]["e2e_latency"] * 1000
           for r in rows if isinstance(r.get("prefill"), dict)]
    dec = [r["decode"]["meta_info"]["e2e_latency"] * 1000
           for r in rows if isinstance(r.get("decode"), dict)]
    return {"n": len(rows), "ttft_p50_ms": p50(ttft), "prefill_e2e_p50_ms": p50(pre),
            "decode_e2e_p50_ms": p50(dec), "_rooms": {r["room"] for r in rows}}


def bucket_stats(rows: list[dict]) -> dict:
    """Split by prefix-cache depth: round1 computes ~7.7k tokens, round2 only 64."""
    groups = {"cold(cached<16000)": [], "hot(cached>=16000)": [], "all": rows}
    for row in rows:
        groups["hot(cached>=16000)" if row["cached"] >= 16000 else "cold(cached<16000)"].append(row)
    out = {}
    for name, group in groups.items():
        if not group:
            continue
        out[name] = {
            "n": len(group),
            "forward_p50_ms": p50([s["forward_ms"] for s in group]),
            "bootstrap_p50_ms": p50([s["bootstrap_ms"] for s in group]),
            "queue_p50_ms": p50([s["queue_ms"] for s in group]),
            "transfer_p50_ms": p50([s["transfer_ms"] for s in group]),
            "alloc_wait_p50_ms": p50([s["alloc_wait_ms"] for s in group]),
        }
    return out


def budget(directory: Path) -> dict:
    jsonls = sorted(directory.glob("qwen-client-*.jsonl"))
    client_info = client(jsonls[0] if jsonls else directory / "qwen-client-ab.jsonl")
    measured = client_info.pop("_rooms", set())
    stats = parse_stats(directory / "qwen-decode.log")
    stats_p = parse_stats(directory / "qwen-prefill.log")
    if measured:  # 只用正式轮次的 room，warmup 的首次 JIT 会污染分桶
        stats = {k: [r for r in v if r["room"] in measured] for k, v in stats.items()}
        stats_p = {k: [r for r in v if r["room"] in measured] for k, v in stats_p.items()}
    pipes = pipe_totals(directory / "qwen-prefill.log")
    result = {
        "dir": str(directory),
        "client": client_info,
        "prefill_stats": bucket_stats(stats_p["prefill"]),
        "decode_stats": bucket_stats(stats["decode"]),
        "gdn": gdn(directory / "qwen-prefill.log"),
    }
    if pipes:
        result["lc_pipe"] = {
            "rooms": len(pipes),
            "chunks_p50": p50([p["chunks"] for p in pipes.values()]),
            "wall_p50_ms": p50([p["wall"] for p in pipes.values()]),
            "pack_p50_ms": p50([p["pack"] for p in pipes.values()]),
            "rdma_p50_ms": p50([p["rdma"] for p in pipes.values()]),
            "ack_p50_ms": p50([p["ack"] for p in pipes.values()]),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = budget(args.dir)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    c = result["client"]
    print("== %s  (%d 条正式请求)" % (result["dir"], c["n"]))
    print("  client    TTFT p50 %s ms | prefill.e2e %s ms | decode.e2e %s ms" % (
        fmt(c["ttft_p50_ms"]), fmt(c["prefill_e2e_p50_ms"]), fmt(c["decode_e2e_p50_ms"])))
    for kind, key in (("prefill", "prefill_stats"), ("decode ", "decode_stats")):
        for bucket, stats in result[key].items():
            if bucket == "all":
                continue
            print("  %s %-18s n=%2d forward p50 %6s ms | transfer %6s ms | bootstrap %5s ms" % (
                kind, bucket, stats["n"], fmt(stats["forward_p50_ms"]),
                fmt(stats["transfer_p50_ms"]), fmt(stats["bootstrap_p50_ms"])))
    g = result["gdn"]
    if g["n"]:
        print(f"  GDN INT4  send n={g['n']} pack p50 {g['pack_p50_ms']:.2f} ms | rdma p50 {g['rdma_p50_ms']:.2f} ms | status!=0 {g['status_nonzero']}")
    lp = result.get("lc_pipe")
    if lp:
        print(f"  LC send   rooms={lp['rooms']} chunks p50 {lp['chunks_p50']:.0f} | wall {lp['wall_p50_ms']:.0f} ms = pack {lp['pack_p50_ms']:.1f} + rdma {lp['rdma_p50_ms']:.1f} + ack {lp['ack_p50_ms']:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
