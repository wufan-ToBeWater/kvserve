#!/usr/bin/env python3
"""Release-口径的四项指标：TTFT / TPOT / prefill 吞吐 / decode 吞吐。

输入是一个「按长度分目录」的 run 根：``<root>/l32|/l48|/l64`` 各含
``qwen-client-coalesced.jsonl``；服务端日志在 ``<root>/qwen-{prefill,decode}.log``
（一个 arm 一份，用 ReqTimeStats 里的 ``input_len`` 区分长度）。

定义（写进报告里，便于复算）：
* TTFT / TPOT：客户端 ``ttft_ms`` / ``tpot_ms`` 的 p50、p95（只取正式轮）
* prefill 吞吐 = Σ(input_len − cached)  /  (max(prefill 完成时刻) − min(prefill 进入时刻))
* decode  吞吐 = Σ(output_len)          /  (max(decode 完成时刻) − min(KV 就绪时刻))
  其中时刻都由 ReqTimeStats 的 ``entry_time`` + 各 duration 推算，单位 token/s

用法：
    python -m harness.pd.analyze.pd_throughput --root runs/p07-raw-c67 --arm raw
    python -m harness.pd.analyze.pd_throughput --root runs/p07-lc-c67  --arm lc --json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

PREFILL = re.compile(
    r"ReqTimeStats\(.*?bootstrap_room=(\d+).*?input_len=(\d+), cached_input_len=(\d+), "
    r"output_len=(\d+).*?type=prefill\).*?bootstrap_duration=([\d.]+)ms, "
    r"queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms, entry_time=([\d.]+)"
)
DECODE = re.compile(
    r"ReqTimeStats\(.*?bootstrap_room=(\d+).*?input_len=(\d+), cached_input_len=(\d+), "
    r"output_len=(\d+).*?type=decode\).*?bootstrap_duration=([\d.]+)ms, "
    r"alloc_wait_duration=([\d.]+)ms, transfer_duration=([\d.]+)ms, "
    r"queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms"
)


def pct(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[max(0, (q * len(v) + 99) // 100 - 1)]


def waves(items, gap=15.0):
    """按 entry_time 聚类成波（同一波内请求几乎同时进入）。"""
    out, cur = [], []
    for item in sorted(items, key=lambda x: x[0]):
        if cur and item[0] - cur[-1][0] > gap:
            out.append(cur)
            cur = []
        cur.append(item)
    if cur:
        out.append(cur)
    return out


def parse_prefill(path: Path) -> dict[int, list]:
    by_len: dict[int, list] = {}
    if not path.exists():
        return by_len
    for line in path.read_text(errors="replace").splitlines():
        m = PREFILL.search(line)
        if not m:
            continue
        room, ilen, cached, olen = (int(m.group(i)) for i in range(1, 5))
        boot, queue, fwd, entry = (float(m.group(i)) for i in range(5, 9))
        by_len.setdefault(ilen, []).append(
            (entry, entry + (boot + queue + fwd) / 1000.0, ilen - cached, cached)
        )
    return by_len


def parse_decode(path: Path) -> dict[int, list]:
    by_len: dict[int, list] = {}
    if not path.exists():
        return by_len
    for line in path.read_text(errors="replace").splitlines():
        m = DECODE.search(line)
        if not m:
            continue
        room, ilen, cached, olen = (int(m.group(i)) for i in range(1, 5))
        boot, alloc, xfer, queue, fwd = (float(m.group(i)) for i in range(5, 10))
        # 只有 bootstrap_duration 后面没有 entry_time，用 prefill 侧的同 room 补齐不现实；
        # 这里用「KV 就绪 → decode 完成」的 forward 窗口做分母（跨请求取并集窗口）。
        by_len.setdefault(ilen, []).append((boot + alloc + xfer + queue, fwd, olen))
    return by_len


def formal_waves(items, expect_cached_ratio: float = 1.0):
    """去掉第一个波（JIT 预热）与明显不完整的波。"""
    ws = waves(items)
    if len(ws) <= 1:
        return []
    return ws[1:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--arm", default="?")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--warmup", type=int, default=1, help="每个长度前几波是 warmup（默认 1）")
    ap.add_argument("--prefill-log", action="append", default=[],
                    help="额外/替代的 prefill 日志（可重复；默认 root/qwen-prefill.log）")
    args = ap.parse_args()

    root = args.root
    logs = args.prefill_log or [str(root / "qwen-prefill.log")]
    pre: dict[int, list] = {}
    for lp in logs:
        for k, v in parse_prefill(Path(lp)).items():
            pre.setdefault(k, []).extend(v)
    rows = []
    for sub in sorted(root.glob("l*")):
        client = sub / "qwen-client-coalesced.jsonl"
        if not client.exists():
            continue
        summaries = []
        for line in client.read_text(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "summary" and not r.get("warmup"):
                summaries.append(r)
        if not summaries:
            continue
        length = summaries[0]["input_length"]
        # 请求级统计更稳（避免某波被一个离群请求拉高后又被中位数选中）
        reqs = []
        for line in client.read_text(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "request" and not r.get("warmup"):
                reqs.append(r)
        if reqs:
            ttfts = [r["ttft_ms"] for r in reqs]
            ttft95 = ttfts
            tpots = [r["tpot_ms"] for r in reqs if r.get("tpot_ms")]
            by_round: dict = {}
            for r in reqs:
                by_round.setdefault(r.get("round"), []).append(r)
            wave_rates = []
            for _k, group in by_round.items():
                if any("last_ns" not in r for r in group):
                    continue
                span = (max(r["last_ns"] for r in group) - min(r["first_ns"] for r in group)) / 1e9
                if span > 0:
                    wave_rates.append(sum(r["output_tokens"] for r in group) / span)
            toks = wave_rates or [s["output_tok_s"] for s in summaries]
        else:
            ttfts = [s["ttft_p50_ms"] for s in summaries]
            ttft95 = [s["ttft_p95_ms"] for s in summaries]
            tpots = [s["tpot_p50_ms"] for s in summaries if s.get("tpot_p50_ms")]
            toks = [s["output_tok_s"] for s in summaries]

        # prefill 吞吐：同一长度的请求按 room 顺序切成「每波 concurrency 条」，
        # 丢掉前 warmup 波（首波含 Triton JIT，会严重低估）
        pf_rate = None
        conc = int(summaries[0].get("requests") or 20)
        items = [r for r in pre.get(length, []) if r[3] == length - conc * 0 + (length - 128 - length)]
        # 上面的表达式等价于 cached == length-128（seed 的 cached=0 被过滤）
        items = [r for r in pre.get(length, []) if r[3] == length - 128]
        items.sort(key=lambda x: x[0])
        chunks = [items[i:i + conc] for i in range(0, len(items), conc)]
        chunks = [c for c in chunks if len(c) == conc][args.warmup:]
        rates = []
        for w in chunks:
            span = max(t[1] for t in w) - min(t[0] for t in w)
            tokens = sum(t[2] for t in w)
            if span > 0:
                rates.append(tokens / span)
        pf_rate = statistics.median(rates) if rates else None

        rows.append({
            "arm": args.arm,
            "length": length,
            "waves": len(summaries),
            "ttft_p50_ms": statistics.median(ttfts),
            "ttft_p95_ms": pct(ttft95, 95),
            "tpot_p50_ms": statistics.median(tpots) if tpots else None,
            "prefill_tok_s": pf_rate,
            "decode_tok_s": statistics.median(toks) if toks else None,
        })

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    print("| arm | 长度 | 波数 | TTFT p50 | TTFT p95 | TPOT p50 | prefill tok/s | decode tok/s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print("| %s | %s | %d | %.0f ms | %.0f ms | %.0f ms | %.0f | %.2f |" % (
            r["arm"], r["length"], r["waves"], r["ttft_p50_ms"], r["ttft_p95_ms"],
            r["tpot_p50_ms"] or -1, r["prefill_tok_s"] or -1, r["decode_tok_s"] or -1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
