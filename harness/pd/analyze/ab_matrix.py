#!/usr/bin/env python3
"""Aggregate N interleaved samples per arm into a min/median/max table.

Input is the directory layout produced by ``runs/exp-matrix.sh``::

    runs/matrix/<arm>/s<k>/qwen-client-ab.jsonl
    runs/matrix/<arm>/s<k>/qwen-prefill.log
    runs/matrix/<arm>/s<k>/ab.json          # optional, recomputed if absent

Each sample is summarised with ``harness.pd.analyze.ab_compare.summarize`` so the
numbers are byte-identical to the single-run report.  Output: ``summary.json`` +
a markdown table on stdout.

Usage::

    python -m harness.pd.analyze.ab_matrix --root runs/matrix --out runs/matrix/summary.json
    python -m harness.pd.analyze.ab_matrix --root runs/matrix --arms raw,lc49
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from harness.pd.analyze.ab_compare import summarize

SHARED_KINDS = {"qwen_ple", "qwen_qsa_ring", "qwen_qsa_pages"}

METRICS = (
    ("wire_bytes", "wire B", 1.0),
    ("wire_gib", "wire GiB", 1.0),
    ("payload_gib", "payload GiB", 1.0),
    ("ttft_p50_ms", "TTFT p50", 1.0),
    ("ttft_p95_ms", "TTFT p95", 1.0),
    ("tpot_p50_ms", "TPOT p50", 1.0),
    ("output_tok_s_mean", "tok/s", 1.0),
    ("rdma_active_ms_per_request", "RDMA/req ms", 1.0),
)


def arm_samples(arm_dir: Path) -> list[dict]:
    samples = []
    for sample in sorted(arm_dir.glob("s*")):
        client = sample / "qwen-client-ab.jsonl"
        prefill = sample / "qwen-prefill.log"
        if not client.exists() or not prefill.exists():
            continue
        if client.stat().st_size == 0:
            continue
        cached = sample / "ab.json"
        if cached.exists():
            row = json.loads(cached.read_text())["single"]
        else:
            row = summarize(prefill, client, arm_dir.name)
            cached.write_text(json.dumps({"single": row}, indent=2, ensure_ascii=False))
        # Payload = everything the compression actually touches.  The QSA/PLE
        # kinds are identical in both arms (not LC-compressed), so they are
        # excluded from the compression ratio.
        kinds = row.get("wire_bytes_by_kind", {})
        shared = sum(v for k, v in kinds.items() if k in SHARED_KINDS)
        row["payload_bytes"] = row.get("wire_bytes", 0) - shared
        row["payload_gib"] = row["payload_bytes"] / 2**30
        row["wire_gib"] = row.get("wire_bytes", 0) / 2**30
        row["sample"] = sample.name
        samples.append(row)
    return samples


def agg(values: list[float]) -> dict:
    clean = [v for v in values if isinstance(v, (int, float))]
    if not clean:
        return {}
    return {
        "n": len(clean),
        "min": min(clean),
        "median": statistics.median(clean),
        "max": max(clean),
        "stdev": statistics.stdev(clean) if len(clean) > 1 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/matrix"))
    parser.add_argument("--arms", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    arms = [a for a in args.arms.split(",") if a] or [
        d.name for d in sorted(args.root.iterdir()) if d.is_dir()
    ]
    report: dict = {"root": str(args.root), "arms": {}}
    for arm in arms:
        samples = arm_samples(args.root / arm)
        if not samples:
            continue
        entry = {"samples": len(samples), "metrics": {}, "per_sample": samples}
        entry["wire_bytes_by_kind"] = samples[0].get("wire_bytes_by_kind", {})
        for key, _label, _scale in METRICS:
            values = [s.get(key) for s in samples]
            entry["metrics"][key] = agg(values)
        report["arms"][arm] = entry

    # Pairwise payload compression vs the ``raw`` arm when present.
    raw = report["arms"].get("raw")
    if raw:
        raw_payload = raw["metrics"]["payload_gib"]["median"]
        for arm, entry in report["arms"].items():
            if arm == "raw" or not entry["metrics"].get("payload_gib"):
                continue
            payload = entry["metrics"]["payload_gib"]["median"]
            entry["payload_ratio_vs_raw"] = raw_payload / payload if payload else None
        for key in ("ttft_p50_ms", "ttft_p95_ms", "output_tok_s_mean"):
            base = raw["metrics"].get(key, {}).get("median")
            if not base:
                continue
            for arm, entry in report["arms"].items():
                if arm == "raw":
                    continue
                value = entry["metrics"].get(key, {}).get("median")
                if value is not None:
                    entry.setdefault("change_vs_raw", {})[key] = (value - base) / base

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    header = "| arm | " + " | ".join(label for _k, label, _s in METRICS) + " |"
    print(header)
    print("|" + "---|" * (len(METRICS) + 1))
    for arm, entry in report["arms"].items():
        cells = []
        for key, _label, scale in METRICS:
            stats = entry["metrics"].get(key) or {}
            if not stats:
                cells.append("—")
                continue
            cells.append(f"{stats['median']*scale:.3g} [{stats['min']*scale:.3g}, {stats['max']*scale:.3g}]")
        print(f"| {arm} | " + " | ".join(cells) + " |")
    for arm, entry in report["arms"].items():
        if "payload_ratio_vs_raw" in entry:
            change = entry.get("change_vs_raw", {})
            print(
                f"- **{arm}**: payload {entry['payload_ratio_vs_raw']:.3f}× vs raw; "
                f"TTFT p50 {change.get('ttft_p50_ms', 0)*100:+.1f}%, "
                f"p95 {change.get('ttft_p95_ms', 0)*100:+.1f}%, "
                f"tok/s {change.get('output_tok_s_mean', 0)*100:+.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
