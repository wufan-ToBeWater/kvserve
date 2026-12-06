#!/usr/bin/env python3
"""Apply optional Qwen forward overlays into a SGLang tree **without bind mounts**.

The tree mirrors Release ``sglang/overlays/pd/*`` (see ``MANIFEST.json``). Only the
drop-in overlays have a fixed destination; tuning/profiling sweeps do not.

Examples::

    # integrity of the copied tree (no target needed)
    python overlays/qwen/apply.py --verify-manifest

    # show what a slot would overwrite
    python overlays/qwen/apply.py --sglang-root /path/to/sglang/srt --slot hc --print-plan

    # copy (optional .orig backups)
    python overlays/qwen/apply.py --sglang-root /path/to/sglang/srt --slot hc \\
        --slot qsa-sparse --apply --backup

``--sglang-root`` is the ``sglang/srt`` package directory; ``--aiter-root`` is the
``aiter`` directory (defaults to ``<site-packages>/aiter`` next to the SGLang tree).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# slot -> [(overlay relative path, destination relative to sglang/srt)]
SLOTS: dict[str, list[tuple[str, str]]] = {
    "hc": [
        ("hc/qwen4_exp.py", "models/qwen4_exp.py"),
        ("hc/hyperconnection.py", "layers/hyperconnection.py"),
        ("hc/parallel_state.py", "distributed/parallel_state.py"),
        ("hc/hc_packed.py", "layers/hc_packed.py"),
        ("hc/hc_folded.py", "layers/hc_folded.py"),
        ("hc/hc_adjacent.py", "layers/hc_adjacent.py"),
        ("hc/hc_recompute.py", "layers/hc_recompute.py"),
    ],
    "hc-trace": [
        ("hc/tokenizer_manager_trace.py", "managers/tokenizer_manager.py"),
        ("hc/schedule_batch_trace.py", "managers/schedule_batch.py"),
    ],
    "qsa-index-audit": [
        ("qsa-index-audit/qsa_indexer.py", "layers/attention/qsa/qsa_indexer.py"),
    ],
    "qsa-sparse": [
        ("qsa/sparse_attn.py", "layers/attention/qsa/sparse_attn.py"),
    ],
    "qsa-sparse-selected": [
        ("qsa/sparse_attn_selected.py", "layers/attention/qsa/sparse_attn.py"),
    ],
    "qsa-sparse-gfx936": [
        ("qsa/sparse_attn_gfx936.py", "layers/attention/qsa/sparse_attn.py"),
    ],
    "gdn-fla": [
        ("gdn/chunk_fwd.py", "kernels/ops/attention/fla/chunk_fwd.py"),
        ("gdn/chunk_delta_h.py", "kernels/ops/attention/fla/chunk_delta_h.py"),
        ("gdn/gdn_kkt_filled.py", "kernels/ops/attention/fla/gdn_kkt_filled.py"),
        ("gdn/gdn_kkt_grouped.py", "kernels/ops/attention/fla/gdn_kkt_grouped.py"),
    ],
    "gdn-profiling": [
        ("profiling/gdn_backend.py", "layers/attention/linear/gdn_backend.py"),
        ("profiling/gdn_triton.py", "layers/attention/linear/kernels/gdn_triton.py"),
    ],
    "moe-decode": [("moe/aiter/fused_moe_c_decode.py", "@aiter/fused_moe_c.py")],
    "moe-combined": [("moe/aiter/fused_moe_c_combined.py", "@aiter/fused_moe_c.py")],
    "moe-combined-silu": [("moe/aiter/fused_moe_c_combined_silu.py", "@aiter/fused_moe_c.py")],
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest() -> int:
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = 0
    for row in manifest["files"]:
        path = ROOT / row["target"]
        if not path.is_file():
            print(f"MISSING {row['target']}", file=sys.stderr)
            bad += 1
        elif _sha(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            print(f"CHANGED {row['target']}", file=sys.stderr)
            bad += 1
    print(f"manifest: {len(manifest['files'])} files, {bad} problems")
    return 1 if bad else 0


def _resolve(rel: str, sglang_root: Path, aiter_root: Path) -> Path:
    if rel.startswith("@aiter/"):
        return aiter_root / rel.removeprefix("@aiter/")
    return sglang_root / rel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sglang-root", type=Path, help="path to sglang/srt")
    parser.add_argument("--aiter-root", type=Path, help="path to the aiter package")
    parser.add_argument("--slot", action="append", default=[], choices=sorted(SLOTS))
    parser.add_argument("--apply", action="store_true", help="copy (default: plan only)")
    parser.add_argument("--backup", action="store_true", help="keep <dest>.orig before overwrite")
    parser.add_argument("--print-plan", action="store_true", help="print the plan and exit")
    parser.add_argument("--verify-manifest", action="store_true", help="check MANIFEST hashes")
    parser.add_argument("--list-slots", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_manifest:
        return verify_manifest()
    if args.list_slots:
        for name, entries in SLOTS.items():
            print(f"{name:22s} {len(entries)} file(s)")
        return 0

    if not args.sglang_root:
        parser.error("--sglang-root is required (or use --verify-manifest / --list-slots)")
    sglang_root = args.sglang_root.resolve()
    aiter_root = (
        args.aiter_root.resolve()
        if args.aiter_root
        else (sglang_root.parent.parent / "aiter").resolve()
    )
    slots = args.slot or ["hc"]
    plan: list[tuple[Path, Path]] = []
    for slot in slots:
        for source_rel, dest_rel in SLOTS[slot]:
            source = ROOT / source_rel
            dest = _resolve(dest_rel, sglang_root, aiter_root)
            if not source.is_file():
                parser.error(f"missing overlay source: {source}")
            plan.append((source, dest))

    for source, dest in plan:
        state = "OVERWRITE" if dest.exists() else "new"
        print(f"{state:9s} {source.relative_to(ROOT)} -> {dest}")
    if args.print_plan or not args.apply:
        output = {slot: len(SLOTS[slot]) for slot in slots}
        print(f"plan: {output} (dry run; pass --apply to copy)", file=sys.stderr)
        return 0

    for source, dest in plan:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and args.backup:
            shutil.copy2(dest, dest.with_suffix(dest.suffix + ".orig"))
        shutil.copy2(source, dest)
    print(f"applied {len(plan)} file(s); report overlays=on in results", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
