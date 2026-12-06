#!/usr/bin/env python3
"""3.1.2 smoke: formal Qwen profile injected into SplitFrames (needs DCU + torch fp8).

Uses FULL_LAYERS (not fixture 0..11). Same acceptance as D3 mixhq/fp8 paths.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _require_env():
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"needs torch: {exc}") from exc
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA/HIP device")
    if not hasattr(torch, "float8_e5m2"):
        raise SystemExit("needs torch.float8_e5m2")
    return torch


def _build_views(torch, rows, layout, pages, device, fp8):
    page_elems = layout.page * layout.width
    views = []
    levels = torch.tensor(
        [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0],
        device=device,
        dtype=torch.bfloat16,
    )
    for i, _row in enumerate(rows):
        view = torch.empty(pages, page_elems, dtype=torch.uint8, device=device)
        as_fp8 = view.view(fp8)
        pattern = levels[(torch.arange(page_elems, device=device) + i) % levels.numel()]
        for p in range(pages):
            as_fp8[p].copy_((pattern * (1 + 0.05 * p)).clamp(-2, 2).to(fp8))
        views.append(view)
    return views, page_elems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=int(os.environ.get("KVSERVE_SMOKE_GPU", "0")))
    parser.add_argument("--pages", type=int, default=4)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--format", choices=("mixhq", "fp8"), default="mixhq")
    args = parser.parse_args()

    torch = _require_env()
    from kvserve.codec.layout import torch_storage_dtype
    from kvserve.codec.pd.python.split_frames import SplitFrames, SplitOptions
    from kvserve.codec.session import CodecSession
    from kvserve.profiles.qwen import FULL_LAYERS, default_qwen38, make_layout_rows

    layout, mixhq = default_qwen38()
    rows, _ = make_layout_rows(args.pages)
    assert {r[2] for r in rows} == set(FULL_LAYERS)

    fp8 = torch_storage_dtype(layout)
    device = torch.device("cuda", args.gpu)
    views, page_elems = _build_views(torch, rows, layout, args.pages, device, fp8)
    max_pages = args.pages
    half = max_pages * layout.expected_layers * page_elems + layout.expected_layers * (
        max(1, max_pages // layout.group_pages)
    ) * layout.width * 4
    chunk = max(2 * half, 1 << 20)

    runtime = CodecSession(args.gpu, chunk)
    options = SplitOptions(
        format=args.format,
        schedule_direct=True,
        lc_writeback=False,
        current_path=False,
        d256_service="",
        packed_symbols="",
    )
    frames = SplitFrames(
        runtime,
        rows,
        views,
        args.rank,
        max_pages,
        "fp8_e5m2",
        tp_size=args.tp_size,
        page_layout=layout,
        # Pass MixHQ even for fp8 so head/profile fingerprint match Release.
        mixhq=mixhq,
        options=options,
    )

    indices = torch.arange(args.pages, device=device, dtype=torch.long)
    tokens = args.pages * layout.page
    if args.format == "mixhq":
        tokens = (tokens // layout.tokens) * layout.tokens

    original = [v.clone() for v in views]
    wire = runtime.wire
    size, compressed, extra = frames.encode(indices, tokens, False, 0, wire)
    for v in views:
        v.fill_(0)
    frames.restore(indices, size, extra, 0, wire=wire)

    if args.format == "fp8":
        for i, (ref, got) in enumerate(zip(original, views, strict=True)):
            if not torch.equal(ref.index_select(0, indices), got.index_select(0, indices)):
                raise SystemExit(f"FAIL fp8 mismatch view[{i}]")
        print(f"3.1.2 smoke OK format=fp8 wire={size} layers={FULL_LAYERS[:3]}...")
        return 0

    if not frames.pack_checked or not frames.unpack_checked:
        raise SystemExit("FAIL mixhq fused/reference checks did not run")
    print(
        f"3.1.2 smoke OK format=mixhq profile={layout.profile_label} "
        f"mixhq={mixhq.name} wire={size} pack={len(frames.pack_checked)} "
        f"unpack={len(frames.unpack_checked)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
