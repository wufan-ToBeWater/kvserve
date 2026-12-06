#!/usr/bin/env python3
"""D3 fixture page-level encode→restore smoke (needs DCU + HIP torch fp8 + DTK).

Uses codec fixtures only — not the real Qwen MixHQ profile (3.1.2).

Checks:
  --format fp8   : lossless exact page roundtrip (LC only).
  --format mixhq : encode+restore must succeed; SplitFrames' built-in fused vs
                   reference pack/restore checks run on first use (lossy MixHQ
                   is *not* bit-identical to the original pages).

Example:
  python scripts/smoke_d3_fixture.py --gpu 0
  python scripts/smoke_d3_fixture.py --gpu 0 --format fp8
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
        raise SystemExit(f"D3 needs torch: {exc}") from exc
    if not torch.cuda.is_available():
        raise SystemExit("D3 needs a CUDA/HIP device (torch.cuda.is_available() is False)")
    if not hasattr(torch, "float8_e5m2"):
        raise SystemExit("D3 needs torch.float8_e5m2")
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
    parser.add_argument("--pages", type=int, default=4, help="pages per layer view")
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--format", choices=("mixhq", "fp8"), default="mixhq")
    args = parser.parse_args()

    torch = _require_env()
    from kvserve.codec.fixtures import fixture_layout, fixture_layout_rows, fixture_mixhq
    from kvserve.codec.layout import torch_storage_dtype
    from kvserve.codec.pd.python.split_frames import SplitFrames, SplitOptions
    from kvserve.codec.session import CodecSession

    layout = fixture_layout()
    mixhq = fixture_mixhq() if args.format == "mixhq" else None
    rows, _ = fixture_layout_rows(args.pages)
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
        mixhq=mixhq,
        options=options,
    )

    indices = torch.arange(args.pages, device=device, dtype=torch.long)
    tokens = args.pages * layout.page
    if args.format == "mixhq":
        tokens = (tokens // layout.tokens) * layout.tokens
        if tokens <= 0:
            tokens = layout.tokens
            indices = indices[: layout.group_pages]

    original = [v.clone() for v in views]
    wire = runtime.wire
    size, compressed, extra = frames.encode(indices, tokens, False, 0, wire)
    for v in views:
        v.fill_(0)
    frames.restore(indices, size, extra, 0, wire=wire)

    if args.format == "fp8":
        for i, (ref, got) in enumerate(zip(original, views, strict=True)):
            if not torch.equal(ref.index_select(0, indices), got.index_select(0, indices)):
                raise SystemExit(f"D3 FAIL fp8 exact mismatch view[{i}]")
        print(
            f"D3 OK format=fp8 gpu={args.gpu} pages={indices.numel()} "
            f"tokens={tokens} wire={size} compressed={compressed}"
        )
        return 0

    # mixhq: success + internal fused/reference checks during first pack/unpack.
    if not frames.pack_checked:
        raise SystemExit("D3 FAIL mixhq: fused pack was not verified against reference")
    if not frames.unpack_checked:
        raise SystemExit("D3 FAIL mixhq: fused restore was not verified against reference")
    print(
        f"D3 OK format=mixhq gpu={args.gpu} pages={indices.numel()} tokens={tokens} "
        f"wire={size} compressed={compressed} pack_checked={len(frames.pack_checked)} "
        f"unpack_checked={len(frames.unpack_checked)} dtype={layout.storage_dtype} "
        f"mixhq={mixhq.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
