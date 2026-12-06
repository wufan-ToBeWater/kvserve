#!/usr/bin/env python3
"""Formal P/D codec verify: formal Qwen profile + in-tree codec (no ``/capture``).

Ported from Release ``benchmarks/pd/verify_fp8_codec.py`` onto the product codec:

* frames / writeback built with ``kvserve.codec`` + ``kvserve.profiles.qwen``
  (authoritative ``FULL_LAYERS``, not the 3.1.1 fixture ``0..11``);
* report encode/decode p50/p95, GB/s, compression ratio, room invariance and
  bad-header rejection;
* optional ``--fixture`` (Release-style ``{"k","v","meta"}`` tensor file) and
  ``--baseline`` byte-identical comparison.

Needs DCU + torch with ``float8_e5m2``. Structure-only checks live in
``scripts/check_codec_import.py`` / ``scripts/check_profiles_312.py``.

Examples::

    python -m harness.codec.verify_codec --format fp8 --iterations 60
    python -m harness.codec.verify_codec --format mixhq --json-out runs/codec.json
    python -m harness.codec.verify_codec --fixture pages.pt --baseline prev.json
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import statistics
import sys
import time
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PARTS = ("k", "v")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _require_runtime():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - DCU only
        raise SystemExit(f"needs torch: {exc}") from exc
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA/HIP device")
    if not hasattr(torch, "float8_e5m2"):
        raise SystemExit("needs torch.float8_e5m2")
    return torch


def _digest(tensor) -> str:
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def measure(enc, dec, repeats: int, raw_bytes: int) -> dict:
    samples = ([], [], [])
    wire_bytes = 0
    for _ in range(repeats):
        start = time.perf_counter_ns()
        wire_bytes = enc()
        midpoint = time.perf_counter_ns()
        dec()
        end = time.perf_counter_ns()
        for buf, value in zip(samples, (midpoint - start, end - midpoint, end - start)):
            buf.append(value / 1000)
    stats = {}
    for key, sample in zip(("encode", "decode", "roundtrip"), samples):
        center = statistics.median(sample)
        stats[key] = {
            "p50_us": center,
            "GB_s": raw_bytes / center / 1000,
            "p95_us": sorted(sample)[max(0, int(0.95 * len(sample)) - 1)],
        }
    return {
        "stats": stats,
        "raw_bytes": raw_bytes,
        "wire_bytes": wire_bytes,
        "compression_ratio": raw_bytes / wire_bytes if wire_bytes else 0.0,
        "repeats": repeats,
    }


def _synth_views(torch, rows, layout, pages: int, device, fp8):
    """Deterministic E5M2 pages in every layout row (no captured input needed)."""
    page_elems = layout.page * layout.width
    levels = torch.tensor(
        [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0],
        device=device,
        dtype=torch.bfloat16,
    )
    views = []
    for index, _row in enumerate(rows):
        view = torch.empty(pages, page_elems, dtype=torch.uint8, device=device)
        as_fp8 = view.view(fp8)
        pattern = levels[(torch.arange(page_elems, device=device) + index) % levels.numel()]
        for page in range(pages):
            as_fp8[page].copy_((pattern * (1 + 0.05 * page)).clamp(-2, 2).to(fp8))
        views.append(view)
    return views


def _fixture_views(torch, fixture, rows, layout, device, fp8):
    meta = fixture["meta"]
    layers = [int(layer) for layer in meta["layers"]]
    if sorted(layers) != sorted({row[2] for row in rows}):
        raise SystemExit("fixture layers do not match the formal Qwen FULL_LAYERS profile")
    stored = {}
    for part in PARTS:
        value = fixture[part].to(device)
        order = layout.order_for_shape(
            (1, layout.width) if part == "k" else (1, layout.width, layout.page)
        )
        if order == "channel":
            value = value.transpose(-1, -2)
        stored[part] = (
            value.contiguous().view(torch.uint8).flatten(2)
        )
    views = []
    for (_tag, part, layer, _dtype, _shape, _page_bytes) in rows:
        index = layers.index(int(layer))
        views.append(stored[part][index])
    pages = int(meta["pages"])
    for part, value in stored.items():
        if value.shape[0] != pages:
            raise SystemExit(f"fixture {part} page count {value.shape[0]} != meta {pages}")
    return views, pages


def _make_frames(torch, rows, views, rank, pages, fmt, tp_size, layout, mixhq,
                 *, gpu=0, lc_writeback=False, current_path=False, d256_service=""):
    from kvserve.codec.pd.python.split_frames import SplitFrames, SplitOptions
    from kvserve.codec.session import CodecSession

    page_elems = layout.page * layout.width
    half = pages * layout.expected_layers * page_elems + layout.expected_layers * (
        max(1, pages // layout.group_pages)
    ) * layout.width * 4
    chunk = max(2 * half, 1 << 20)

    def build(parts):
        runtime = CodecSession(gpu, chunk)
        runtime.mask = None
        return runtime, SplitFrames(
            runtime,
            rows,
            parts,
            rank,
            pages,
            "fp8_e5m2",
            tp_size=tp_size,
            page_layout=layout,
            mixhq=mixhq,
            options=SplitOptions(
                format=fmt,
                schedule_direct=True,
                lc_writeback=lc_writeback,
                current_path=current_path,
                d256_service=d256_service,
                packed_symbols="",
            ),
        )

    source, encoder = build(views)
    destination = [
        torch.full_like(view, 17) for view in views
    ]
    target, decoder = build(destination)
    return source, encoder, target, decoder, destination


def pd_case(torch, rows, views, pages, rank, repeats, fmt, tp_size, layout, mixhq,
            *, gpu=0, lc_writeback=False, current_path=False, d256_service=""):
    source, encoder, target, decoder, destination = _make_frames(
        torch, rows, views, rank, pages, fmt, tp_size, layout, mixhq,
        gpu=gpu, lc_writeback=lc_writeback, current_path=current_path,
        d256_service=d256_service,
    )
    count = encoder.count
    raw_bytes = 2 * pages * count * layout.page * layout.width

    if encoder.fused is not None:
        d256 = getattr(encoder.fused, "d256", None)
        verifier = (
            getattr(d256.restore_lib, "qwen_e5m2_selfcheck", None) if d256 is not None else None
        )
        if verifier is not None:
            verifier.argtypes = [ctypes.c_void_p] * 3
            verifier.restype = ctypes.c_int
            errors = torch.zeros((), dtype=torch.int32, device=encoder.runtime.device)
            assert verifier(
                encoder.fused.bf16_fp8.data_ptr(),
                errors.data_ptr(),
                torch.cuda.current_stream().cuda_stream,
            ) == 0
            if errors.item():
                raise AssertionError(("BF16 lookup conversion mismatch", errors.item()))

    indices = torch.randperm(pages, generator=torch.Generator().manual_seed(5)).to(
        encoder.runtime.device
    )
    state = {}

    def enc(room=382, actual=indices, tokens=pages * layout.page):
        with torch.cuda.stream(source.stream):
            state["out"] = encoder.encode(actual, tokens, False, room, source.wire)
        source.stream.synchronize()
        return state["out"][0]

    def dec(room=382, actual=indices):
        with torch.cuda.stream(target.stream):
            decoder.restore(actual, state["out"][0], state["out"][2], room, wire=source.wire)
        target.stream.synchronize()

    # untouched pages must survive a partial restore
    partial = indices[:3]
    enc(actual=partial, tokens=len(partial) * layout.page)
    dec(actual=partial)
    untouched = indices[3:]
    for view in destination:
        if untouched.numel() and not torch.all(view[:, untouched] == 17).item():
            raise AssertionError("restore touched pages outside the index list")

    enc()
    dec()
    for _ in range(8):
        enc()
        dec()

    stats = measure(enc, dec, repeats, raw_bytes)
    result = {}
    frame0 = source.wire

    direct_mode = bool(
        decoder.fused is not None
        and getattr(decoder, "_d256_mode", "") in ("on", "ab")
        and decoder.lc_writeback
    )
    native = (
        getattr(decoder.fused, "restore_lc_frame", None) if direct_mode else None
    )
    calls = 0
    if native is not None:
        def wrapped(*args):
            nonlocal calls
            calls += 1
            return native(*args)

        decoder.fused.restore_lc_frame = wrapped

    frame1 = torch.empty_like(frame0)
    for case, (count_pages, trim) in enumerate(
        ((16, 0), (35, 0), (44, 0), (24, 0), (43, 0), (36, 0), (16, 0),
         (39, 0), (44, 13), (35, 17), (44, 0), (36, 0))
    ):
        tokens = count_pages * layout.page - trim
        start = calls
        actual = torch.randperm(pages, generator=torch.Generator().manual_seed(53 + case)).to(
            encoder.runtime.device
        )[:count_pages].contiguous()
        source.wire = (frame0, frame1)[case % 2]
        target.stream.wait_stream(torch.cuda.current_stream())
        source.stream.wait_stream(torch.cuda.current_stream())
        for _ in range(3):
            enc(actual=actual, tokens=tokens)
            dec(actual=actual)
        used = state["out"][0]
        result[str(case)] = {
            "pages": count_pages,
            "tokens": tokens,
            "raw": 2 * count_pages * count * layout.page * layout.width,
            "wire": used,
            "hashes": {
                "frame": _digest(source.wire[:used]),
                **{part: _digest(t) for part, t in zip(PARTS, destination)},
            },
            "direct_calls": calls - start,
        }
        if native is not None:
            expect_direct = count_pages % 4 == 0 and not trim
            assert (calls - start) > 0 if expect_direct else (calls - start) == 0, (
                case,
                count_pages,
                calls - start,
            )
    source.wire = frame0
    enc()
    dec()

    rooms = (382, 384, 470, 502, 478)

    def hashes():
        return (_digest(source.wire[: state["out"][0]]), *(_digest(t) for t in destination))
    frame_and_restore = hashes()
    for room in rooms[1:]:
        enc(room=room)
        dec(room=room)
        if hashes() != frame_and_restore:
            raise AssertionError(("room changed frame or writeback", room))
    stats["tested_rooms"] = rooms
    stats["format"] = fmt
    stats["kv_head"] = encoder.head
    if encoder.fused is not None:
        stats["levels"] = {
            part: encoder.fused.levels[part].flatten().tolist() for part in PARTS
        }

    k_compressed, v_compressed = state["out"][2][2], state["out"][2][4]
    if k_compressed and v_compressed:
        aux = encoder._shape(pages, pages * layout.page)[3]
        for offset in (0, (state["out"][2][1] + aux + 7) & ~7):
            header = source.wire[offset : offset + 8]
            before = header.clone()
            header[0].bitwise_xor_(1)
            target.stream.wait_stream(torch.cuda.current_stream())
            try:
                dec()
            except (ValueError, RuntimeError) as error:
                if "Invalid" not in str(error):
                    raise
            else:
                raise AssertionError("invalid header accepted")
            finally:
                header.copy_(before)
                target.stream.wait_stream(torch.cuda.current_stream())
        dec()
        stats["bad_header_rejected"] = True
    else:
        # Synthetic/uniform pages may not trigger LC compression; the header gate
        # is only meaningful when both parts actually compressed.
        stats["bad_header_rejected"] = "skipped (wire not compressed)"

    native_d256 = getattr(encoder.fused, "d256", None) if encoder.fused else None
    if native_d256 is not None:
        stats["native_mapped"] = getattr(native_d256, "completion", None) is not None
        stats["key_fused"] = bool(getattr(native_d256, "fuses_key", False))
        scratch = getattr(native_d256, "key_scratch", None)
        stats["explicit_k_buffer_bytes"] = (
            scratch.numel() * scratch.element_size() if scratch is not None else 0
        )
        if stats["key_fused"] and stats["explicit_k_buffer_bytes"] != 0:
            raise AssertionError("fused K path allocated an explicit K buffer")
    stats["blob_hashes"] = {part: _digest(t) for part, t in zip(PARTS, destination)}
    stats["pack_checked"] = len(encoder.pack_checked)
    stats["unpack_checked"] = len(encoder.unpack_checked)
    if fmt == "mixhq" and (not encoder.pack_checked or not encoder.unpack_checked):
        raise AssertionError("mixhq fused/reference checks did not run")
    if getattr(encoder.fused, "close", None) is not None:        encoder.fused.close()
    return {"stats": stats, "payloads": result}


def main(argv: list[str] | None = None) -> int:
    import logging

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--format", choices=("fp8", "mixhq"), default="fp8")
    parser.add_argument("--pages", type=int, default=44)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0)
    parser.add_argument("--tp-size", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--fixture", type=Path, help="Release-style {'k','v','meta'} .pt pages")
    parser.add_argument("--baseline", type=Path, help="compare payloads/blobs with a previous result")
    parser.add_argument("--json-out", type=Path, help="write the result JSON here")
    parser.add_argument("--expect-fused", action="store_true", help="require key_fused and no K scratch")
    parser.add_argument("--current-path", action="store_true",
                        help="use the Release current-path libs (needed by --d256)")
    parser.add_argument("--d256", choices=("off", "on", "ab"), default="off",
                        help="native d256 service; on/ab imply --lc-writeback")
    parser.add_argument("--lc-writeback", action="store_true", help="fused LC writeback restore")
    args = parser.parse_args(argv)

    if args.iterations < 20:
        parser.error("--iterations must be at least 20")

    torch = _require_runtime()
    torch.cuda.set_device(args.gpu)
    logging.basicConfig(level=logging.INFO)

    from kvserve.profiles.qwen import default_qwen38, make_layout_rows

    layout, mixhq = default_qwen38()
    rows, pages = make_layout_rows(args.pages)
    device = torch.device("cuda", args.gpu)
    fp8 = getattr(torch, layout.storage_dtype)

    if args.fixture is not None:
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
        views, pages = _fixture_views(torch, fixture, rows, layout, device, fp8)
        rows, _ = make_layout_rows(pages)
    else:
        views = _synth_views(torch, rows, layout, pages, device, fp8)

    with redirect_stdout(sys.stderr):
        result = pd_case(
            torch, rows, views, pages, args.rank, args.iterations, args.format,
            args.tp_size, layout, mixhq,
            gpu=args.gpu,
            lc_writeback=args.lc_writeback or args.d256 != "off",
            current_path=args.current_path,
            d256_service="" if args.d256 == "off" else args.d256,
        )

    if args.expect_fused:
        stats = result["stats"]
        if not stats.get("key_fused") or stats.get("explicit_k_buffer_bytes", 0) != 0:
            raise SystemExit("--expect-fused: key path did not fuse")

    if args.baseline is not None:
        previous = json.loads(args.baseline.read_text(encoding="utf-8"))
        if result["payloads"] != previous["payloads"]:
            raise SystemExit("payloads differ from baseline")
        if result["stats"]["blob_hashes"] != previous["stats"]["blob_hashes"]:
            raise SystemExit("writeback blobs differ from baseline")

    native_dir = Path(importlib.import_module("kvserve.codec.pd.native").__file__).parent
    result["native_sha256"] = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in sorted(native_dir.rglob("*.so"))
    }

    text = json.dumps(result, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
        print(f"verify_codec: wrote {args.json_out}", file=sys.stderr)
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
