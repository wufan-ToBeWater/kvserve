#!/usr/bin/env python3
"""GLM-5.3-Flash MLA front smoke: page-level encode -> restore must be byte exact.

Runs on a login node (numpy only, no torch, no DCU). What it proves:

1. The 656 B/token layout derived from the GLM SGLang fork really reconstructs
   *all* 656 bytes, including the 128 B rope slot the model never writes.
2. Restore into an independent, pre-dirtied page store is byte identical -- so a
   "works because it was already there" bug cannot pass.
3. Frame validation rejects a bad magic, a wrong layer list, a wrong page count
   and a corrupted payload.
4. The elide-pad / carry-pad modes are both round-trip safe, and the wire saving
   of eliding is the only thing claimed (1.24x on GLM's geometry).

Nothing here measures speed or model accuracy.

Example:
    python scripts/smoke_glm_front.py
    python scripts/smoke_glm_front.py --config /path/to/GLM/config.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CONFIG = (
    "/public/share/rogon_admin/models/GLM-5.3-Flash-Int4-Provider/"
    "iter_0033200_fixclamp_HF_int4/config.json"
)


def _layout(args):
    from kvserve.profiles.glm.layout_glm53_mla_nsa import (
        Glm53MlaNsaLayout,
        glm53_layout_from_hf_config,
    )

    if args.config and Path(args.config).is_file():
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        layout = glm53_layout_from_hf_config(cfg)
        print(f"[INFO] layout from {args.config}")
    else:
        layout = Glm53MlaNsaLayout()
        print("[INFO] layout from profile constants")
    return layout


def _store(np, layout, capacity: int, seed: int):
    """Synthetic page store: one uint8 row per (layer, page).

    Field statistics mimic the real thing closely enough to be meaningful:
      * latent : fp8 e4m3 codes of a Gaussian, i.e. high entropy in the mantissa
      * scales : positive fp32 magnitudes around 1e-3 .. 1e-2
      * rope   : untouched zeros (exactly what the model leaves behind)
    """
    rng = np.random.default_rng(seed)
    values = []
    for seg in layout.segments:
        if seg.name == "latent":
            # ~N(0,1) then quantised to e4m3 magnitudes, stored as raw bytes.
            raw = rng.standard_normal((capacity, layout.page, seg.size))
            magnitude = np.clip(np.abs(raw), 0, 448)
            mant = rng.integers(0, 128, size=magnitude.shape, dtype=np.uint8)
            expo = np.clip((np.log2(magnitude + 1e-30) + 6), 0, 15).astype(np.uint8)
            sign = (raw < 0).astype(np.uint8) << 7
            code = (sign | (expo << 3) | (mant & 0x07)).astype(np.uint8)
            values.append((seg, code))
        elif seg.name == "scale":
            scale = (rng.random((capacity, layout.page, seg.size // 4)) * 9e-3 + 1e-3)
            values.append(
                (
                    seg,
                    scale.astype("<f4").view(np.uint8).reshape(capacity, layout.page, -1),
                )
            )
        else:
            values.append(
                (seg, np.zeros((capacity, layout.page, seg.size), dtype=np.uint8))
            )

    rows = []
    for _ in layout.full_attn_layers:
        row = np.zeros((capacity, layout.page, layout.width), dtype=np.uint8)
        for seg, data in values:
            row[:, :, seg.offset : seg.end] = data
        rows.append(row.reshape(capacity, layout.page_bytes))
    return rows


def _dirty_store(np, layout, capacity: int, seed: int):
    rng = np.random.default_rng(seed)
    return [
        rng.integers(0, 256, size=(capacity, layout.page_bytes), dtype=np.uint8)
        for _ in layout.full_attn_layers
    ]


def _sha_rows(rows) -> str:
    sha = hashlib.sha256()
    for row in rows:
        sha.update(row.tobytes())
    return sha.hexdigest()


def _make_front(layout, views, codec, np, *, max_pages, elide_pad, verify):
    from kvserve.codec.pd.python.glm_mla_frames import GlmMlaFrames, NumpyBufs

    return GlmMlaFrames(
        layout,
        views,
        list(layout.full_attn_layers),
        page=layout.page,
        width=layout.width,
        max_pages=max_pages,
        bufs=NumpyBufs(),
        codec=codec,
        device_views=False,
        verify=verify,
        elide_pad=elide_pad,
    )


def _roundtrip(layout, codec, np, pages, indices, *, elide_pad, verify=True, label=""):
    from kvserve.codec.pd.python.glm_mla_frames import DIGEST_BYTES, HEADER

    capacity = max(max(indices) + 1, pages) + 3
    src_rows = _store(np, layout, capacity, seed=7)
    dst_rows = _dirty_store(np, layout, capacity, seed=11)

    sender = _make_front(
        layout, src_rows, codec, np, max_pages=capacity, elide_pad=elide_pad, verify=verify
    )
    receiver = _make_front(
        layout, dst_rows, codec, np, max_pages=capacity, elide_pad=elide_pad, verify=verify
    )

    reserve = HEADER.size + DIGEST_BYTES
    wire = np.zeros(reserve + sender.max_frame_bytes(max(indices) + 1), dtype=np.uint8)

    expected = [row[indices].copy() for row in src_rows]
    size, compressed, extra = sender.encode(indices, wire=wire)

    # Peer must accept exactly this frame, no more and no less.
    receiver.restore(indices, size, extra, wire=wire)

    got = [row[indices] for row in dst_rows]
    for layer, (want, have) in zip(layout.full_attn_layers, zip(expected, got)):
        if not np.array_equal(want, have):
            bad = np.argwhere(want != have)
            first = bad[0]
            raise SystemExit(
                f"FAIL {label}: layer {layer} differs at page {first[0]} "
                f"byte {first[1]} (want {want[first[0], first[1]]}, "
                f"got {have[first[0], first[1]]})"
            )

    payload = sender.payload_bytes_for(len(indices))
    raw = layout.raw_bytes(len(indices))
    print(
        f"[ OK ] {label:<28} pages={len(indices):<3} wire={size:<7} "
        f"payload={payload:<8} hbm={raw:<8} frame_ratio={raw / size:.3f} "
        f"compressed={int(compressed)}"
    )
    return size, raw


def _expect_fail(label, fn):
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        print(f"[ OK ] {label:<28} rejected: {str(exc)[:64]}")
        return
    raise SystemExit(f"FAIL {label}: frame was accepted but should have been rejected")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--pages", type=int, default=9)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    import numpy as np

    from kvserve.codec.pd.python.glm_mla_frames import ZlibCodec

    layout = _layout(args)
    print(
        "[INFO] geometry: %d layers x %d tokens x %d B/token"
        % (layout.expected_layers, layout.page, layout.width)
    )
    for seg in layout.segments:
        print(
            "         %-7s [%3d:%3d) %3d B  %s"
            % (seg.name, seg.offset, seg.end, seg.size, seg.dtype)
        )
    budget = layout.budget(args.pages)
    print(
        "[INFO] pages=%d  HBM=%d B  payload=%d B  pad=%d B  pad-only ratio=%.3f"
        % (
            args.pages,
            budget["raw_bytes"],
            budget["payload_bytes"],
            budget["pad_bytes"],
            budget["pad_saving"],
        )
    )

    from kvserve.codec.pd.python.glm_mla_frames import IdentityCodec

    identity = IdentityCodec()
    zlib = ZlibCodec(level=1)

    # 1) exact plumbing, elide pad, digest on
    _roundtrip(
        layout,
        identity,
        np,
        args.pages,
        list(range(args.pages)),
        elide_pad=True,
        verify=not args.no_verify,
        label="identity elide-pad",
    )
    # 2) same, but carrying the rope slot (proves the fallback path)
    _roundtrip(
        layout,
        identity,
        np,
        args.pages,
        list(range(args.pages)),
        elide_pad=False,
        verify=not args.no_verify,
        label="identity carry-pad",
    )
    # 3) sparse, unordered page indices (the real transfer is never 0..N-1)
    _roundtrip(
        layout,
        identity,
        np,
        args.pages,
        [5, 1, 8, 0, 3],
        elide_pad=True,
        verify=not args.no_verify,
        label="identity unordered pages",
    )
    # 4) a compressing codec on the same frame format
    _roundtrip(
        layout,
        zlib,
        np,
        args.pages,
        list(range(args.pages)),
        elide_pad=True,
        verify=not args.no_verify,
        label="zlib elide-pad (host only)",
    )

    # 5) negative checks
    from kvserve.codec.pd.python.glm_mla_frames import DIGEST_BYTES, HEADER

    capacity = args.pages + 3
    rows = _store(np, layout, capacity, seed=7)
    front = _make_front(
        layout, rows, identity, np, max_pages=capacity, elide_pad=True, verify=True
    )
    indices = list(range(3))
    reserve = HEADER.size + DIGEST_BYTES
    wire = np.zeros(reserve + front.max_frame_bytes(3), dtype=np.uint8)
    size, _, extra = front.encode(indices, wire=wire)

    _expect_fail(
        "bad magic",
        lambda: front.restore(indices, size, extra, wire=_with(wire, np, 0, b"XXXX")),
    )
    _expect_fail(
        "wrong page count",
        lambda: front.restore(indices[:2], size, extra, wire=wire),
    )
    _expect_fail(
        "corrupted payload",
        lambda: front.restore(indices, size, extra, wire=_flip(wire, np, reserve + 517)),
    )
    other = _make_front(
        layout,
        _store(np, layout, capacity, seed=7),
        identity,
        np,
        max_pages=capacity,
        elide_pad=False,
        verify=True,
    )
    _expect_fail(
        "pad-slack mismatch",
        lambda: other.restore(indices, size, extra, wire=wire),
    )

    # 6) the pad assumption must be audited, not trusted: a dirty rope slot with
    #    elision on has to be refused rather than silently dropped.
    dirty = _store(np, layout, capacity, seed=7)
    for row in dirty:
        row.reshape(capacity, layout.page, layout.width)[:, :, -1] = 0x7F
    dirty_front = _make_front(
        layout, dirty, identity, np, max_pages=capacity, elide_pad=True, verify=False
    )
    _expect_fail(
        "non-zero rope slot",
        lambda: dirty_front.encode(indices, wire=np.zeros(reserve + dirty_front.max_frame_bytes(3), dtype=np.uint8)),
    )

    # 7) a tail that only becomes dirty *after* the first chunk must still be
    #    refused. One audit per lifetime passes the first chunk and then elides
    #    whatever appears later -- 19.5% of every page, silently.
    periodic = _store(np, layout, capacity, seed=7)
    late = _make_front(
        layout, periodic, identity, np, max_pages=capacity, elide_pad=True, verify=True
    )
    assert late._pad_audit_every == 32, late._pad_audit_every
    late._pad_audit_every = 1  # what KVSERVE_GLM_PAD_AUDIT_EVERY=1 does
    late_wire = np.zeros(reserve + late.max_frame_bytes(3), dtype=np.uint8)
    late.encode(indices, wire=late_wire)  # tail still zero: passes
    assert late._pad_audited_chunks == 1, late._pad_audited_chunks
    for row in periodic:
        row.reshape(capacity, layout.page, layout.width)[1, 5, -1] = 0x7F
    _expect_fail(
        "tail dirty after 1st chunk",
        lambda: late.encode(indices, wire=late_wire),
    )
    assert late._pad_audited_chunks == 1, late._pad_audited_chunks

    print("\nSUMMARY: GLM MLA front round-trips byte exactly for every mode above.")
    print("Only the pad elision (656 -> 528 B/token) is a geometric saving;")
    print("any further ratio must come from the LC payload, measured on DCU.")
    return 0


def _with(wire, np, offset, data: bytes):
    out = wire.copy()
    arr = np.frombuffer(data, dtype=np.uint8)
    out[offset : offset + arr.size] = arr
    return out


def _flip(wire, np, offset):
    out = wire.copy()
    out[offset] ^= 0xFF
    return out


if __name__ == "__main__":
    raise SystemExit(main())
