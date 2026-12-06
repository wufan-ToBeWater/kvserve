"""GLM-5.3-Flash MLA page front for the KVServe P/D wire.

Why a separate front instead of reusing `split_frames.SplitFrames`:

* `SplitFrames` is built around a **K/V pair of separated MHA buffers** (12
  layers x 2 parts x 256 fp8). GLM has **one packed MLA row per layer**
  (`[latent 512 fp8][scales 16 B][rope slot 128 B]`), 11 full-attention layers,
  and no K/V split at all. Feeding it through the Qwen front would need a
  synthetic V part that does not exist.
* `SplitFrames` also hard-requires `TP in {2, 4}`, while GLM runs TP8/EP8 on
  prefill and a 2-node dp16 decode.

What is modelled exactly like the Qwen path (so the transport glue can stay the
same shape): the frame is `header || payload`, carried in the registered
`runtime.wire` arena, and `encode()` returns `(size, compressed, extra)` where
`extra` is a msgpack-able list that the peer validates before restoring.

The one structural saving implemented here needs no new kernel:

    the 128 B rope slot per token is never written by GLM (qk_rope_head_dim=0)
    -> 656 B/token on the wire becomes 528 B/token  (1.24x) for free.

Everything after that is the existing lossless LC operator, which is a byte
codec and therefore applies to the packed MLA row unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import os
import struct
import time

log = logging.getLogger(__name__)

MAGIC = b"KVGM"
VERSION = 1

FLAG_COMPRESSED = 0x01
FLAG_PAD_ELIDED = 0x02
FLAG_DIGEST = 0x04

# magic, version, flags, layers, pages, valid_tokens, pad_bytes, payload_bytes, wire_bytes
HEADER = struct.Struct("<4sBBHIIIQQ")
DIGEST_BYTES = 32


def _digest(buf) -> bytes:
    return hashlib.sha256(memoryview(buf).cast("B")).digest()


# ---------------------------------------------------------------------------
# codecs
# ---------------------------------------------------------------------------


class IdentityCodec:
    """No compression. Used to prove the frame/segment plumbing is byte exact."""

    name = "identity"

    def max_output(self, size: int) -> int:
        return size

    def encode(self, payload: bytes) -> bytes:
        return payload

    def decode(self, wire, expected: int) -> bytes:
        data = bytes(wire)
        if len(data) != expected:
            raise ValueError(
                f"identity frame length {len(data)} != expected {expected}"
            )
        return data


class ZlibCodec:
    """Host-side stand-in used only by the smoke test / CPU bring-up.

    Never part of a timed arm: it exists so the frame logic can be exercised
    without DCU memory.
    """

    name = "zlib"

    def __init__(self, level: int = 1):
        import zlib

        self._zlib = zlib
        self.level = level

    def max_output(self, size: int) -> int:
        # zlib's worst case on incompressible data is input + ~0.03% + a small
        # header; round up generously so this is a real upper bound.
        return size + (size >> 10) + 256

    def encode(self, payload: bytes) -> bytes:
        return self._zlib.compress(payload, self.level)

    def decode(self, wire, expected: int) -> bytes:
        data = self._zlib.decompress(bytes(wire))
        if len(data) != expected:
            raise ValueError(
                f"zlib frame length {len(data)} != expected {expected}"
            )
        return data


class LcCodec:
    """Device codec backed by `runtime` (MooncakeLC's LCBuffers).

    `runtime` is the object MooncakeLC already owns: it exposes `encode_device`,
    `decode_device`, `encode_stream_abi`, `decode_stream_abi`, `_call()` and
    `lib.lc_max_compressed_size()`. LC is a byte codec, so it consumes the packed
    MLA payload directly -- no per-model calibration table is involved.
    """

    name = "lc"

    def __init__(self, runtime):
        self.runtime = runtime
        if not runtime.encode_stream_abi or not runtime.decode_stream_abi:
            raise ValueError("GLM front requires the stream-aware LC ABI")

    def max_output(self, size: int) -> int:
        return int(self.runtime.lib.lc_max_compressed_size(size))

    def encode_into(self, payload, size: int, wire, capacity: int):
        written = self.runtime._call(
            self.runtime.encode_device, True, payload, size, wire, capacity
        )
        return written, written < size

    def decode_into(self, wire, size: int, payload, expected: int) -> None:
        # The legacy LC decoder reads the original length from the frame header;
        # MooncakeLC relies on the same check.
        if size < 8 or int(wire[:8].view("int64").item()) != expected:
            raise ValueError("Invalid GLM LC frame header")
        written = self.runtime._call(
            self.runtime.decode_device, True, wire, size, payload, expected
        )
        if written != expected:
            raise ValueError("Invalid GLM LC decoded length")


# ---------------------------------------------------------------------------
# buffers
# ---------------------------------------------------------------------------


class NumpyBufs:
    """Host-side buffer ops. Fast enough for the smoke test, needs no torch."""

    def __init__(self):
        import numpy

        self.np = numpy

    def empty(self, n: int):
        return self.np.empty(n, dtype=self.np.uint8)

    def zeros(self, n: int):
        return self.np.zeros(n, dtype=self.np.uint8)

    def gather(self, views, indices, layers: int, pages: int, page: int, width: int, payload_w: int, out):
        """Page-gather the informative prefix of every row into ``out`` (flat)."""
        np = self.np
        dst = out.reshape(layers, pages, page, payload_w)
        for slot, view in zip(dst, views):
            slot[:] = view[indices].reshape(pages, page, width)[:, :, :payload_w]

    def scatter(self, payload, views, indices, layers: int, pages: int, page: int, width: int, payload_w: int, scratch) -> None:
        """Expand a payload back into full rows (pad zeroed) and scatter to pages."""
        np = self.np
        wide = scratch.reshape(layers, pages, page, width)
        wide[...] = 0
        wide[..., :payload_w] = payload.reshape(layers, pages, page, payload_w)
        flat = wide.reshape(layers, pages, page * width)
        for dst, src in zip(views, flat):
            dst[indices] = src

    def as_bytes(self, buf) -> bytes:
        return bytes(self.np.ascontiguousarray(buf))

    def from_bytes(self, data: bytes, out):
        out[:] = self.np.frombuffer(data, dtype=self.np.uint8)
        return out

    def digest(self, buf) -> bytes:
        return hashlib.sha256(self.as_bytes(buf)).digest()

    def any_nonzero(self, buf) -> bool:
        return bool(self.np.ascontiguousarray(buf).any())

    def reshaped(self, buf, shape):
        return buf.reshape(shape)

    def numel(self, buf) -> int:
        return int(buf.size)


class TorchBufs:
    """Device-side buffer ops (the production path).

    Both directions write into caller-owned scratch so a chunk never allocates:
    a 1360-page chunk is ~480 MiB of payload and per-chunk allocation would
    fragment the DCU allocator.
    """

    def __init__(self, device):
        import torch

        self.torch = torch
        self.device = device

    def empty(self, n: int):
        return self.torch.empty(n, dtype=self.torch.uint8, device=self.device)

    def zeros(self, n: int):
        return self.torch.zeros(n, dtype=self.torch.uint8, device=self.device)

    def gather(self, views, indices, layers: int, pages: int, page: int, width: int, payload_w: int, out):
        dst = out.view(layers, pages, page, payload_w)
        for slot, view in zip(dst, views):
            slot.copy_(view.index_select(0, indices).view(pages, page, width)[:, :, :payload_w])

    def scatter(self, payload, views, indices, layers: int, pages: int, page: int, width: int, payload_w: int, scratch) -> None:
        wide = scratch.view(layers, pages, page, width)
        if payload_w == width:
            wide.view(layers * pages, page * width).copy_(payload.view(layers * pages, page * width))
        else:
            # Only the pad columns need clearing; the payload overwrites the rest.
            wide[..., payload_w:].zero_()
            wide[..., :payload_w].copy_(payload.view(layers, pages, page, payload_w))
        flat = wide.view(layers, pages, page * width)
        for dst, src in zip(views, flat):
            dst.index_copy_(0, indices, src)

    def as_bytes(self, buf) -> bytes:
        return buf.contiguous().cpu().numpy().tobytes()

    def digest(self, buf) -> bytes:
        return hashlib.sha256(self.as_bytes(buf)).digest()

    def any_nonzero(self, buf) -> bool:
        return bool(buf.ne(0).any().item())

    def reshaped(self, buf, shape):
        return buf.view(shape)

    def numel(self, buf) -> int:
        return int(buf.numel())


# ---------------------------------------------------------------------------
# front
# ---------------------------------------------------------------------------


class GlmMlaFrames:
    """Encode/restore GLM main-KV pages into one KVServe frame.

    `views` are the per-layer page tensors exactly as `MooncakeLC.bind()` builds
    them: `view(torch.uint8).flatten()[:span].view(-1, page_bytes)`, so shape
    `(capacity_pages, page * width)`.

    Both buffer backends are supported so the geometry and the frame format can
    be verified on a login node (numpy) and then run on DCU (torch) with the
    identical code path.
    """

    def __init__(
        self,
        layout,
        views,
        layers,
        *,
        max_pages: int,
        bufs,
        codec,
        device_views: bool,
        verify: bool | None = None,
        elide_pad: bool | None = None,
        page: int | None = None,
        width: int | None = None,
        pad_bytes: int | None = None,
    ):
        """``layout`` may be any object carrying page/width/pad_bytes.

        GLM's EAGLE draft pool has its own (different) page geometry appended to
        the same ``kv_args``, so the frame engine must not assume the target's
        11 layer ids or 656 B row. Layer identity is metadata here; the bind()
        caller validates it for the target group only.
        """
        self.layout = layout
        self.views = list(views)
        self.layers = [int(x) for x in layers]
        self.max_pages = int(max_pages)
        self.bufs = bufs
        self.codec = codec
        self.device_views = bool(device_views)

        self.page = int(page if page is not None else layout.page)
        self.width = int(width if width is not None else layout.width)
        self.pad_bytes = int(
            pad_bytes if pad_bytes is not None else getattr(layout, "pad_bytes", 0)
        )
        self.page_bytes = self.page * self.width
        if len(self.views) != len(self.layers):
            raise ValueError(
                f"Expected {len(self.layers)} MLA views, got {len(self.views)}"
            )
        for view in self.views:
            if int(view.shape[-1]) != self.page_bytes:
                raise ValueError(
                    f"View row {view.shape[-1]} B != page_bytes {self.page_bytes}"
                )
            if int(view.shape[0]) < self.max_pages:
                raise ValueError("View capacity is smaller than max_pages")

        self.verify = (
            os.environ.get("KVSERVE_GLM_VERIFY") == "1" if verify is None else verify
        )
        self.elide_pad = (
            os.environ.get("KVSERVE_GLM_ELIDE_PAD", "1") != "0"
            if elide_pad is None
            else elide_pad
        )
        if not self.elide_pad and self.pad_bytes:
            self.payload_w = self.width
        else:
            self.payload_w = self.width - self.pad_bytes
        self.pad_slack = self.width - self.payload_w
        self._pad_checked = False
        # A one-shot audit cannot see a tail that starts zero and later carries
        # data (a second buffer aliased into the row, a backend switch, a
        # checkpoint whose rope slot is real). Since eliding it would corrupt
        # every page after the first chunk, the audit is periodic rather than
        # once. `KVSERVE_GLM_PAD_AUDIT_EVERY` = 1 audits every chunk, 0 only the
        # first one per slot.
        self._pad_audit_every = max(
            0, int(os.environ.get("KVSERVE_GLM_PAD_AUDIT_EVERY", "32"))
        )
        self._pad_audited_chunks = 0
        self._pad_audited_pages = 0
        # Reused per chunk; a chunk can be hundreds of MiB, so allocating inside
        # encode/restore would churn the DCU allocator on every transfer.
        self._payload_scratch = None
        self._wide_scratch = None

        self.profile = [
            getattr(layout, "profile_label", "glm-mla"),
            self.codec.name,
            self.page,
            self.width,
            self.payload_w,
            list(self.layers),
        ]

    # ---- helpers ---------------------------------------------------------

    def payload_bytes_for(self, pages: int) -> int:
        return pages * self.page * self.payload_w * len(self.layers)

    def max_frame_bytes(self, pages: int) -> int:
        return HEADER.size + DIGEST_BYTES + self.codec.max_output(
            self.payload_bytes_for(pages)
        )

    def _indices(self, indices):
        if len(indices) != 0 and max(indices) >= self.max_pages:
            raise ValueError("Page index outside the staged capacity")
        return indices

    def _scratch(self, pages: int):
        """(payload, wide) scratch sized for ``pages``; grown, never shrunk."""
        need = self.payload_bytes_for(pages)
        if self._payload_scratch is None or self.bufs.numel(self._payload_scratch) < need:
            self._payload_scratch = self.bufs.empty(need)
            self._wide_scratch = self.bufs.zeros(
                need // self.payload_w * self.width
            )
        payload = self._payload_scratch[:need]
        wide = self._wide_scratch[: need // self.payload_w * self.width]
        return payload, wide

    def _audit_pad(self, indices, wide, pages: int) -> None:
        """Refuse to elide a slot that is not actually unused.

        GLM never writes the rope slot (`qk_rope_head_dim == 0`), so it has to be
        all zero. If it is not, the layout assumption behind the 656 -> 528 B
        saving does not hold for this checkpoint/backend, and silently dropping
        those bytes would corrupt KV. Fail loudly instead of guessing: the
        operator re-runs with `KVSERVE_GLM_ELIDE_PAD=0`, which carries the full
        row and costs the 1.24x.
        """
        # Re-gather the full rows once and inspect the tail only.
        self.bufs.gather(
            self.views,
            indices,
            len(self.layers),
            pages,
            self.page,
            self.width,
            self.width,
            wide,
        )
        tail = self.bufs.reshaped(
            wide, (len(self.layers), pages, self.page, self.width)
        )[..., self.payload_w :]
        if self.bufs.any_nonzero(tail):
            raise ValueError(
                "GLM rope slot is not zero: the %d B/token tail carries data, so "
                "pad elision is unsafe for this model/backend. Re-run with "
                "KVSERVE_GLM_ELIDE_PAD=0 to carry the full row." % self.pad_slack
            )
        self._pad_checked = True
        self._pad_audited_chunks += 1
        self._pad_audited_pages += pages
        log.info(
            "KVSERVE_GLM_PAD_AUDIT pages=%d tail=%d B/token verified zero, "
            "payload=%d B/token chunks=%d pages_total=%d",
            pages,
            self.pad_slack,
            self.payload_w,
            self._pad_audited_chunks,
            self._pad_audited_pages,
        )

    def _pad_audit_due(self) -> bool:
        """Whether this chunk (re-)verifies the never-written tail."""
        if not self._pad_checked:
            return True
        every = self._pad_audit_every
        if every <= 0:
            return False
        return self._pad_audited_chunks % every == 0

    # ---- encode ----------------------------------------------------------

    def encode(self, indices, wire=None):
        pages = len(indices)
        if not 0 < pages <= self.max_pages:
            raise ValueError(f"Invalid page count {pages}")
        begin = time.perf_counter()
        indices = self._indices(indices)

        payload, wide = self._scratch(pages)
        if self.pad_slack and self._pad_audit_due():
            self._audit_pad(indices, wide, pages)
        self.bufs.gather(
            self.views,
            indices,
            len(self.layers),
            pages,
            self.page,
            self.width,
            self.payload_w,
            payload,
        )
        payload_bytes = self.payload_bytes_for(pages)

        flags = FLAG_PAD_ELIDED if self.pad_slack else 0
        if self.device_views:
            written, compressed = self._encode_device(payload, payload_bytes, wire)
        else:
            raw = self.bufs.as_bytes(payload)
            body = self.codec.encode(raw)
            compressed = len(body) < payload_bytes
            if not compressed:
                body = raw
            written = len(body)
            self._write_bytes(wire, body)

        if compressed:
            flags |= FLAG_COMPRESSED
        digest = self.bufs.digest(payload) if self.verify else b""
        if digest:
            flags |= FLAG_DIGEST

        header = HEADER.pack(
            MAGIC,
            VERSION,
            flags,
            len(self.layers),
            pages,
            pages * self.page,
            self.pad_slack,
            payload_bytes,
            written,
        )
        prefix = header + digest
        self._put_wire(wire, prefix, written)
        total = len(prefix) + written
        extra = [
            VERSION,
            pages,
            self.pad_slack,
            payload_bytes,
            written,
            int(compressed),
            self.payload_w,
        ]
        log.info(
            "KVSERVE_GLM_SEND pages=%d layers=%d payload=%d wire=%d ratio=%.3f "
            "compressed=%d pad_slack=%d codec=%s frame_ms=%.3f",
            pages,
            len(self.layers),
            payload_bytes,
            written,
            payload_bytes / written if written else 0.0,
            int(compressed),
            self.pad_slack,
            self.codec.name,
            (time.perf_counter() - begin) * 1000,
        )
        return total, bool(compressed), extra

    def _encode_device(self, payload, payload_bytes, wire):
        if wire is None:
            raise ValueError("Device front requires the registered wire arena")
        reserve = HEADER.size + DIGEST_BYTES
        capacity = self.codec.max_output(payload_bytes)
        if wire.numel() < reserve + capacity:
            raise ValueError(
                "Wire arena too small for a GLM frame: %d < %d"
                % (wire.numel(), reserve + capacity)
            )
        written, compressed = self.codec.encode_into(
            payload, payload_bytes, wire[reserve:], capacity
        )
        if not compressed:
            wire[reserve : reserve + payload_bytes].copy_(payload)
            written = payload_bytes
        return written, compressed

    def _put_wire(self, wire, prefix: bytes, written: int) -> None:
        if wire is None:
            return
        if self.device_views:
            import torch

            head = torch.frombuffer(bytearray(prefix), dtype=torch.uint8).to(
                wire.device
            )
            wire[: head.numel()].copy_(head)
        else:
            self.bufs.from_bytes(prefix, wire[: len(prefix)])

    def _write_bytes(self, wire, body: bytes) -> None:
        if wire is None:
            return
        offset = HEADER.size + (DIGEST_BYTES if self.verify else 0)
        if self.device_views:
            import torch

            chunk = torch.frombuffer(bytearray(body), dtype=torch.uint8).to(wire.device)
            wire[offset : offset + chunk.numel()].copy_(chunk)
        else:
            self.bufs.from_bytes(body, wire[offset : offset + len(body)])

    # ---- restore ---------------------------------------------------------

    def restore(self, indices, size: int, extra, wire=None) -> None:
        pages = len(indices)
        begin = time.perf_counter()
        (
            version,
            h_pages,
            pad_slack,
            payload_bytes,
            written,
            compressed,
            payload_w,
        ) = extra
        if version != VERSION:
            raise ValueError(f"Unsupported GLM frame version {version}")
        if h_pages != pages:
            raise ValueError(f"Frame carries {h_pages} pages, restore got {pages}")
        if payload_w != self.payload_w:
            raise ValueError(
                f"Peer payload width {payload_w} != local {self.payload_w}"
            )
        if pad_slack != self.pad_slack:
            raise ValueError(f"Peer pad slack {pad_slack} != local {self.pad_slack}")
        expected = self.payload_bytes_for(pages)
        if payload_bytes != expected:
            raise ValueError(
                f"Frame payload {payload_bytes} B != expected {expected} B"
            )

        flags, digest, body_offset = self._parse_prefix(wire, written)
        total_expected = body_offset + written
        if int(size) != total_expected:
            raise ValueError(f"Frame size {size} != {total_expected}")

        payload, wide = self._scratch(pages)
        if compressed:
            if self.device_views:
                self.codec.decode_into(wire[body_offset:], written, payload, payload_bytes)
            else:
                data = self.codec.decode(
                    self.bufs.as_bytes(wire[body_offset : body_offset + written]),
                    payload_bytes,
                )
                self.bufs.from_bytes(data, payload)
        else:
            if written != payload_bytes:
                raise ValueError("Uncompressed GLM frame has the wrong length")
            if self.device_views:
                payload.copy_(wire[body_offset : body_offset + payload_bytes])
            else:
                payload[:] = wire[body_offset : body_offset + payload_bytes]

        if flags & FLAG_PAD_ELIDED and not self.pad_slack:
            raise ValueError("Peer elided a pad the local layout does not have")

        self.bufs.scatter(
            payload,
            self.views,
            self._indices(indices),
            len(self.layers),
            pages,
            self.page,
            self.width,
            self.payload_w,
            wide,
        )

        if digest:
            if self.bufs.digest(payload) != digest:
                raise ValueError("GLM payload digest mismatch after restore")
        log.info(
            "KVSERVE_GLM_RESTORE pages=%d layers=%d payload=%d wire=%d compressed=%d "
            "unpack_ms=%.3f",
            pages,
            len(self.layers),
            payload_bytes,
            written,
            int(compressed),
            (time.perf_counter() - begin) * 1000,
        )

    def _parse_prefix(self, wire, written: int):
        head = self._wire_head(wire, HEADER.size)
        (
            magic,
            version,
            flags,
            layers,
            pages,
            tokens,
            pad,
            payload,
            wire_bytes,
        ) = HEADER.unpack(head)
        if magic != MAGIC:
            raise ValueError("Not a KVServe GLM frame")
        if version != VERSION:
            raise ValueError(f"Unsupported GLM frame version {version}")
        if layers != len(self.layers):
            raise ValueError(f"Frame has {layers} layers, local {len(self.layers)}")
        if pad != self.pad_slack:
            raise ValueError(f"Frame pad slack {pad} != local {self.pad_slack}")
        if tokens != pages * self.page:
            raise ValueError(f"Frame token count {tokens} is not {pages} whole pages")
        if payload != self.payload_bytes_for(pages):
            raise ValueError(
                f"Frame payload {payload} B != expected {self.payload_bytes_for(pages)} B"
            )
        if wire_bytes != written:
            raise ValueError("Frame length disagrees with its header")
        digest = b""
        offset = HEADER.size
        if flags & FLAG_DIGEST:
            digest = self._wire_head(wire, DIGEST_BYTES, HEADER.size)
            offset += DIGEST_BYTES
        return flags, digest, offset

    def _wire_head(self, wire, count: int, offset: int = 0) -> bytes:
        if self.device_views:
            return bytes(wire[offset : offset + count].contiguous().cpu().numpy())
        return bytes(wire[offset : offset + count])
