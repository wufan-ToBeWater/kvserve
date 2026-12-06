"""Minimal CodecSession / LC runtime extracted from LCBuffers (no Mooncake)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path

import torch

from kvserve.codec.loader import d256_libs, native_root
from kvserve.codec.wire_v1 import DEFAULT_ALGORITHM, DEFAULT_CHAIN_ID


class CodecSession:
    """GPU staging + LC ABI used by SplitFrames.

    LC symbols are bound from d256 pair/restore by default (they export
    lc_max_compressed_size / lc_*_device_stream). Optional override via
    KVSERVE_LC_LIB / KVSERVE_LC_META_PATH / KVSERVE_LC_ENCODE_LIB.
    """

    def __init__(
        self,
        gpu_id: int,
        chunk_bytes: int,
        *,
        chain: int | None = None,
        algorithm: str = DEFAULT_ALGORITHM,
        library: Path | str | None = None,
        encode_library: Path | str | None = None,
        meta_path: Path | str | None = None,
    ):
        lib_path, chain_id = self._resolve_library(library, meta_path, chain, algorithm)
        self.lib = ctypes.CDLL(str(lib_path))
        self.chain = int(chain_id)
        enc_env = encode_library or os.environ.get("KVSERVE_LC_ENCODE_LIB") or os.environ.get(
            "QWEN_PD_LC_ENCODE_LIB"
        )
        encoder = Path(enc_env) if enc_env else lib_path
        self.encoder_lib = ctypes.CDLL(str(encoder)) if Path(encoder) != lib_path else self.lib
        self.profile = (
            hashlib.sha256(Path(lib_path).read_bytes()).hexdigest(),
            hashlib.sha256(Path(encoder).read_bytes()).hexdigest(),
            self.chain,
        )
        self._bind_lc()
        bound = self.lib.lc_max_compressed_size(chunk_bytes)
        if bound < chunk_bytes:
            raise RuntimeError("Invalid KVServe LC output bound")
        self.device = torch.device("cuda", gpu_id)
        self.mask = None
        self.verify_tail = False
        self.raw = torch.empty(chunk_bytes, dtype=torch.uint8, device=self.device)
        self.wire = torch.empty(bound, dtype=torch.uint8, device=self.device)
        self.stream = torch.cuda.Stream(device=self.device)

    @staticmethod
    def _resolve_library(library, meta_path, chain, algorithm):
        if library is not None:
            return Path(library), int(chain if chain is not None else DEFAULT_CHAIN_ID)

        meta_env = meta_path or os.environ.get("KVSERVE_LC_META_PATH") or os.environ.get(
            "KVSERVE_OLD_LC_META_PATH"
        )
        if meta_env:
            path = Path(meta_env)
            meta = json.loads(path.read_text(encoding="utf-8"))
            lib = Path(meta["library"])
            if not lib.is_absolute():
                lib = path.parent / lib
            alg = algorithm or DEFAULT_ALGORITHM
            return lib, int(chain if chain is not None else meta["algorithms"][alg])

        lib_env = os.environ.get("KVSERVE_LC_LIB")
        if lib_env:
            return Path(lib_env), int(chain if chain is not None else DEFAULT_CHAIN_ID)

        # Prefer packaged lc-build meta (Release launch_worker: /output/lc_opt_meta.json).
        packaged_meta = native_root() / "lc-build" / "lc_opt_meta.json"
        if packaged_meta.is_file():
            return CodecSession._resolve_library(None, packaged_meta, chain, algorithm)

        # Last resort: LC ABI exported by d256 pair.so (same symbols as restore).
        _page, pair, _restore = d256_libs()
        if not pair.exists():
            raise FileNotFoundError(
                f"LC meta missing ({packaged_meta}) and d256 pair missing ({pair})"
            )
        return pair, int(chain if chain is not None else DEFAULT_CHAIN_ID)

    def _bind_lc(self):
        self.lib.lc_max_compressed_size.argtypes = [ctypes.c_longlong]
        self.lib.lc_max_compressed_size.restype = ctypes.c_longlong
        self.encode_stream_abi = hasattr(self.encoder_lib, "lc_encode_device_stream")
        self.decode_stream_abi = hasattr(self.lib, "lc_decode_device_stream")
        self.encode_device = (
            self.encoder_lib.lc_encode_device_stream
            if self.encode_stream_abi
            else self.encoder_lib.lc_encode_device
        )
        self.decode_device = (
            self.lib.lc_decode_device_stream
            if self.decode_stream_abi
            else self.lib.lc_decode_device
        )
        for function, stream_abi in (
            (self.encode_device, self.encode_stream_abi),
            (self.decode_device, self.decode_stream_abi),
        ):
            function.argtypes = [
                ctypes.c_ulonglong,
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.POINTER(ctypes.c_longlong),
            ] + ([ctypes.c_void_p] if stream_abi else [])
            function.restype = ctypes.c_int

    def _call(self, function, stream_abi, source, size, destination, capacity):
        written = ctypes.c_longlong()
        args = (
            self.chain,
            source.data_ptr(),
            size,
            destination.data_ptr(),
            capacity,
            ctypes.byref(written),
        )
        if stream_abi:
            rc = function(*args, self.stream.cuda_stream)
            self.stream.synchronize()
        else:
            self.stream.synchronize()
            rc = function(*args)
            torch.cuda.synchronize(self.device)
        if rc or not 0 < written.value <= capacity:
            raise RuntimeError(
                f"KVServe LC {function.__name__}: rc={rc}, bytes={written.value}"
            )
        return written.value

    def encode(self, size):
        capacity = self.lib.lc_max_compressed_size(size)
        written = self._call(
            self.encode_device, self.encode_stream_abi, self.raw, size, self.wire, capacity
        )
        if written < size:
            return written, True
        self.wire[:size].copy_(self.raw[:size])
        self.stream.synchronize()
        return size, False

    def decode(self, size, expected_size, compressed):
        if compressed:
            if size < 8 or int(self.wire[:8].view(torch.int64).item()) != expected_size:
                raise ValueError("Invalid KVServe LC header")
            written = self._call(
                self.decode_device,
                self.decode_stream_abi,
                self.wire,
                size,
                self.raw,
                expected_size,
            )
            if written != expected_size:
                raise ValueError("Invalid KVServe LC decoded length")
            return self.raw
        if size != expected_size:
            raise ValueError("Invalid raw KV frame length")
        self.raw[:size].copy_(self.wire[:size])
        return self.raw
