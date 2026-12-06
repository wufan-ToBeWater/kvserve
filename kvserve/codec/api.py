"""Public codec API for 3.1.1 (profiles come in 3.1.2).

Torch-backed symbols are imported lazily so structure checks can run without GPU deps.
"""
from __future__ import annotations

from kvserve.codec.layout import (
    MixHQStrategy,
    PageLayout,
    SimpleMixHQStrategy,
    SimplePageLayout,
    normalize_storage_dtype_name,
    torch_storage_dtype,
)
from kvserve.codec.loader import native_root
from kvserve.codec import wire_v1

__all__ = [
    "CodecSession",
    "PageLayout",
    "MixHQStrategy",
    "SimplePageLayout",
    "SimpleMixHQStrategy",
    "normalize_storage_dtype_name",
    "torch_storage_dtype",
    "SplitFrames",
    "SplitOptions",
    "NativeD256",
    "FusedMixHQ",
    "hadamard",
    "d256_enabled",
    "native_root",
    "wire_v1",
]


def __getattr__(name: str):
    if name == "CodecSession":
        from kvserve.codec.session import CodecSession

        return CodecSession
    if name in ("SplitFrames", "SplitOptions"):
        from kvserve.codec.pd.python import split_frames

        return getattr(split_frames, name)
    if name == "NativeD256":
        from kvserve.codec.pd.python.native_d256 import NativeD256

        return NativeD256
    if name == "d256_enabled":
        from kvserve.codec.pd.python.native_d256 import d256_enabled

        return d256_enabled
    if name == "FusedMixHQ":
        from kvserve.codec.pd.python.fused_mixhq import FusedMixHQ

        return FusedMixHQ
    if name == "hadamard":
        from kvserve.codec.pd.python.hadamard import hadamard

        return hadamard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
