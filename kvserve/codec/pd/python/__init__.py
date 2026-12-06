"""P/D pure operator bindings and SplitFrames engine."""

__all__ = [
    "hadamard",
    "SplitFrames",
    "SplitOptions",
    "NativeD256",
    "FusedMixHQ",
    "PackedSymbols",
    "d256_enabled",
]


def __getattr__(name: str):
    if name == "hadamard":
        from kvserve.codec.pd.python.hadamard import hadamard

        return hadamard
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
    if name == "PackedSymbols":
        from kvserve.codec.pd.python.packed_symbols import PackedSymbols

        return PackedSymbols
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
