"""KVServe-owned P/D glue (MooncakeLC, state transfer, mooncake package, hc_control).

Heavy imports (sglang / msgspec) are lazy so structural checks work without the full stack.
"""

from __future__ import annotations

__all__ = [
    "ACK",
    "READY",
    "REGISTRATION",
    "LCBuffers",
    "MooncakeLC",
    "prepare_runtime",
    "take_runtime",
]


def __getattr__(name: str):
    if name in __all__:
        from kvserve.codec.session import CodecSession
        from kvserve.sglang.pd import mooncake_lc as _m

        if name == "LCBuffers":
            return CodecSession
        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
