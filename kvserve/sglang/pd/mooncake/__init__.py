"""Product Mooncake P/D package (authority under ``kvserve.sglang.pd.mooncake``).

``enable()`` aliases this tree onto ``sglang.srt.disaggregation.mooncake`` without
bind-mount. Prefer importing glue via ``kvserve.sglang.pd.mooncake.kvserve``.

``PIPELINE`` / ``TRACE_FRAME`` are resolved dynamically (see ``kvserve`` module).

Imports are lazy on purpose: ``kvserve`` pulls in torch and msgspec, while the
GLM front (``glm_lc``) must stay importable on a login node that has neither, so
that ``scripts/check_glm_takeover.py`` can exercise the takeover wiring offline.
"""
from __future__ import annotations

_EXPORTS = {
    "ACK",
    "ALGORITHM",
    "LCBuffers",
    "MooncakeLC",
    "REGISTRATION",
    "prepare_runtime",
    "take_runtime",
}
_DYNAMIC = {"PIPELINE", "TRACE_FRAME", "refresh_runtime_env"}

__all__ = sorted(_EXPORTS | _DYNAMIC)


def __getattr__(name: str):
    if name in _EXPORTS:
        from kvserve.sglang.pd.mooncake import kvserve as _kv

        return getattr(_kv, name)
    if name in _DYNAMIC:
        from kvserve.sglang.pd.mooncake import kvserve as _kv

        return getattr(_kv, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
