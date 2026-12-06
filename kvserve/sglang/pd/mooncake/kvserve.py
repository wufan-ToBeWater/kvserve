"""Product mooncake overlay entry: re-export codec-wired MooncakeLC.

Upstream path: ``sglang.srt.disaggregation.mooncake.kvserve``.
Preferred wiring: ``kvserve.sglang.enable()`` (no bind-mount). Mount/PYTHONPATH
via ``kvserve.sglang.pd.mount`` remains transitional only.

``PIPELINE`` / ``TRACE_FRAME`` resolve through ``mooncake_lc`` on every access so
that env applied after import (``enable()``) is not frozen here.
"""

from kvserve.codec.session import CodecSession as LCBuffers
from kvserve.sglang.pd import mooncake_lc as _lc
from kvserve.sglang.pd.mooncake_lc import (  # noqa: F401
    ACK,
    READY,
    REGISTRATION,
    MooncakeLC,
    prepare_runtime,
    take_runtime,
    ALGORITHM,
)


def __getattr__(name: str):
    if name in ("PIPELINE", "TRACE_FRAME", "refresh_runtime_env", "_env_pipeline", "_env_trace_frame"):
        return getattr(_lc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ACK",
    "READY",
    "REGISTRATION",
    "LCBuffers",
    "MooncakeLC",
    "prepare_runtime",
    "take_runtime",
    "ALGORITHM",
    "PIPELINE",
    "TRACE_FRAME",
    "refresh_runtime_env",
]
