"""GLM-5.3-Flash P/D integration (takeover hooks + LC transport)."""

from kvserve.sglang.pd.glm.takeover import (
    GlmSocketProxy,
    attach,
    install,
    lc_of,
    layout_for,
    uninstall,
)

__all__ = [
    "GlmSocketProxy",
    "attach",
    "install",
    "lc_of",
    "layout_for",
    "uninstall",
]
