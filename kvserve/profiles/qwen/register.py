"""Register Qwen profiles: name → (layout, mixhq)."""
from __future__ import annotations

from kvserve.profiles.qwen.layout_qwen38_d256_e5m2 import (
    Qwen38D256E5M2Layout,
    make_layout_rows,
)
from kvserve.profiles.qwen.mixhq_head_3_2_v1 import (
    FULL_LAYERS,
    MIXHQ_PROFILE,
    QwenMixHQHead32V1,
)

# Static namespace labels (runtime fused digest is appended by codec, not here).
PROFILE_QWEN38_D256_E5M2 = "qwen38-d256-e5m2"
PROFILE_SPLIT_LC_V1 = "qwen-split-lc-v1"

_REGISTRY: dict[str, tuple[type, type]] = {
    PROFILE_QWEN38_D256_E5M2: (Qwen38D256E5M2Layout, QwenMixHQHead32V1),
    PROFILE_SPLIT_LC_V1: (Qwen38D256E5M2Layout, QwenMixHQHead32V1),
    MIXHQ_PROFILE: (Qwen38D256E5M2Layout, QwenMixHQHead32V1),
}


def available() -> tuple[str, ...]:
    return tuple(sorted(set(_REGISTRY)))


def resolve(name: str = PROFILE_QWEN38_D256_E5M2):
    """Return (page_layout, mixhq_strategy) instances for ``name``."""
    try:
        layout_cls, mixhq_cls = _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown Qwen profile: {name!r}; available={available()}") from exc
    return layout_cls(), mixhq_cls()


def default_qwen38():
    """Default Qwen3.8 d256/e5m2 layout + MixHQ 3/2 strategy."""
    return resolve(PROFILE_QWEN38_D256_E5M2)
