"""Top-level shim: ``from qwen_mixhq_profile import …`` (Store / old overlays).

Authoritative implementation: ``kvserve.profiles.qwen.mixhq_head_3_2_v1``.
"""

from kvserve.profiles.qwen.mixhq_head_3_2_v1 import (  # noqa: F401
    FULL_LAYERS,
    HIGH_HEAD_BY_LAYER,
    HIGH_LEVELS,
    LOW_LEVELS,
    MIXHQ_PROFILE,
    QwenMixHQHead32V1,
    kv_head_for_rank,
    levels_for_head,
    sign_seed,
)
