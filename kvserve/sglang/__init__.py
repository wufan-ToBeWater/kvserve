"""SGLang adapter (P/D first): importable enable path for ``kvserve[sglang,qwen]``.

Side effect: if ``KVSERVE_ENABLE=1``, calling ``enable()`` on import installs the
product overlay + meta_path hooks (prefer this import before ``sglang``).
"""
from __future__ import annotations

from kvserve.sglang.enable import (
    ENV_ARM,
    ENV_CONN,
    ENV_ENABLE,
    ENV_GLM_LC,
    ENV_PROFILE,
    ENV_QSA_POOL,
    ENV_SHIMS,
    EnableStatus,
    ProfilePlan,
    apply_arm_runtime_env,
    apply_lc_defaults,
    disable,
    enable,
    glm_mode,
    install_disagg_shims,
    install_glm_takeover,
    install_mooncake_overlay,
    is_enabled,
    refresh_pd_runtime_env,
    resolve_profile_plan,
    status,
)

__all__ = [
    "ENV_ARM",
    "ENV_CONN",
    "ENV_ENABLE",
    "ENV_GLM_LC",
    "ENV_PROFILE",
    "ENV_QSA_POOL",
    "ENV_SHIMS",
    "EnableStatus",
    "ProfilePlan",
    "apply_arm_runtime_env",
    "apply_lc_defaults",
    "disable",
    "enable",
    "glm_mode",
    "install_disagg_shims",
    "install_glm_takeover",
    "install_mooncake_overlay",
    "is_enabled",
    "refresh_pd_runtime_env",
    "resolve_profile_plan",
    "status",
]

# Fallback registration path (docs/03): import kvserve.sglang with ENABLE=1.
enable()
