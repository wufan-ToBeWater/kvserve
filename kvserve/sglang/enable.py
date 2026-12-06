"""P/D adapter enable/disable (PLAN: installable switch, not bind-mount-only).

Correct process order::

    export KVSERVE_ENABLE=1
    export KVSERVE_PROFILE=mixhq-qsa-pipeline   # optional; drives conn-next / QSA pool
    python -c 'import kvserve.sglang; import sglang...'

``enable()`` installs a meta_path finder so later SGLang imports hit product
code, then eagerly overlays modules when ``sglang`` is already available.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from kvserve.sglang.hooks import (
    clear_targets,
    install_finder,
    set_target,
    targets as hook_targets,
    warn_if_already_imported,
)

log = logging.getLogger(__name__)

ENV_ENABLE = "KVSERVE_ENABLE"
ENV_ARM = "KVSERVE_ARM"  # off | lc | raw
ENV_PROFILE = "KVSERVE_PROFILE"
ENV_SHIMS = "KVSERVE_SHIMS"  # 1 (default) | 0 mooncake-only
ENV_PREFILL_FLUSH = "KVSERVE_PREFILL_FLUSH"
ENV_QSA_POOL = "KVSERVE_QSA_POOL"  # auto | 0 | 1 | plain | sorted
ENV_CONN = "KVSERVE_CONN"  # auto | conn | conn-next
ENV_GLM_LC = "KVSERVE_GLM_LC"  # 1: GLM fork takeover instead of the Qwen overlay

# launch_worker.sh profile → connector / qsa_kv_pool
_PROFILES_CONN_NEXT = frozenset({"fp8-qsa-raw", "mixhq-qsa-frame48"})
_PROFILES_QSA_POOL = frozenset(
    {"mixhq-qsa-pipeline", "mixhq-qsa-local", "fp8-qsa-raw", "mixhq-qsa-frame48"}
)

ConnVariant = Literal["conn", "conn-next"]
QsaPoolMode = Literal["off", "plain", "sorted"]

_STATE: dict[str, Any] = {
    "enabled": False,
    "arm": "off",
    "profile": "auto",
    "overlay": {},
}


@dataclass(frozen=True)
class EnableStatus:
    enabled: bool
    arm: str
    profile: str
    overlay: dict[str, str] = field(default_factory=dict)
    detail: str = ""


@dataclass(frozen=True)
class ProfilePlan:
    profile: str
    conn: ConnVariant
    qsa_pool: QsaPoolMode
    prefill_flush: bool


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _env_falsey(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("0", "false", "no", "off")


def is_enabled() -> bool:
    return bool(_STATE["enabled"])


def status() -> EnableStatus:
    return EnableStatus(
        enabled=bool(_STATE["enabled"]),
        arm=str(_STATE["arm"]),
        profile=str(_STATE["profile"]),
        overlay=dict(_STATE.get("overlay") or {}),
        detail=str(_STATE.get("detail") or ""),
    )


def _resolve_arm(arm: str | None) -> str:
    value = (arm if arm is not None else os.environ.get(ENV_ARM) or "lc").strip().lower()
    if value in ("0", "false", "no", "off", "disable", "disabled"):
        return "off"
    if value in ("1", "true", "yes", "on", "lc", "lossy", "mixhq"):
        return "lc"
    if value in ("raw",):
        return "raw"
    raise ValueError(f"Invalid {ENV_ARM}={value!r}; expected off|lc|raw")


def _should_enable(force: bool | None) -> bool:
    if force is True:
        return True
    if force is False:
        return False
    return _env_truthy(ENV_ENABLE)


def glm_mode() -> bool:
    """True when the GLM-5.3 fork takeover owns this process.

    Its ``prefill.py`` / ``decode.py`` are another generation than the Qwen fork,
    so the Qwen shims and the ``mooncake.conn`` overlay would replace working
    code with a mismatched one. In GLM mode neither is installed: the adapter
    only attaches the post-import takeover hooks.
    """
    return _env_truthy(ENV_GLM_LC)


def _should_install_shims(shims: bool | None) -> bool:
    if shims is True:
        return True
    if shims is False:
        return False
    if _env_falsey(ENV_SHIMS):
        return False
    return True


def install_glm_takeover() -> dict[str, str]:
    """Install the GLM takeover hooks and flatten the result into a report.

    Failures propagate: a half-installed takeover that fell back to raw KV
    transfer would look exactly like a compression regression at benchmark time.
    """
    from kvserve.sglang.pd.glm import takeover

    result = takeover.install()
    report: dict[str, str] = {"glm.mode": str(result.get("mode"))}
    for name in result.get("hooks") or []:
        report[f"glm.hook.{name}"] = "patched"
    eager = list(result.get("eager") or [])
    report["glm.eager"] = ",".join(eager) if eager else "none"
    return report


def _shim_pd_dir() -> Path:
    return Path(__file__).resolve().parent / "shims" / "hygon_0_5_18" / "pd"


def _state_dir() -> Path:
    return Path(__file__).resolve().parent / "pd" / "state"


def _mooncake_dir() -> Path:
    return Path(__file__).resolve().parent / "pd" / "mooncake"


# Profiles that get LC writeback / current-path flags in Release launch_worker.sh.
_WRITEBACK_PROFILES = frozenset(
    {
        "mixhq-lc-writeback",
        "mixhq-current-6555",
        "mixhq-qsa-pipeline",
        "mixhq-qsa-frame48",
    }
)
_CURRENT_PATH_PROFILES = frozenset(
    {
        "mixhq-current-6555",
        "mixhq-qsa-pipeline",
        "mixhq-qsa-frame48",
    }
)


def _setdefault_env(key: str, value: str, report: dict[str, str]) -> None:
    cur = os.environ.get(key)
    if cur is None or cur == "":
        os.environ[key] = value
        report[key] = f"default:{value}"
    else:
        report[key] = f"keep:{cur}"


def apply_arm_runtime_env(arm: str, profile: str | None = None) -> dict[str, str]:
    """Apply Release ``launch_worker.sh``-compatible LC/raw env defaults.

    Uses setdefault so explicit caller/env values win. Sets both ``KVSERVE_*``
    and legacy ``QWEN_PD_*`` names that ``pd_state`` / ``split_frames`` still read.

    Profile specializations (Release):
    - ``fp8-direct``: SPLIT=fp8 + CALIBRATE=1 (still LC arm / INT4 on)
    - ``mixhq-qsa-frame48``: PIPELINE=ab + D256 service + bench AB knobs
    """
    report: dict[str, str] = {}
    resolved_arm = _resolve_arm(arm)
    prof = (profile or os.environ.get(ENV_PROFILE) or "auto").strip() or "auto"
    if resolved_arm == "lc" and prof == "auto":
        prof = "mixhq-qsa-pipeline"
    if resolved_arm == "raw" and prof == "auto":
        prof = "fp8-qsa-raw"

    if resolved_arm == "raw":
        _setdefault_env("QWEN_PD_LC", "0", report)
        gdn = os.environ.get("QWEN_GDN_ONLY", "0").strip() or "0"
        _setdefault_env("QWEN_PD_INT4_GDN", gdn, report)
        _setdefault_env("QWEN_PD_LC_PIPELINE", "off", report)
        _setdefault_env("KVSERVE_LC_PIPELINE", "off", report)
        os.environ["KVSERVE_SPLIT"] = "fp8"
        report["KVSERVE_SPLIT"] = "set:fp8"
        _setdefault_env("QWEN_PD_SPLIT", "fp8", report)
        _setdefault_env("QWEN_BENCH_FINAL_MARKS", "1", report)
    elif resolved_arm == "lc":
        _setdefault_env("QWEN_PD_LC", "1", report)
        _setdefault_env("QWEN_PD_INT4_GDN", "1", report)
        _setdefault_env("QWEN_PD_SCHEDULE", "direct", report)
        _setdefault_env("KVSERVE_SCHEDULE", "direct", report)

        role = (os.environ.get("KVSERVE_PD_ROLE") or "").strip().lower()
        if role == "decode" and prof == "fp8-direct":
            pipeline = "off"
            report["pipeline_role"] = "decode:fp8-direct:off"
        elif role == "decode":
            # Two-slot staging is symmetric: MooncakeLC.handle_ready rejects a
            # "two-slots" message when the receiver has no second arena, and the
            # peer digest folds "-two-slots-v1" in per role, so Prefill=on +
            # Decode=off can never pair ("Incompatible KVServe LC peer").
            pipeline = os.environ.get("QWEN_BENCH_PIPELINE", "on").strip() or "on"
            report["pipeline_role"] = f"decode:{pipeline}"
        elif prof == "mixhq-qsa-frame48":
            # frame48 overrides generic pipeline=on with AB mode (Release L232).
            pipeline = os.environ.get("QWEN_BENCH_PIPELINE", "ab").strip() or "ab"
        elif prof == "fp8-direct":
            # LC pipeline requires split MixHQ; fp8-direct cannot use it.
            pipeline = "off"
            report["pipeline_role"] = "fp8-direct:off"
        else:
            pipeline = os.environ.get("QWEN_BENCH_PIPELINE", "on").strip() or "on"
        _setdefault_env("QWEN_PD_LC_PIPELINE", pipeline, report)
        _setdefault_env("KVSERVE_LC_PIPELINE", pipeline, report)

        # Release: QWEN_PD_LC_TRACE=${QWEN_BENCH_TRACE:-1}
        trace = os.environ.get("QWEN_BENCH_TRACE", "1").strip() or "1"
        _setdefault_env("QWEN_PD_LC_TRACE", trace, report)
        _setdefault_env("KVSERVE_LC_TRACE", trace, report)
        if (os.environ.get("KVSERVE_PD_COALESCED") or "").strip() == "1":
            _setdefault_env("QWEN_KV_COMM_TRACE", "1", report)
            _setdefault_env("QWEN_KV_TUNE_AB", "1", report)

        if prof == "fp8-direct":
            # Release: QWEN_PD_SPLIT=fp8 + QWEN_PD_CALIBRATE=1 (still under LC overlay).
            if not (os.environ.get("KVSERVE_SPLIT") or os.environ.get("QWEN_PD_SPLIT")):
                os.environ["KVSERVE_SPLIT"] = "fp8"
                report["KVSERVE_SPLIT"] = "default:fp8"
            else:
                _setdefault_env(
                    "KVSERVE_SPLIT",
                    os.environ.get("QWEN_PD_SPLIT")
                    or os.environ.get("KVSERVE_SPLIT")
                    or "fp8",
                    report,
                )
            _setdefault_env(
                "QWEN_PD_SPLIT",
                os.environ.get("KVSERVE_SPLIT") or "fp8",
                report,
            )
            _setdefault_env("QWEN_PD_CALIBRATE", "1", report)
        else:
            if not (os.environ.get("KVSERVE_SPLIT") or os.environ.get("QWEN_PD_SPLIT")):
                os.environ["KVSERVE_SPLIT"] = "mixhq"
                report["KVSERVE_SPLIT"] = "default:mixhq"
            else:
                _setdefault_env(
                    "KVSERVE_SPLIT",
                    os.environ.get("QWEN_PD_SPLIT")
                    or os.environ.get("KVSERVE_SPLIT")
                    or "mixhq",
                    report,
                )
            _setdefault_env(
                "QWEN_PD_SPLIT",
                os.environ.get("KVSERVE_SPLIT") or "mixhq",
                report,
            )
            if prof in _WRITEBACK_PROFILES:
                _setdefault_env("QWEN_PD_LC_WRITEBACK", "1", report)
                _setdefault_env("KVSERVE_LC_WRITEBACK", "1", report)
            if prof in _CURRENT_PATH_PROFILES:
                _setdefault_env("QWEN_PD_CURRENT_PATH", "1", report)
                _setdefault_env("KVSERVE_CURRENT_PATH", "1", report)

        if prof == "mixhq-qsa-frame48":
            # Release L232–239: AB pipeline + D256 fused page path.
            _setdefault_env(
                "QWEN_BENCH_FRAME_MIB",
                os.environ.get("QWEN_BENCH_FRAME_MIB", "49") or "49",
                report,
            )
            _setdefault_env("QWEN_BENCH_FINAL_MARKS", "1", report)
            _setdefault_env("QWEN_BENCH_QSA_DEDUP", "ab", report)
            _setdefault_env("QWEN_BENCH_EARLY_RESTORE", "ab", report)
            _setdefault_env("QWEN_BENCH_PACKED_SYMBOLS", "ab", report)
            _setdefault_env("QWEN_BENCH_AUX_OVERLAP", "ab", report)
            _setdefault_env(
                "SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE", "1", report
            )
            # D256 fused page-base 路径在当前包内 .so 上会让 decode 侧 restore 内核置错
            # （KVTransferError: Invalid fused LC frame；restore.hip 的 error=1/2/3 校验），
            # 而编码端产出的帧与普通路径逐字节一致（KVSERVE_D256_PAIR_VERIFIED 通过），
            # 说明是 direct 内核入参语义不匹配。默认关闭以免一跑就 abort；
            # 需要复现 Release 的 D256 路径时显式设 KVSERVE_D256_SERVICE=on / QWEN_PD_D256_SERVICE=on。
            if (os.environ.get("KVSERVE_D256_SERVICE") or os.environ.get("QWEN_PD_D256_SERVICE") or "").strip() == "on":
                _setdefault_env("KVSERVE_D256_SERVICE", "on", report)
                _setdefault_env("QWEN_PD_D256_SERVICE", "on", report)
                _setdefault_env("KVSERVE_D256_PAGE_BASE", "1", report)
                _setdefault_env("QWEN_D256_PAGE_BASE", "1", report)
            else:
                log.info(
                    "KVServe frame48: D256 fused page-base disabled by default "
                    "(known kernel-ABI issue, see docs/1204/ACCEPT_P0-1_20261204.md §8.2); "
                    "set KVSERVE_D256_SERVICE=on to opt in"
                )

    report["arm"] = resolved_arm
    report["profile"] = prof
    return report


def refresh_pd_runtime_env() -> dict[str, str]:
    """Re-read import-time constants in already-imported pd modules.

    ``mooncake_lc`` keeps ``PIPELINE`` / ``TRACE_FRAME`` snapshots for external
    readers; runtime paths read env live, but refresh keeps the snapshots honest
    when ``enable()`` applies arm env after the module was imported.
    """
    report: dict[str, str] = {}
    mod = sys.modules.get("kvserve.sglang.pd.mooncake_lc")
    refresh = getattr(mod, "refresh_runtime_env", None) if mod is not None else None
    if callable(refresh):
        for key, value in refresh().items():
            report[f"refresh.mooncake_lc.{key}"] = str(value)
    else:
        report["refresh.mooncake_lc"] = "not-imported"
    return report


def resolve_profile_plan(
    profile: str | None = None,
    *,
    conn: str | None = None,
    qsa_pool: bool | str | None = None,
) -> ProfilePlan:
    """Map ``KVSERVE_PROFILE`` / overrides to connector + QSA pool (launch_worker)."""
    resolved = (profile if profile is not None else os.environ.get(ENV_PROFILE) or "auto")
    resolved = resolved.strip() or "auto"
    key = resolved.lower()

    conn_env = (conn if conn is not None else os.environ.get(ENV_CONN) or "auto").strip().lower()
    if conn_env in ("conn-next", "next"):
        conn_variant: ConnVariant = "conn-next"
    elif conn_env in ("conn", "default", "mooncake"):
        conn_variant = "conn"
    elif conn_env in ("auto", ""):
        conn_variant = "conn-next" if key in _PROFILES_CONN_NEXT else "conn"
    else:
        raise ValueError(f"Invalid {ENV_CONN}={conn_env!r}; expected auto|conn|conn-next")

    if qsa_pool is False or (isinstance(qsa_pool, str) and qsa_pool.strip().lower() in ("0", "off", "false", "no")):
        qsa_mode: QsaPoolMode = "off"
    elif qsa_pool is True or (isinstance(qsa_pool, str) and qsa_pool.strip().lower() in ("1", "plain", "on", "true", "yes")):
        qsa_mode = "plain"
    elif isinstance(qsa_pool, str) and qsa_pool.strip().lower() == "sorted":
        qsa_mode = "sorted"
    else:
        qsa_env = os.environ.get(ENV_QSA_POOL, "auto").strip().lower()
        if qsa_env in ("0", "off", "false", "no"):
            qsa_mode = "off"
        elif qsa_env == "sorted":
            qsa_mode = "sorted"
        elif qsa_env in ("1", "plain", "on", "true", "yes"):
            qsa_mode = "plain"
        elif qsa_env in ("auto", ""):
            if key in _PROFILES_QSA_POOL:
                sorted_env = os.environ.get("QWEN_BENCH_SORTED_SCATTER", "").strip()
                qsa_mode = "sorted" if sorted_env == "1" else "plain"
            else:
                qsa_mode = "off"
        else:
            raise ValueError(
                f"Invalid {ENV_QSA_POOL}={qsa_env!r}; expected auto|0|1|plain|sorted"
            )

    flush = _env_truthy(ENV_PREFILL_FLUSH) or _env_truthy("QWEN_4K_FLUSH_BEFORE_FORWARD")
    return ProfilePlan(
        profile=resolved,
        conn=conn_variant,
        qsa_pool=qsa_mode,
        prefill_flush=flush,
    )


def apply_lc_defaults() -> dict[str, str]:
    """Align LC resolution with Release meta-based path when env unset.

    Prefer packaged ``codec/pd/native/lc-build/lc_opt_meta.json`` (same layout as
    ``KVSERVE_OLD_LC_META_PATH=/output/lc_opt_meta.json`` in launch_worker).
    """
    report: dict[str, str] = {}
    if os.environ.get("KVSERVE_LC_META_PATH") or os.environ.get("KVSERVE_OLD_LC_META_PATH"):
        report["lc_meta"] = (
            os.environ.get("KVSERVE_LC_META_PATH")
            or os.environ.get("KVSERVE_OLD_LC_META_PATH")
            or ""
        )
        report["lc_meta_source"] = "env"
        return report
    if os.environ.get("KVSERVE_LC_LIB"):
        report["lc_lib"] = os.environ["KVSERVE_LC_LIB"]
        report["lc_meta_source"] = "KVSERVE_LC_LIB"
        return report
    try:
        from kvserve.codec.loader import native_root

        meta = native_root() / "lc-build" / "lc_opt_meta.json"
    except FileNotFoundError as exc:
        report["lc_meta_error"] = str(exc)
        return report
    if meta.is_file():
        os.environ["KVSERVE_LC_META_PATH"] = str(meta)
        report["lc_meta"] = str(meta)
        report["lc_meta_source"] = "packaged-lc-build"
    else:
        report["lc_meta_error"] = f"missing {meta}"
    return report


def _load_module_from_path(fullname: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(fullname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shim from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def _set_parent_attr(fullname: str, module: ModuleType) -> None:
    parent_name, _, attr = fullname.rpartition(".")
    if not parent_name:
        return
    try:
        parent = importlib.import_module(parent_name)
    except ImportError:
        return
    setattr(parent, attr, module)


def _register_hooks(plan: ProfilePlan, *, with_shims: bool) -> dict[str, str]:
    """Populate meta_path targets (works before sglang is importable)."""
    install_finder()
    clear_targets()
    report: dict[str, str] = {}

    mooncake = _mooncake_dir()
    for name in ("kvserve", "utils", "source_drain"):
        full = f"sglang.srt.disaggregation.mooncake.{name}"
        set_target(full, "pkg", f"kvserve.sglang.pd.mooncake.{name}")
        report[f"hook.mooncake.{name}"] = f"pkg:kvserve.sglang.pd.mooncake.{name}"

    if plan.conn == "conn-next":
        conn_path = _shim_pd_dir() / "conn-next.py"
        set_target("sglang.srt.disaggregation.mooncake.conn", "file", conn_path)
        report["hook.mooncake.conn"] = f"file:{conn_path}"
    else:
        set_target(
            "sglang.srt.disaggregation.mooncake.conn",
            "pkg",
            "kvserve.sglang.pd.mooncake.conn",
        )
        report["hook.mooncake.conn"] = "pkg:kvserve.sglang.pd.mooncake.conn"

    if with_shims:
        shim_dir = _shim_pd_dir()
        prefill = (
            "prefill_flush_before_forward.py" if plan.prefill_flush else "prefill.py"
        )
        file_map = {
            "sglang.srt.disaggregation.base.conn": shim_dir / "base-conn.py",
            "sglang.srt.disaggregation.utils": shim_dir / "utils.py",
            "sglang.srt.mem_cache.kv_cache_configurator": shim_dir
            / "kv_cache_configurator.py",
            "sglang.srt.disaggregation.prefill": shim_dir / prefill,
            "sglang.srt.disaggregation.decode": shim_dir / "decode.py",
        }
        if plan.qsa_pool == "sorted":
            file_map["sglang.srt.mem_cache.qsa_kv_pool"] = (
                _state_dir() / "qsa_kv_pool_sorted.py"
            )
        elif plan.qsa_pool == "plain":
            file_map["sglang.srt.mem_cache.qsa_kv_pool"] = _state_dir() / "qsa_kv_pool.py"

        for full, path in file_map.items():
            set_target(full, "file", path)
            key = "base.conn" if full.endswith("base.conn") else full.rsplit(".", 1)[-1]
            report[f"hook.shim.{key}"] = f"file:{path}"

    return report


_MOONCAKE_KV_EXPORTS = (
    "MooncakeKVBootstrapServer",
    "MooncakeKVManager",
    "MooncakeKVReceiver",
    "MooncakeKVSender",
)


def _rebind_mooncake_kv_exports(mooncake_pkg: ModuleType, conn_mod: ModuleType) -> dict[str, str]:
    """Stock ``mooncake/__init__.py`` eagerly binds KV classes from conn.

    After swapping ``sys.modules[...conn]``, those package attributes still point
    at stock classes unless rebound. ``get_kv_class()`` imports from the package.
    """
    report: dict[str, str] = {}
    for name in _MOONCAKE_KV_EXPORTS:
        if not hasattr(conn_mod, name):
            report["error"] = f"overlay conn missing {name}"
            return report
        setattr(mooncake_pkg, name, getattr(conn_mod, name))
        report[f"mooncake.{name}"] = f"{conn_mod.__name__}.{name}"
    return report


def install_mooncake_overlay(*, conn: ConnVariant = "conn") -> dict[str, str]:
    """Eagerly alias mooncake modules when ``sglang`` is importable."""
    report: dict[str, str] = {}
    ordered_pkg = ("kvserve", "utils", "source_drain")
    for name in ordered_pkg:
        report[f"mooncake.{name}"] = f"kvserve.sglang.pd.mooncake.{name}"
    if conn == "conn-next":
        report["mooncake.conn"] = f"file:{_shim_pd_dir() / 'conn-next.py'}"
    else:
        report["mooncake.conn"] = "kvserve.sglang.pd.mooncake.conn"

    try:
        mooncake_pkg = importlib.import_module("sglang.srt.disaggregation.mooncake")
    except ImportError as exc:
        report["error"] = f"sglang mooncake parent missing: {exc}"
        return report

    # Install authored glue before conn so conn's mooncake.kvserve imports resolve.
    for name in ordered_pkg:
        prod = importlib.import_module(f"kvserve.sglang.pd.mooncake.{name}")
        full = f"sglang.srt.disaggregation.mooncake.{name}"
        sys.modules[full] = prod
        setattr(mooncake_pkg, name, prod)
        report[f"mooncake.{name}"] = full

    conn_full = "sglang.srt.disaggregation.mooncake.conn"
    if conn == "conn-next":
        path = _shim_pd_dir() / "conn-next.py"
        module = _load_module_from_path(conn_full, path)
    else:
        module = importlib.import_module("kvserve.sglang.pd.mooncake.conn")
        sys.modules[conn_full] = module
    setattr(mooncake_pkg, "conn", module)
    report["mooncake.conn"] = conn_full
    report.update(_rebind_mooncake_kv_exports(mooncake_pkg, module))
    return report

def _shim_report_key(fullname: str) -> str:
    if fullname.endswith("base.conn"):
        return "shim.base.conn"
    return f"shim.{fullname.rsplit('.', 1)[-1]}"


def _rebind_disaggregation_mode(report: dict[str, str]) -> None:
    """Keep one ``DisaggregationMode`` Enum identity across shim + stock imports.

    ``common.conn`` (and mooncake) bind ``DisaggregationMode`` at import time.
    If stock ``utils`` was imported first, later shim ``DisaggregationMode.DECODE``
    fails ``is``/``==`` checks in ``BaseKVManager`` ("Unsupported DisaggregationMode").
    """
    utils = sys.modules.get("sglang.srt.disaggregation.utils")
    mode = getattr(utils, "DisaggregationMode", None) if utils is not None else None
    if mode is None:
        return
    targets = (
        "sglang.srt.disaggregation.common.conn",
        "sglang.srt.disaggregation.base.conn",
        "sglang.srt.disaggregation.mooncake.conn",
        "sglang.srt.disaggregation.decode",
        "sglang.srt.disaggregation.prefill",
        "kvserve.sglang.pd.mooncake.conn",
        "kvserve.sglang.pd.mooncake_lc",
    )
    for name in targets:
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "DisaggregationMode"):
            continue
        if getattr(mod, "DisaggregationMode") is mode:
            continue
        setattr(mod, "DisaggregationMode", mode)
        report[f"rebind.DisaggregationMode.{name.rsplit('.', 1)[-1]}"] = name


def install_disagg_shims(*, plan: ProfilePlan | None = None) -> dict[str, str]:
    """Eagerly overlay hygon P/D forks when ``sglang`` is importable."""
    plan = plan or resolve_profile_plan()
    report: dict[str, str] = {}
    shim_dir = _shim_pd_dir()
    prefill_name = (
        "prefill_flush_before_forward.py" if plan.prefill_flush else "prefill.py"
    )

    # utils first: base/decode/prefill import DisaggregationMode from it.
    planned: list[tuple[str, Path]] = [
        ("sglang.srt.disaggregation.utils", shim_dir / "utils.py"),
        ("sglang.srt.disaggregation.base.conn", shim_dir / "base-conn.py"),
        (
            "sglang.srt.mem_cache.kv_cache_configurator",
            shim_dir / "kv_cache_configurator.py",
        ),
        ("sglang.srt.disaggregation.prefill", shim_dir / prefill_name),
        ("sglang.srt.disaggregation.decode", shim_dir / "decode.py"),
    ]
    if plan.qsa_pool == "sorted":
        planned.append(
            ("sglang.srt.mem_cache.qsa_kv_pool", _state_dir() / "qsa_kv_pool_sorted.py")
        )
    elif plan.qsa_pool == "plain":
        planned.append(
            ("sglang.srt.mem_cache.qsa_kv_pool", _state_dir() / "qsa_kv_pool.py")
        )

    for fullname, path in planned:
        report[_shim_report_key(fullname)] = f"file:{path}"
        if not path.is_file():
            report["error"] = f"shim missing: {path}"
            return report

    try:
        importlib.import_module("sglang.srt.disaggregation")
    except ImportError as exc:
        report["error"] = f"sglang disaggregation missing: {exc}"
        return report

    for fullname, path in planned:
        module = _load_module_from_path(fullname, path)
        _set_parent_attr(fullname, module)
        report[_shim_report_key(fullname)] = fullname
    _rebind_disaggregation_mode(report)
    return report


def enable(
    *,
    force: bool | None = None,
    arm: str | None = None,
    profile: str | None = None,
    shims: bool | None = None,
    qsa_pool: bool | str | None = None,
    conn: str | None = None,
) -> EnableStatus:
    """Enable KVServe P/D adapter when allowed by env or ``force=True``.

    Steps: LC meta defaults → profile plan → meta_path hooks → eager overlay.
    Prefer importing ``kvserve.sglang`` before any ``sglang`` P/D modules.
    """
    if not _should_enable(force):
        _STATE.update(
            enabled=False,
            arm="off",
            profile=(profile or os.environ.get(ENV_PROFILE) or "auto"),
            overlay={},
            detail=f"{ENV_ENABLE} not set; adapter idle",
        )
        log.info("KVSERVE_ENABLE skipped (set %s=1 or enable(force=True))", ENV_ENABLE)
        return status()

    if glm_mode():
        return _enable_glm(arm=arm, profile=profile)

    resolved_arm = _resolve_arm(arm)
    if resolved_arm == "off":
        return disable(detail=f"{ENV_ARM}=off")

    plan = resolve_profile_plan(profile, conn=conn, qsa_pool=qsa_pool)
    with_shims = _should_install_shims(shims)

    # Release launch_worker LC/raw flags (pd_state / split_frames / mooncake_lc).
    arm_env = apply_arm_runtime_env(resolved_arm, plan.profile)

    overlay: dict[str, str] = {}
    overlay.update(apply_lc_defaults())
    for key, value in arm_env.items():
        overlay[f"env.{key}"] = value
    # Refresh already-imported pd modules so PIPELINE/TRACE snapshots match env.
    overlay.update(refresh_pd_runtime_env())
    overlay["plan.profile"] = plan.profile
    overlay["plan.conn"] = plan.conn
    overlay["plan.qsa_pool"] = plan.qsa_pool
    overlay.update(_register_hooks(plan, with_shims=with_shims))

    watched = list(hook_targets())
    late = warn_if_already_imported(watched)
    if late:
        overlay["late_import_warning"] = ",".join(late)

    # Shims before mooncake: mooncake/common.conn bind DisaggregationMode at
    # import time and must see the shim Enum (same identity as decode/prefill).
    if with_shims:
        overlay.update(install_disagg_shims(plan=plan))
    mooncake_report = install_mooncake_overlay(conn=plan.conn)
    overlay.update(mooncake_report)
    _rebind_disaggregation_mode(overlay)

    detail = f"enabled conn={plan.conn} qsa_pool={plan.qsa_pool}"
    if "error" in overlay:
        detail = overlay["error"]
        log.warning(
            "KVSERVE_ENABLE: %s (hooks active; MooncakeLC importable from kvserve.sglang.pd)",
            detail,
        )
    elif late:
        detail = f"{detail}; LATE_IMPORT={overlay['late_import_warning']}"

    _STATE.update(
        enabled=True,
        arm=resolved_arm,
        profile=plan.profile,
        overlay=overlay,
        detail=detail,
    )
    log.info(
        "KVSERVE_ENABLE on arm=%s profile=%s conn=%s qsa_pool=%s lc=%s",
        resolved_arm,
        plan.profile,
        plan.conn,
        plan.qsa_pool,
        overlay.get("lc_meta") or overlay.get("lc_lib") or "unset",
    )
    return status()


def _enable_glm(*, arm: str | None = None, profile: str | None = None) -> EnableStatus:
    """GLM-5.3-Flash path: takeover hooks only, no Qwen overlay or shims.

    ``install_glm_takeover`` is inert unless ``KVSERVE_GLM_LC=1``; reaching here
    means it is set, and then a missing seam raises instead of degrading to a
    raw transfer.
    """
    resolved_arm = _resolve_arm(arm)
    if resolved_arm == "off":
        return disable(detail=f"{ENV_ARM}=off (glm)")
    if resolved_arm == "raw":
        raise ValueError(f"{ENV_GLM_LC}=1 drives the LC transport; use {ENV_ARM}=lc")

    prof = (profile or os.environ.get(ENV_PROFILE) or "glm").strip() or "glm"
    overlay: dict[str, str] = {}
    overlay.update(apply_lc_defaults())
    overlay.update(install_glm_takeover())
    overlay["plan.profile"] = prof

    _STATE.update(
        enabled=True,
        arm=resolved_arm,
        profile=prof,
        overlay=overlay,
        detail=f"enabled glm profile={prof}",
    )
    log.info(
        "KVSERVE_ENABLE on glm arm=%s profile=%s hooks=%s eager=%s",
        resolved_arm,
        prof,
        len([k for k in overlay if k.startswith("glm.hook.")]),
        overlay.get("glm.eager"),
    )
    return status()


def disable(*, detail: str = "disabled") -> EnableStatus:
    clear_targets()
    _STATE.update(enabled=False, arm="off", overlay={}, detail=detail)
    log.info("KVSERVE_ENABLE off (%s)", detail)
    return status()
