#!/usr/bin/env python3
"""3.1.3 structural check: enable hooks, profile plan, LC meta (no GPU)."""
from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PKG = ROOT / "kvserve" / "sglang"


def _must_exist(*parts: str) -> Path:
    path = PKG.joinpath(*parts)
    if not path.exists():
        raise AssertionError(f"missing {path}")
    return path


def _assert_no_flat_qwen_imports(root: Path) -> None:
    pat = re.compile(r"^(?:from|import)\s+qwen_\w+", re.M)
    bad = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if pat.search(text):
            bad.append(str(path.relative_to(root)))
    if bad:
        raise AssertionError(f"flat qwen_* imports remain: {bad}")


def _assert_no_flat_int4_state(root: Path) -> None:
    pat = re.compile(r"^(?:from|import)\s+int4_state\b", re.M)
    bad = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if pat.search(text):
            bad.append(str(path.relative_to(root)))
    if bad:
        raise AssertionError(f"flat int4_state imports remain: {bad}")


def main() -> int:
    import json

    from kvserve.codec.loader import default_lc_meta_path
    from kvserve.profiles.qwen import default_qwen38
    from kvserve.sglang import (
        ENV_ENABLE,
        ENV_SHIMS,
        apply_lc_defaults,
        disable,
        enable,
        refresh_pd_runtime_env,
        resolve_profile_plan,
        status,
    )
    from kvserve.sglang import hooks as hooks_mod
    from kvserve.sglang.hooks import install_finder
    from kvserve.sglang.pd.hc_control import hc_control_path, hc_control_root
    from kvserve.sglang.plugin import load as plugin_load

    layout, mixhq = default_qwen38()
    assert layout.profile_label == "qwen-split-lc-v1"
    assert mixhq.name == "mixhq-head-3-2-v1"

    _assert_no_flat_qwen_imports(PKG)
    _assert_no_flat_int4_state(PKG)

    mooncake_lc = _must_exist("pd", "mooncake_lc.py").read_text(encoding="utf-8")
    assert "distribute_qsa_many" in mooncake_lc
    assert "self.qsa_int4" in mooncake_lc
    assert "CodecSession" in mooncake_lc
    assert "class LCBuffers" not in mooncake_lc

    # --- LC meta default (Release-compatible packaged path) ---
    meta = default_lc_meta_path()
    assert meta.is_file(), meta
    meta_obj = json.loads(meta.read_text(encoding="utf-8"))
    assert meta_obj["library"] == "liblc_runtime_opt.so"
    assert meta_obj["algorithms"]["TUPL8_1 BIT_8 RZE_2"] == 2753602
    assert (meta.parent / meta_obj["library"]).is_file()
    # session.py prefers packaged lc-build meta before d256 pair
    session_src = (ROOT / "kvserve" / "codec" / "session.py").read_text(encoding="utf-8")
    assert "packaged_meta = native_root() / \"lc-build\" / \"lc_opt_meta.json\"" in session_src
    for key in ("KVSERVE_LC_META_PATH", "KVSERVE_OLD_LC_META_PATH", "KVSERVE_LC_LIB"):
        os.environ.pop(key, None)
    lc_report = apply_lc_defaults()
    assert lc_report.get("lc_meta_source") == "packaged-lc-build"
    assert Path(lc_report["lc_meta"]) == meta

    # --- profile plan ---
    plan = resolve_profile_plan("mixhq-qsa-pipeline")
    assert plan.conn == "conn" and plan.qsa_pool == "plain"
    plan = resolve_profile_plan("mixhq-qsa-frame48")
    assert plan.conn == "conn-next" and plan.qsa_pool == "plain"
    plan = resolve_profile_plan("fp8-direct")
    assert plan.conn == "conn" and plan.qsa_pool == "off"
    os.environ["QWEN_BENCH_SORTED_SCATTER"] = "1"
    plan = resolve_profile_plan("mixhq-qsa-pipeline")
    assert plan.qsa_pool == "sorted"
    os.environ.pop("QWEN_BENCH_SORTED_SCATTER", None)

    # --- enable hooks without sglang ---
    os.environ.pop(ENV_ENABLE, None)
    os.environ[ENV_SHIMS] = "0"
    disable(detail="check-reset")

    # Clear Release-parity knobs so enable() setdefaults can be observed.
    for key in list(os.environ):
        if key.startswith(
            (
                "QWEN_PD_",
                "KVSERVE_",
                "QWEN_BENCH_",
                "QWEN_D256_",
                "SGLANG_DISAGGREGATION_",
            )
        ):
            os.environ.pop(key, None)

    st = enable(
        force=True,
        arm="lc",
        profile="mixhq-qsa-frame48",
        shims=False,
    )
    assert st.enabled
    assert st.overlay.get("plan.conn") == "conn-next"
    assert st.overlay.get("plan.qsa_pool") == "plain"
    assert "lc_meta" in st.overlay
    assert "hook.mooncake.conn" in st.overlay
    assert "conn-next" in st.overlay["hook.mooncake.conn"]
    assert install_finder() in sys.meta_path
    assert "sglang.srt.disaggregation.mooncake.conn" in hooks_mod.targets()
    assert os.environ.get("QWEN_PD_LC") == "1"
    assert os.environ.get("QWEN_PD_INT4_GDN") == "1"
    # frame48 Release override: PIPELINE=ab (not generic on)
    assert os.environ.get("QWEN_PD_LC_PIPELINE") == "ab"
    assert os.environ.get("QWEN_PD_LC_WRITEBACK") == "1"
    assert os.environ.get("QWEN_PD_CURRENT_PATH") == "1"
    assert os.environ.get("QWEN_PD_D256_SERVICE") == "on"

    for key in list(os.environ):
        if key.startswith(
            (
                "QWEN_PD_",
                "KVSERVE_",
                "QWEN_BENCH_",
                "QWEN_D256_",
                "SGLANG_DISAGGREGATION_",
            )
        ):
            os.environ.pop(key, None)
    st = enable(force=True, arm="lc", profile="mixhq-qsa-pipeline", shims=True)
    assert st.overlay.get("plan.qsa_pool") == "plain"
    assert "hook.shim.qsa_kv_pool" in st.overlay or "shim.qsa_kv_pool" in st.overlay
    assert os.environ.get("QWEN_PD_LC") == "1"
    assert os.environ.get("QWEN_PD_LC_PIPELINE") == "on"
    assert os.environ.get("QWEN_PD_SPLIT") == "mixhq"

    for key in ("QWEN_PD_LC", "QWEN_PD_INT4_GDN", "QWEN_PD_LC_PIPELINE", "KVSERVE_SPLIT"):
        os.environ.pop(key, None)
    st = enable(force=True, arm="raw", profile="fp8-qsa-raw", shims=False)
    assert os.environ.get("QWEN_PD_LC") == "0"
    assert os.environ.get("QWEN_PD_LC_PIPELINE") == "off"
    assert os.environ.get("KVSERVE_SPLIT") == "fp8"

    from kvserve.sglang.enable import apply_arm_runtime_env

    for key in list(os.environ):
        if key.startswith(("QWEN_PD_", "KVSERVE_", "QWEN_BENCH_", "QWEN_D256_")):
            os.environ.pop(key, None)
    apply_arm_runtime_env("lc", "fp8-direct")
    assert os.environ.get("QWEN_PD_SPLIT") == "fp8"
    assert os.environ.get("KVSERVE_SPLIT") == "fp8"
    assert os.environ.get("QWEN_PD_CALIBRATE") == "1"
    assert os.environ.get("QWEN_PD_LC") == "1"

    for key in list(os.environ):
        if key.startswith(("QWEN_PD_", "KVSERVE_", "QWEN_BENCH_", "QWEN_D256_", "SGLANG_DISAGGREGATION_", "QWEN_KV_")):
            os.environ.pop(key, None)
    apply_arm_runtime_env("lc", "mixhq-qsa-frame48")
    assert os.environ.get("QWEN_PD_LC_PIPELINE") == "ab"
    assert os.environ.get("QWEN_PD_D256_SERVICE") == "on"
    assert os.environ.get("KVSERVE_D256_SERVICE") == "on"
    assert os.environ.get("QWEN_D256_PAGE_BASE") == "1"
    assert os.environ.get("QWEN_BENCH_QSA_DEDUP") == "ab"
    assert os.environ.get("QWEN_PD_SPLIT") == "mixhq"
    # Release parity: trace defaults on via QWEN_BENCH_TRACE.
    assert os.environ.get("QWEN_PD_LC_TRACE") == "1"
    assert os.environ.get("KVSERVE_LC_TRACE") == "1"

    # Decode role forces pipeline=off (Release launch_worker.sh).
    for key in list(os.environ):
        if key.startswith(("QWEN_PD_", "KVSERVE_", "QWEN_BENCH_", "QWEN_D256_", "QWEN_KV_")):
            os.environ.pop(key, None)
    os.environ["KVSERVE_PD_ROLE"] = "decode"
    apply_arm_runtime_env("lc", "mixhq-qsa-frame48")
    assert os.environ.get("QWEN_PD_LC_PIPELINE") == "off"
    assert os.environ.get("KVSERVE_LC_PIPELINE") == "off"
    os.environ.pop("KVSERVE_PD_ROLE", None)

    # fp8-direct cannot use the MixHQ two-slot pipeline.
    for key in list(os.environ):
        if key.startswith(("QWEN_PD_", "KVSERVE_", "QWEN_BENCH_", "QWEN_D256_", "QWEN_KV_")):
            os.environ.pop(key, None)
    apply_arm_runtime_env("lc", "fp8-direct")
    assert os.environ.get("QWEN_PD_LC_PIPELINE") == "off"

    # Import-time freeze must be gone: runtime paths read env via accessors.
    lc_src = (PKG / "pd" / "mooncake_lc.py").read_text(encoding="utf-8")
    assert "def _env_pipeline" in lc_src and "def _env_trace_frame" in lc_src
    assert "def refresh_runtime_env" in lc_src
    assert "if pipeline != \"off\"" in lc_src
    assert "if PIPELINE != \"off\"" not in lc_src
    assert "trace = TRACE_FRAME and" not in lc_src
    qsa_src = (PKG / "pd" / "state" / "qsa_replica.py").read_text(encoding="utf-8")
    assert "def enabled()" in qsa_src and "return dedup_enabled()" in qsa_src
    assert "return dedup_requested(room)" in qsa_src
    # Strategy numbers must come from profiles, not hardcoded in transport.
    assert "from kvserve.profiles.qwen.aux_qsa import" in qsa_src
    aux_qsa = (ROOT / "kvserve" / "profiles" / "qwen" / "aux_qsa.py").read_text(encoding="utf-8")
    assert "class QSAInt4Policy" in aux_qsa and "class QSAReplicaPolicy" in aux_qsa
    tune_src = (PKG / "pd" / "_kv_tune_stub.py").read_text(encoding="utf-8")
    assert "def enabled()" in tune_src and "return enabled() and bool(" in tune_src
    # Nothing imported yet in this check env → refresh reports the no-op branch.
    assert refresh_pd_runtime_env()["refresh.mooncake_lc"] == "not-imported"

    # Already-imported mooncake_lc must be refreshed by enable()/callers.
    import types

    fake_name = "kvserve.sglang.pd.mooncake_lc"
    fake = types.ModuleType(fake_name)
    fake.refresh_runtime_env = lambda: {"pipeline": "on", "trace_frame": "True"}
    prev = sys.modules.get(fake_name)
    sys.modules[fake_name] = fake
    try:
        rep = refresh_pd_runtime_env()
        assert rep["refresh.mooncake_lc.pipeline"] == "on"
        assert rep["refresh.mooncake_lc.trace_frame"] == "True"
    finally:
        if prev is None:
            sys.modules.pop(fake_name, None)
        else:
            sys.modules[fake_name] = prev

    # Rebind helper must exist (stock mooncake/__init__ eagerly binds MooncakeKV*).
    enable_src = (PKG / "enable.py").read_text(encoding="utf-8")
    assert "_rebind_mooncake_kv_exports" in enable_src
    assert "MooncakeKVManager" in enable_src

    plugin_load()
    disable(detail="check-done-enable")
    os.environ.pop(ENV_SHIMS, None)

    for name in (
        "prefill.py",
        "decode.py",
        "conn-next.py",
        "kv_cache_configurator.py",
        "base-conn.py",
    ):
        _must_exist("shims", "hygon_0_5_18", "pd", name)

    root = hc_control_root()
    hc_control_path("coalesce-ms")

    for rel in (
        "enable.py",
        "hooks.py",
        "plugin.py",
        "__init__.py",
        "pd/mooncake_lc.py",
        "pd/mooncake/kvserve.py",
    ):
        py = PKG / rel
        ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    print("3.1.3 OK profile/hooks/lc_meta enable=", status())
    print("3.1.3 OK lc_meta=", meta)
    print("3.1.3 OK hc_control=", root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
