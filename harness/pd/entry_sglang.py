#!/usr/bin/env python3
"""Start ``sglang.launch_server`` **after** enabling the kvserve adapter.

``python -m sglang.launch_server`` imports SGLang before any kvserve hook exists;
this entry flips the order (docs/13 §4) and then runs SGLang's own main.

Usage (inside the DCU image, on the P or D node)::

    export KVSERVE_ENABLE=1
    export KVSERVE_PROFILE=mixhq-qsa-pipeline
    export KVSERVE_ARM=lc
    export SGLANG_KVSERVE_CONFIG=$KVSERVE/harness/pd/configs/split_mixhq.json
    export PYTHONPATH=$KVSERVE:$PYTHONPATH
    python3 -m harness.pd.entry_sglang --model-path /model ...

All remaining flags are passed through to ``sglang.launch_server``.
"""
from __future__ import annotations

import os
import runpy
import sys


def _prepare() -> None:
    # Usually already done by boot/sitecustomize.py; repeat only as a fallback.
    try:
        import kvserve_tvm_prebuild

        kvserve_tvm_prebuild.ensure()
    except Exception:  # noqa: BLE001 — best effort, SGLang warns on its own
        pass
    # Ensure spawn() children can find harness/pd/boot/sitecustomize.py even if
    # the container was created with PYTHONPATH=/kvserve only.
    boot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boot")
    if os.path.isdir(boot):
        path = os.environ.get("PYTHONPATH", "")
        parts = [p for p in path.split(os.pathsep) if p]
        if boot not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([boot, *parts])
            if boot not in sys.path:
                sys.path.insert(0, boot)

    import kvserve.sglang as ks

    if not ks.is_enabled():
        # Explicitly asked for this entry: enable rather than silently run raw.
        os.environ.setdefault("KVSERVE_ENABLE", "1")
        ks.enable(force=True)
        print(
            "KVSERVE_ENTRY: KVSERVE_ENABLE was unset; forced enable()",
            file=sys.stderr,
            flush=True,
        )

    st = ks.status()
    print(f"KVSERVE_ENTRY: {st}", file=sys.stderr, flush=True)
    if not st.enabled:
        raise SystemExit(
            "KVSERVE_ENTRY: adapter not enabled; refusing to start without KVserve"
        )
    if not os.environ.get("SGLANG_KVSERVE_CONFIG") and not ks.glm_mode():
        # Qwen split frames are driven by that config; the GLM arm is not.
        print(
            "KVSERVE_ENTRY: SGLANG_KVSERVE_CONFIG unset -> compression stays off",
            file=sys.stderr,
            flush=True,
        )


def main() -> None:
    sys.path.insert(0, os.getcwd())
    _prepare()
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
