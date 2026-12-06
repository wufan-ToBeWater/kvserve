"""``kvserve-launch``: enable the adapter, then run SGLang's own main.

Behaviour (matches the ``KVSERVE_ENABLE`` contract):

* ``KVSERVE_ENABLE`` **off/unset** → run stock SGLang, no kvserve imports beyond
  this package, no shims installed. The command is a drop-in replacement for
  ``python -m sglang.launch_server``.
* ``KVSERVE_ENABLE`` **on** → install the shims first (fails fast if the SGLang
  version does not match instead of silently degrading), then run SGLang.

All remaining CLI flags are passed through unchanged.
"""
from __future__ import annotations

import os
import runpy
import sys


def _repo_boot_dir() -> str | None:
    """Legacy repo layout: ``<repo>/harness/pd/boot`` next to this package."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../kvserve
    repo = os.path.dirname(here)
    boot = os.path.join(repo, "harness", "pd", "boot")
    return boot if os.path.isdir(boot) else None


def _prepare(force: bool = False) -> bool:
    """Return True when the adapter is active, False for a stock launch.

    ``force=True`` keeps the legacy contract of ``harness.pd.entry_sglang``:
    calling that module explicitly means "start with KVserve", so an unset
    ``KVSERVE_ENABLE`` is treated as on. ``kvserve-launch`` uses ``force=False``
    and follows the switch strictly.
    """
    from kvserve.boot import bootstrap

    if force:
        os.environ.setdefault("KVSERVE_ENABLE", "1")
    if not (force or bootstrap.should_install()):
        print("KVSERVE_ENTRY: KVSERVE_ENABLE off -> stock sglang", file=sys.stderr, flush=True)
        return False

    # Children may need sitecustomize on PYTHONPATH in the repo-mounted layout.
    boot = _repo_boot_dir()
    if boot:
        path = os.environ.get("PYTHONPATH", "")
        parts = [p for p in path.split(os.pathsep) if p]
        if boot not in parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([boot, *parts])
            if boot not in sys.path:
                sys.path.insert(0, boot)

    bootstrap.install(force=True)

    import kvserve.sglang as ks

    st = ks.status()
    print(f"KVSERVE_ENTRY: {st}", file=sys.stderr, flush=True)
    if not st.enabled:
        raise SystemExit("KVSERVE_ENTRY: adapter not enabled; refusing to start without KVserve")
    if not os.environ.get("SGLANG_KVSERVE_CONFIG") and not ks.glm_mode():
        print(
            "KVSERVE_ENTRY: SGLANG_KVSERVE_CONFIG unset -> compression stays off",
            file=sys.stderr,
            flush=True,
        )
    return True


def main(force: bool = False) -> None:
    sys.path.insert(0, os.getcwd())
    _prepare(force=force)
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
