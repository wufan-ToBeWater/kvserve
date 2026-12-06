"""Pre-build tvm-ffi's torch dlpack addon before SGLang imports it.

``tvm_ffi`` JIT-builds ``libtorch_c_dlpack_addon_torchXY-<device>.so`` on first
import and caches it in ``~/.cache/tvm-ffi``. The build helper lives *inside*
the package, so importing it re-enters ``tvm_ffi.__init__`` and recurses — on a
fresh container (empty cache) that forks without bound, blows the memory
cgroup (cc1plus + 8 schedulers) and the server dies at startup.

Running the helper with ``TVM_FFI_DISABLE_TORCH_C_DLPACK=1`` set breaks the
cycle. This module must run *before* anything imports SGLang/tvm_ffi; the
container PYTHONPATH puts ``harness/pd/boot`` first for exactly that reason.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys


def ensure() -> None:
    if os.environ.get("TVM_FFI_DISABLE_TORCH_C_DLPACK", "0") == "1":
        return
    try:
        spec = importlib.util.find_spec("tvm_ffi")  # does not execute the module
    except (ImportError, ValueError):
        return
    if spec is None or not spec.origin:
        return

    from pathlib import Path

    build = Path(spec.origin).parent / "utils" / "_build_optional_torch_c_dlpack.py"
    if not build.is_file():
        return

    try:
        import torch
    except ImportError:
        return

    if not torch.cuda.is_available():
        device = "cpu"
    elif torch.version.hip is not None:
        device = "rocm"
    elif torch.version.cuda is not None:
        device = "cuda"
    else:
        return

    major, minor = torch.__version__.split(".")[:2]
    suffix = ".dll" if sys.platform.startswith("win") else ".so"
    libname = f"libtorch_c_dlpack_addon_torch{major}{minor}-{device}{suffix}"
    cache = Path(os.environ.get("TVM_FFI_CACHE_DIR", "~/.cache/tvm-ffi")).expanduser()
    if (cache / libname).exists():
        return

    args = [sys.executable, str(build), "--output-dir", str(cache), "--libname", libname]
    if device == "rocm":
        args.append("--build-with-rocm")
    elif device == "cuda":
        args.append("--build-with-cuda")
    env = dict(os.environ)
    env["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = "1"
    print(f"KVSERVE_BOOT: prebuilding {libname} into {cache}", file=sys.stderr, flush=True)
    try:
        done = subprocess.run(args, env=env, capture_output=True, timeout=900, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"KVSERVE_BOOT: tvm-ffi addon build skipped: {exc}", file=sys.stderr, flush=True)
        return
    if done.returncode != 0 or not (cache / libname).exists():
        tail = (done.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-4:]
        print(
            "KVSERVE_BOOT: tvm-ffi addon build failed; EnvTensorAllocator stays off: "
            + " | ".join(tail),
            file=sys.stderr,
            flush=True,
        )
