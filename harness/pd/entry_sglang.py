#!/usr/bin/env python3
"""兼容入口：转调 :mod:`kvserve.boot.entry`（保留原有用法）。

    export KVSERVE_ENABLE=1
    export PYTHONPATH=/kvserve/harness/pd/boot:/kvserve
    python3 -m harness.pd.entry_sglang --model-path /model ...

未设置 ``KVSERVE_ENABLE`` 时与 ``sglang.launch_server`` 等价（原生路径）。
逻辑只在 :mod:`kvserve.boot.entry` 维护一份。
"""
from __future__ import annotations

import os
import sys


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from kvserve.boot.entry import main as boot_main

    # 旧入口语义：显式调用 = 启用 KVserve（容器里可能没有 KVSERVE_ENABLE）
    boot_main(force=True)


if __name__ == "__main__":
    main()
