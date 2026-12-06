#!/usr/bin/env python3
"""3.1.2 structural check: Qwen profiles + compat (no GPU required)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from kvserve.codec.layout import MixHQStrategy, PageLayout
    import kvserve
    from kvserve.profiles import SCENARIOS, get_profile

    assert kvserve.get_profile is get_profile
    assert kvserve.SCENARIOS == SCENARIOS
    from kvserve.profiles.qwen import (
        FULL_LAYERS,
        MIXHQ_PROFILE,
        default_qwen38,
        make_layout_rows,
        resolve,
    )
    from kvserve.profiles.qwen.aux_policy import AUX_POLICY, describe
    from kvserve.profiles.qwen.aux_int4 import GDN_INT4
    from kvserve.profiles.qwen.aux_qsa import QSA_INT4, QSA_REPLICA
    from kvserve.profiles.qwen.aux_state import AUX_STATE, STATE_KINDS
    import qwen_mixhq_profile as shim

    assert "ssd_l3" in SCENARIOS
    assert get_profile("pd")["kv_dtype"] == "fp8_e5m2"

    layout, mixhq = default_qwen38()
    assert isinstance(layout, PageLayout)
    assert isinstance(mixhq, MixHQStrategy)
    assert layout.expected_layers == 12
    assert layout.profile_label == "qwen-split-lc-v1"
    assert layout.storage_dtype == "float8_e5m2"
    assert mixhq.name == MIXHQ_PROFILE
    assert FULL_LAYERS == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)

    layout.validate_page_bytes(layout.page * layout.width)
    layout.validate_layers(FULL_LAYERS, FULL_LAYERS)
    try:
        layout.validate_layers(tuple(range(12)), tuple(range(12)))
        raise AssertionError("fixture layer ids must be rejected")
    except ValueError:
        pass

    head = mixhq.kv_head_for_rank(0, 2)
    levels = mixhq.levels_for_head(FULL_LAYERS, head)
    assert len(levels) == 12

    rows, pages = make_layout_rows(4)
    assert pages == 4 and len(rows) == 24
    assert {r[2] for r in rows} == set(FULL_LAYERS)
    assert 0 not in {r[2] for r in rows}

    assert shim.FULL_LAYERS == FULL_LAYERS
    assert shim.MIXHQ_PROFILE == MIXHQ_PROFILE
    assert shim.levels_for_head(list(FULL_LAYERS), 0) == tuple(levels)

    resolve("qwen38-d256-e5m2")
    assert AUX_POLICY["data_format"] == AUX_STATE.data_format == "qwen-pd-v1"
    assert AUX_POLICY["ple"] == "pass-through"
    assert AUX_POLICY["qsa"] == "int4" and AUX_POLICY["gdn"] == "int4"
    assert tuple(STATE_KINDS) == (
        "QWEN_PLE", "QWEN_QSA_RING", "QWEN_QSA_PAGES", "QWEN_QSA_FP8"
    )
    assert GDN_INT4.group == 128 and GDN_INT4.bits == 4
    assert QSA_INT4.group == 128 and QSA_INT4.block == 64
    assert QSA_REPLICA.world_size == 2 and QSA_REPLICA.dedup_mode == "ab"
    QSA_INT4.validate_page_words(256)
    try:
        QSA_INT4.validate_page_words(100)
        raise AssertionError("unaligned QSA page words must be rejected")
    except ValueError:
        pass
    manifest = describe()
    assert manifest["state"]["kinds"] == list(STATE_KINDS)
    assert manifest["qsa"]["label"] == QSA_INT4.label
    assert manifest["gdn"]["label"] == GDN_INT4.label

    for py in (ROOT / "kvserve" / "profiles").rglob("*.py"):
        ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    print("3.1.2 OK layout=", layout.profile_label)
    print("3.1.2 OK mixhq=", mixhq.name, "FULL_LAYERS[0:3]=", FULL_LAYERS[:3])
    print("3.1.2 OK scene=", SCENARIOS)
    print("3.1.2 OK compat qwen_mixhq_profile + register + aux split")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
