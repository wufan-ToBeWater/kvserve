"""Minimal fake layout + MixHQ levels for codec-only smoke (3.1.1)."""
from __future__ import annotations

from kvserve.codec.layout import SimpleMixHQStrategy, SimplePageLayout

# 12 fake full-attn layer ids (not the real Qwen map)
FIXTURE_LAYERS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)


def fixture_layout() -> SimplePageLayout:
    return SimplePageLayout(
        width=256,
        page=64,
        tokens=256,
        group_pages=4,
        expected_layers=12,
        storage_dtype="float8_e5m2",
        profile_label="fixture-d256-e5m2",
    )


def fixture_mixhq() -> SimpleMixHQStrategy:
    return SimpleMixHQStrategy(
        name="fixture-mixhq-3-2",
        levels=(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2),
    )


def fixture_layout_rows(num_pages: int = 4):
    """Rows shaped like MooncakeLC layout tuples: (tag, part, layer, dtype, shape, page_bytes)."""
    layout = fixture_layout()
    rows = []
    for layer in FIXTURE_LAYERS:
        rows.append(
            (
                "main",
                "k",
                layer,
                "torch.float8_e5m2",
                (1, layout.width),
                layout.page * layout.width,
            )
        )
    for layer in FIXTURE_LAYERS:
        rows.append(
            (
                "main",
                "v",
                layer,
                "torch.float8_e5m2",
                (1, layout.width, layout.page),
                layout.page * layout.width,
            )
        )
    return rows, num_pages
