"""Qwen3.8 d256 / E5M2 PageLayout (gates from former qwen_direct_early)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from kvserve.profiles.qwen.mixhq_head_3_2_v1 import FULL_LAYERS


@dataclass(frozen=True)
class Qwen38D256E5M2Layout:
    """PageLayout for Qwen3.8 full-attn KV pages (width=256, page=64, e5m2)."""

    width: int = 256
    page: int = 64
    tokens: int = 256
    group_pages: int = 4
    expected_layers: int = len(FULL_LAYERS)
    storage_dtype: str = "float8_e5m2"
    allowed_dtypes: Sequence[str] = (
        "torch.float8_e5m2",
        "torch.uint8",
    )
    allowed_cache_dtypes: Sequence[str] = (
        "fp8_e5m2",
        "float8_e5m2",
        "torch.float8_e5m2",
    )
    profile_label: str = "qwen-split-lc-v1"
    token_shapes: Sequence[tuple[int, ...]] = ((1, 256), (1, 64, 256))
    channel_shapes: Sequence[tuple[int, ...]] = ((1, 256, 64),)

    def order_for_shape(self, shape: Sequence[int]) -> str:
        t = tuple(shape)
        if t in self.token_shapes:
            return "token"
        if t in self.channel_shapes:
            return "channel"
        raise ValueError(f"Unexpected Qwen FP8 strides: {shape}")

    def validate_page_bytes(self, page_bytes: int) -> None:
        expected = self.page * self.width
        if page_bytes != expected:
            raise ValueError(f"Unexpected Qwen FP8 page bytes: {page_bytes} != {expected}")

    def validate_layers(self, k_layers: Sequence[int], v_layers: Sequence[int]) -> None:
        if list(k_layers) != list(v_layers):
            raise ValueError("Expected paired K/V layer ids")
        if len(k_layers) != self.expected_layers or set(k_layers) != set(FULL_LAYERS):
            raise ValueError(
                "Expected paired K/V views from the 12 Qwen full-attention layers "
                f"(FULL_LAYERS={FULL_LAYERS})"
            )


def make_layout_rows(num_pages: int = 4):
    """Test helper: Mooncake-style layout rows using authoritative FULL_LAYERS.

    Production assembly of these tuples belongs to sglang adapter (3.1.3).
    """
    layout = Qwen38D256E5M2Layout()
    rows = []
    for layer in FULL_LAYERS:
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
    for layer in FULL_LAYERS:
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
