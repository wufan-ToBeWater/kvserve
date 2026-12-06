"""Injectable page geometry and MixHQ strategy protocols (profiles implement these)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable


def normalize_storage_dtype_name(name: str) -> str:
    """Map cache/dtype aliases to a torch attribute name (e.g. float8_e5m2)."""
    key = name.strip().removeprefix("torch.")
    aliases = {
        "fp8_e5m2": "float8_e5m2",
        "float8_e5m2": "float8_e5m2",
        "fp8_e4m3": "float8_e4m3fn",
        "fp8_e4m3fn": "float8_e4m3fn",
        "float8_e4m3": "float8_e4m3fn",
        "float8_e4m3fn": "float8_e4m3fn",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported storage dtype: {name}")
    return aliases[key]


def torch_storage_dtype(layout) -> "torch.dtype":
    """Resolve layout.storage_dtype to a torch floating dtype."""
    import torch

    attr = normalize_storage_dtype_name(getattr(layout, "storage_dtype", "float8_e5m2"))
    if not hasattr(torch, attr):
        raise ValueError(f"torch has no dtype {attr}")
    return getattr(torch, attr)


@runtime_checkable
class PageLayout(Protocol):
    """Geometry / dtype / layer gate supplied by a model profile (or a codec fixture)."""

    width: int
    page: int
    tokens: int  # usually == width for d256
    group_pages: int
    expected_layers: int
    storage_dtype: str  # e.g. float8_e5m2 / fp8_e5m2
    allowed_dtypes: Sequence[str]
    allowed_cache_dtypes: Sequence[str]
    profile_label: str

    def order_for_shape(self, shape: Sequence[int]) -> str:
        """Return 'token' or 'channel' for a page tensor shape."""

    def validate_page_bytes(self, page_bytes: int) -> None:
        ...

    def validate_layers(self, k_layers: Sequence[int], v_layers: Sequence[int]) -> None:
        ...


@runtime_checkable
class MixHQStrategy(Protocol):
    """Per-model MixHQ levels / TP head / sign seed (Qwen table lands in 3.1.2)."""

    name: str

    def kv_head_for_rank(self, rank: int, tp_size: int) -> int:
        ...

    def levels_for_head(self, layers: Sequence[int], head: int) -> Sequence[int]:
        ...

    def sign_seed(self, layer: int, head: int) -> int:
        ...


@dataclass(frozen=True)
class SimplePageLayout:
    """Concrete layout used by fixtures and as a reference implementation."""

    width: int = 256
    page: int = 64
    tokens: int = 256
    group_pages: int = 4
    expected_layers: int = 12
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
    profile_label: str = "fixture-layout"
    token_shapes: Sequence[tuple[int, ...]] = ((1, 256), (1, 64, 256))
    channel_shapes: Sequence[tuple[int, ...]] = ((1, 256, 64),)

    def order_for_shape(self, shape: Sequence[int]) -> str:
        t = tuple(shape)
        if t in self.token_shapes:
            return "token"
        if t in self.channel_shapes:
            return "channel"
        raise ValueError(f"Unexpected page strides: {shape}")

    def validate_page_bytes(self, page_bytes: int) -> None:
        expected = self.page * self.width
        if page_bytes != expected:
            raise ValueError(f"Unexpected page bytes: {page_bytes} != {expected}")

    def validate_layers(self, k_layers: Sequence[int], v_layers: Sequence[int]) -> None:
        if list(k_layers) != list(v_layers) or len(k_layers) != self.expected_layers:
            raise ValueError(
                f"Expected paired K/V views from {self.expected_layers} layers"
            )


@dataclass(frozen=True)
class SimpleMixHQStrategy:
    """Fixture MixHQ: constant levels, deterministic seeds. Not the real Qwen table."""

    name: str = "fixture-mixhq"
    levels: Sequence[int] = (3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2)
    head_divisor: int = 2  # tp2/tp4 → head 0/1 style

    def kv_head_for_rank(self, rank: int, tp_size: int) -> int:
        if tp_size not in (2, 4) or not 0 <= rank < tp_size:
            raise ValueError("fixture MixHQ expects TP2 or TP4")
        return rank // (tp_size // self.head_divisor)

    def levels_for_head(self, layers: Sequence[int], head: int) -> Sequence[int]:
        if head not in (0, 1) or len(layers) != len(self.levels):
            raise ValueError("fixture MixHQ layer/head mismatch")
        return tuple(self.levels)

    def sign_seed(self, layer: int, head: int) -> int:
        return 0xC0FEBABE ^ (layer << 16) ^ head
