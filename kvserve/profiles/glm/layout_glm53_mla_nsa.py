"""GLM-5.3-Flash MLA/NSA page geometry (the P/D payload KVServe has to compress).

Every number below is derived from the GLM SGLang fork shipped in
`sglang-model` (branch `sglang_glm_ep`), not guessed from `config.json`:

* per-token width -- `model_executor/model_runner_kv_cache_mixin.py::
  calculate_mla_kv_cache_dim()`, NSA branch, `kv_cache_dtype == float8_e4m3fn`,
  DCU, `nsa_*_backend in {flashmla_auto, flashmla_kv}`, `qk_rope_head_dim == 0`:

      kv_lora_rank + kv_lora_rank // 128 * 4 + 64 * sizeof(bf16)
      = 512        + 16                        + 128  = 656 bytes/token

* segment order -- `layers/attention/nsa/quant_k_cache.py::
  _quantize_k_cache_ref()`, whose result is documented as
  `dv + num_tiles * 4 + elem * (d - dv)`:

      [ latent  dv=512 fp8_e4m3 ][ scales 4 x fp32 = 16 B ][ rope slot ]

  GLM sets `qk_rope_head_dim = 0`, so the rope slot is never written by the
  model; the buffer is `torch.zeros`, so those 128 B stay zero for the life of
  the allocation. That is 19.5% of every main-KV page which costs wire bytes but
  carries no information -- the first thing the codec can drop.

* which layers own a page -- `text_config.linear_attn_config.full_attn_layers`.
  45 layers total, 11 full-attention (3, 7, 11, ... 43) and 34 KDA layers. Only
  the 11 full-attention layers appear in `kv_args.kv_data_ptrs`; KDA state is
  transferred as `StateType.MAMBA` slots, not as pages.

Nothing here assumes the Qwen d256 layout: GLM has ONE packed MLA buffer per
layer (no K/V split) and its page row is 64 x 656 B, not 64 x 256 fp8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# text_config.linear_attn_config.full_attn_layers for iter_0033200_fixclamp_HF_int4
GLM53_FULL_ATTN_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43)
GLM53_KDA_LAYERS = (
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22,
    24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44,
)

# quant block used by the NSA fp8 k-cache quantizer (`quant_block_size`).
QUANT_BLOCK = 128
# `rope_storage_dtype` in NSATokenToKVPool: rope is always stored in bf16.
ROPE_ITEM_BYTES = 2


@dataclass(frozen=True)
class Segment:
    """A byte range inside one token of the packed MLA page row."""

    name: str
    offset: int
    size: int
    dtype: str

    @property
    def end(self) -> int:
        return self.offset + self.size


def _segments(kv_lora_rank: int, rope_slot_bytes: int) -> tuple[Segment, ...]:
    scale_bytes = kv_lora_rank // QUANT_BLOCK * 4
    out = [
        Segment("latent", 0, kv_lora_rank, "float8_e4m3fn"),
        Segment("scale", kv_lora_rank, scale_bytes, "float32"),
    ]
    if rope_slot_bytes:
        out.append(
            Segment("rope", kv_lora_rank + scale_bytes, rope_slot_bytes, "bfloat16")
        )
    return tuple(out)


@dataclass(frozen=True)
class Glm53MlaNsaLayout:
    """`PageLayout`-compatible geometry for GLM-5.3-Flash main KV.

    `width` stays in *elements* of `storage_dtype` (fp8 == 1 byte), so the
    `PageLayout` contract used by the Qwen front still holds; the byte structure
    inside a token is exposed through `segments` / `payload_slice`.
    """

    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 0
    head_dim: int = 256
    page: int = 64
    full_attn_layers: Sequence[int] = GLM53_FULL_ATTN_LAYERS
    storage_dtype: str = "float8_e4m3fn"
    profile_label: str = "glm53-flash-mla-nsa-v1"
    # GLM never splits K/V, so the "group" granularity of Qwen's MixHQ does not
    # exist; one page is one frame unit.
    group_pages: int = 1

    # ---- derived geometry -------------------------------------------------

    @property
    def rope_slot_bytes(self) -> int:
        """Trailing slot reserved for rope.

        DCU NSA fp8 adds a fixed 64-bf16 pad when `qk_rope_head_dim == 0`; with a
        real rope dim it is `qk_rope_head_dim * 2`. Both cases are handled.
        """
        if self.qk_rope_head_dim:
            return self.qk_rope_head_dim * ROPE_ITEM_BYTES
        return 64 * ROPE_ITEM_BYTES

    @property
    def segments(self) -> tuple[Segment, ...]:
        return _segments(self.kv_lora_rank, self.rope_slot_bytes)

    @property
    def width(self) -> int:
        """Bytes (== fp8 elements) per token."""
        return self.segments[-1].end

    @property
    def tokens(self) -> int:
        return self.page

    @property
    def expected_layers(self) -> int:
        return len(self.full_attn_layers)

    @property
    def storage_dtype_name(self) -> str:
        return self.storage_dtype

    @property
    def pad_bytes(self) -> int:
        """Bytes per token the model never writes (the rope slot)."""
        return self.rope_slot_bytes if not self.qk_rope_head_dim else 0

    @property
    def payload_bytes(self) -> int:
        """Informative bytes per token (everything except the never-written slot)."""
        return self.width - self.pad_bytes

    @property
    def page_bytes(self) -> int:
        return self.page * self.width

    @property
    def page_payload_bytes(self) -> int:
        return self.page * self.payload_bytes

    @property
    def allowed_dtypes(self) -> Sequence[str]:
        return ("torch.float8_e4m3fn", "torch.float8_e4m3fnuz", "torch.uint8")

    @property
    def allowed_cache_dtypes(self) -> Sequence[str]:
        return (
            "fp8_e4m3",
            "float8_e4m3",
            "float8_e4m3fn",
            "torch.float8_e4m3fn",
        )

    # ---- PageLayout protocol ---------------------------------------------

    def order_for_shape(self, shape: Sequence[int]) -> str:
        """MLA keeps one packed row per token, so there is only one order."""
        tail = tuple(shape)
        if tail == (self.width,) or tail == (1, self.width):
            return "token"
        raise ValueError(
            f"Unexpected GLM MLA page strides {tail}; expected ({self.width},))"
        )

    def validate_page_bytes(self, page_bytes: int) -> None:
        if page_bytes != self.page_bytes:
            raise ValueError(
                f"GLM MLA page must be {self.page_bytes} B "
                f"({self.page} tokens x {self.width} B), got {page_bytes}"
            )

    def validate_layers(
        self, k_layers: Sequence[int], v_layers: Sequence[int] | None = None
    ) -> None:
        layers = list(k_layers)
        if v_layers is not None and list(v_layers) != layers:
            raise ValueError("GLM MLA has a single packed buffer per layer; no K/V split")
        if layers != list(self.full_attn_layers):
            raise ValueError(
                "GLM full-attention layers %s do not match the profile %s"
                % (layers, list(self.full_attn_layers))
            )

    # ---- budgets ---------------------------------------------------------

    def bytes_per_token_payload(self) -> float:
        return float(self.payload_bytes)

    def wire_bytes(self, pages: int) -> int:
        """Payload bytes for `pages` pages over all full-attention layers."""
        return pages * self.page_payload_bytes * self.expected_layers

    def raw_bytes(self, pages: int) -> int:
        """Bytes the same pages occupy in HBM / on today's wire."""
        return pages * self.page_bytes * self.expected_layers

    def budget(self, pages: int) -> dict:
        raw = self.raw_bytes(pages)
        payload = self.wire_bytes(pages)
        return {
            "pages": pages,
            "layers": self.expected_layers,
            "raw_bytes": raw,
            "payload_bytes": payload,
            "pad_bytes": raw - payload,
            "pad_saving": (raw / payload) if payload else 1.0,
        }


def glm53_layout_from_hf_config(config: dict) -> Glm53MlaNsaLayout:
    """Build the layout from a `config.json` dict.

    Used instead of trusting the constants so the same module works for the
    INT8 sibling, for a future `qk_rope_head_dim != 0` checkpoint, and for a
    different full-attention layer list.
    """
    text = config.get("text_config", config)
    linear = text.get("linear_attn_config") or {}
    full = linear.get("full_attn_layers")
    if not full:
        raise ValueError("config.json has no linear_attn_config.full_attn_layers")

    kv_lora_rank = int(text["kv_lora_rank"])
    if kv_lora_rank % QUANT_BLOCK:
        raise ValueError(
            f"kv_lora_rank {kv_lora_rank} is not a multiple of {QUANT_BLOCK}; "
            "the NSA fp8 quantizer requires it"
        )
    qk_rope = int(text.get("qk_rope_head_dim") or 0)

    return Glm53MlaNsaLayout(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope,
        head_dim=int(text.get("head_dim") or 0),
        full_attn_layers=tuple(int(x) for x in full),
    )
