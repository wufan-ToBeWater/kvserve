# 11 · Qwen P/D 五文件：`codec/` vs `profiles/qwen/` 拆分

针对现交付：

`kvserve/adapters/pd/lc-overlay/` 下的

- `qwen_d256_service.py`
- `qwen_fused.py`
- `qwen_direct_early.py`
- `qwen_hadamard.py`
- `qwen_packed_symbols.py`

迁入独立包产品目录时，**一部分进 `codec/`，一部分进 `profiles/qwen/`**（`sglang/pd/` 另放框架钩子；本五文件几乎不含 Mooncake 挂载）。

---

## 0. 总原则

| 放 `codec/` | 放 `profiles/qwen/` |
|---|---|
| 与「任意满足某 PageLayout 的页」有关的压解步骤 | 与「Qwen3.8 这套模型/并行」有关的数表与门控 |
| so 加载、ctypes ABI、Hadamard/pack/LC/写回调用 | 层数、dtype 白名单、MixHQ 档、TP→head、profile 名、sign seed 策略 |
| 尽量不出现「必须 12 层 / 必须叫 Qwen」 | 换 GLM 时整目录可换掉 |

---

## 1. `qwen_hadamard.py`

| 内容 | 归属 | 原因 |
|---|---|---|
| 整个 `hadamard()`（FWHT） | **`codec/pd/python/`**（或 `codec/common/`） | 纯数值变换，与模型名无关 |
| （无） | profiles | 文件里没有 Qwen 表 |

---

## 2. `qwen_packed_symbols.py`

| 内容 | 归属 | 原因 |
|---|---|---|
| Triton `_pack` / `_unpack`、`PackedSymbols` 的编解码/校验逻辑 | **`codec/pd/python/`** | 对「MixHQ 符号流」的通用打包，不绑层号 |
| 「是否启用 packed 旁路、何时优于 baseline」若写成 Qwen 专用策略 | 可进 **`profiles/qwen/`** 开关项 | 现实现多半是通用 try；策略开关可挂 profile |

整体：主体进 **codec**。

---

## 3. `qwen_d256_service.py`

| 内容 | 归属 | 原因 |
|---|---|---|
| `ctypes` 结构体、`bind`/`check`、`NativeD256` | **`codec/pd/python/`** | 加载/调用 d256 三件套 |
| 加载 `libqwen-fused-page-base/pair/restore.so`、符号 `qwen_pack` 等 | **codec**（加载器）；路径改为包内 resource | ABI 属算子线 |
| 写死的 `256`（如 `pack_key_split` 的 width 实参） | 短期可留 codec（d256 线固有）；长期由 **layout.width** 传入 | 几何线绑定，不是「Qwen 业务表」 |
| `/capture/d256`、`QWEN_PD_D256_SERVICE`、`QWEN_D256_*` 命名 | **codec 配置/env 映射**；对外可改成 `KVSERVE_*` | 属运行时开关，不是 MixHQ 表 |
| （无层表/12 层） | — | 本文件几乎无 profile 数据 |

整体：**几乎全部进 codec**；不要进 `profiles/qwen`。

---

## 4. `qwen_fused.py`

| 内容 | 归属 | 原因 |
|---|---|---|
| `FusedMixHQ`：CDLL、`qwen_pack`/`qwen_restore`、与 d256 衔接 | **`codec/pd/python/`** | so 绑定与调用 |
| E5M2↔BF16 查找表（`fp8_bf16` / `bf16_fp8`） | **`codec/`**（dtype=e5m2 的前端辅助） | 跟 dtype 线走；若将来 E4M3，另做表或模板，不必进 qwen profile |
| `/capture/libqwen-*.so`、`QWEN_PD_CURRENT_PATH` | codec 加载/开关 | 同 d256_service |
| `frames.levels` / `frames.views` 的使用 | **调用约定在 codec**；**levels 数值来自 profile** | fused 只消费，不定义「第几层几档」 |

整体：**进 codec**；它读的 `levels` 由 profile 算好再传入。

---

## 5. `qwen_direct_early.py`（要拆得最开）

### → `profiles/qwen/`（模型策略 / 门控数据）

| 内容 | 说明 |
|---|---|
| `WIDTH = TOKENS = 256`、`PAGE = 64`、`GROUP_PAGES` 作为 **Qwen 默认 layout 常量** | 写入 `PageLayout` / `qwen38_d256_e5m2` profile，而不是 codec 全局写死（codec 只校验「传入的 layout」） |
| `cache_dtype` 仅允许 `fp8_e5m2` | Qwen 现役 dtype 策略 |
| `page_bytes == PAGE * WIDTH`、允许的 `shape`→`token`/`channel` | **本 profile 接受的布局集合** |
| `len(layers)==12`、K/V 层对一致 | Qwen full-attn 层集合 |
| `format in ("fp8","mixhq")`、TP2/TP4 文案 | 与现 Qwen P/D profile 绑定 |
| 对 `MIXHQ_PROFILE`、`kv_head_for_rank`、`levels_for_head`、`sign_seed` 的选用 | 策略在 profile；表本身已在 `qwen_mixhq_profile.py` → 同目录 |
| profile 名字符串如 `qwen-split-lc-v1`、`qwen-d256-fused` | 缓存/线版本命名空间 |

### → `codec/pd/python/`（编排引擎，吃 Layout + Profile）

| 内容 | 说明 |
|---|---|
| `SplitFrames` 主流程：staging arena、按 indices pack/restore、组帧、checksum、调 fused/d256 | 「有 layout 就能跑」的引擎 |
| 调用 `hadamard`、`FusedMixHQ`/`NativeD256`、`PackedSymbols` | 算子编排 |
| `align`、`digest`、wire 容量、`_encode_d256` / writeback 路径 | 协议实现细节（线格式若多模型共用可留 codec；若仅 Qwen 帧头可标成 `wire_v1_qwen` 由 profile 选实现） |
| 与 `runtime.encode_stream_abi` 等协作 | 通用运行时接口 |

### 拆法示意

```text
现 qwen_direct_early.py
    │
    ├─ profiles/qwen/
    │     layout_qwen38_d256_e5m2.py   # 256/64/e5m2/12层/允许 shapes
    │     (+ qwen_mixhq_profile.py)    # 档位与 TP→head
    │
    └─ codec/pd/python/
          split_frames.py              # 原 SplitFrames，改为 inject layout+profile
          (+ hadamard / d256_service / fused / packed_symbols)
```

---

## 6. 总览表（五文件）

| 文件 | 主要进 `codec/` | 主要进 `profiles/qwen/` |
|---|---|---|
| `qwen_hadamard.py` | 全部 | 无 |
| `qwen_packed_symbols.py` | 全部（主体） | 可选：是否启用的策略开关 |
| `qwen_d256_service.py` | 全部（加载器+NativeD256） | 无（宽 256 属 d256 算子线/layout 字段，不是业务表） |
| `qwen_fused.py` | 全部（绑定+E5M2 LUT） | 无（levels 由外部 profile 注入） |
| `qwen_direct_early.py` | 编排引擎 `SplitFrames` 流程 | 几何常量、dtype/层数/shape 门控、MixHQ/TP/sign、profile 名 |

---

## 7. 迁入后命名建议

- 进 **codec** 后宜改名：`native_d256.py`、`fused_mixhq.py`、`split_frames.py`、`hadamard.py`、`packed_symbols.py`。  
- 进 **profiles/qwen** 的保持模型语义：`layout_*.py`、`mixhq_*.py`。

## 8. 实施顺序：允许先 codec（3.1.1），再 profiles（3.1.2）

**可行。** 不必与 3.1.2 同一迭代；但 codec 侧必须先留下 **可注入的 Layout/Profile 接口**，否则引擎会继续硬编码 Qwen。

### 8.1 本阶段（3.1.1 · 只做 codec）

| 项 | 说明 |
|---|---|
| 迁入 | hadamard / packed_symbols / d256_service / fused + `SplitFrames` **引擎**；四 HIP + d256 so + **现路径仍要的 legacy fused/writeback** + **整棵** lc67 源 |
| 接口 | Layout / MixHQ levels 的 **Protocol**；`SplitFrames(runtime, layout, mixhq, …)` |
| 门控 | 常量改读 layout/profile；**暂不**建 `profiles/qwen/` |
| 自测 | 夹具假 layout+levels；**D1** 需 DTK；**D3** 页级需 GPU+fp8（见文档 10 Done 分级） |
| 不做 | 不迁 `qwen_mixhq_profile.py`；不要求正式 Qwen `verify_codec` |
| Runtime | 从 `LCBuffers` 抽：含 **`chain`**、`_call`、stream ABI、`raw`/`wire`；LC 符号来自 **pair/restore**（或改写 meta 的 lc-build）；勿迁 `MooncakeLC` |
| so / env | 去 `/capture`；`QWEN_PD_*` 星座改为 ctor 开关 + 映射表；`KVSERVE_OLD_LC_META_PATH` 等改为包内 |
| wire | `align` / `extra` / LC 长前缀 / chunk / `ROOM_BIT` → codec `wire_v1` |
| Triton | 无 Triton 时跳过 packed |

### 8.2 下一阶段（3.1.2 · profiles/qwen）

| 项 | 说明 |
|---|---|
| 迁入 | `qwen_mixhq_profile.py` + `direct_early` 几何/dtype/层数/shape/TP/sign/profile 名 |
| 接线 | 实现 3.1.1 的 Protocol；替换夹具为真实 Qwen profile |
| 验收 | 再联 harness / `verify_codec`（见文档 10 §3.1.4） |

### 8.3 调用方

`kvserve.py`（sglang/pd）仍 `SplitFrames(...)` → 属 **3.1.3**；codec 先行阶段可保留旧 import 或薄兼容层。

**一句话：** 先把 so 绑定 + Hadamard + pack + SplitFrames 引擎 + 注入接口放进 codec；Qwen 的 256/64/E5M2/12 层/MixHQ·TP·sign 放到 **随后的 3.1.2**；两阶段之间用夹具，不用假 profile 冒充正式 Qwen 表。
