# 12 · 3.1.2 Qwen → `profiles/qwen/`：清单补全与重组方案

前置：文档 [10](10_pd_store_layout_and_migration.md) §3.1.1 Done（codec 先行）；五文件 codec/profiles 边界见 [11](11_qwen_pd_python_split.md)；边界总则见 [09](09_boundary_taxonomy.md)。

产品落地根：`…/KVServe_GLM-5.3-Flash/kvserve/`（包名 `kvserve`）。  
包路径约定（与 3.1.1 对齐）：源码在 `kvserve/profiles/qwen/` → `import kvserve.profiles.qwen…`（**不要**做成顶层裸 `profiles/` 包）。

---

## 0. 结论（先读）

1. 文档 10 §3.1.2 **原表方向对，但不能理解成「只这些文件、且整文件搬走」**。  
2. **主 KV 线（接 `SplitFrames`、替换 3.1.1 夹具）**：`qwen_mixhq_profile.py` + 原 `qwen_direct_early.py` 里的几何/门控 + 注册工厂；场景浅表见 §C（**勿塞进 qwen**）。  
3. **`qwen_direct_early.py` 禁止再整文件迁入 profiles**——编排引擎已在 `kvserve.codec.pd.python.split_frames`；3.1.2 只抽门控/常量并实现 `PageLayout` / `MixHQStrategy`。  
4. **`FULL_LAYERS` 权威在 MixHQ 表**；layout 的 `validate_layers` **对照**该集合，勿在 layout 再维护一份层号表。  
5. **aux 行要分类重组、可分期**；**未落 aux 文件不算 3.1.2 失败**。多数传输/Triton/线程池 → §3.1.3 / overlays；另见 `qwen_kv_tune.py`（§B）。  
6. **推荐本迭代只做 A+C**；B（aux）可先留策略骨架。  
7. 迁表时必须处理 **Store / 旧路径兼容**（§D）；并在 `pyproject.toml` 增加 **`[qwen]` extra**（**已落地**）。

---

## 1. 相对文档 10 原表：够不够？

| 项 | 判定 |
|---|---|
| 主 KV（注入 `SplitFrames`） | 核心：`adapters/common/qwen_mixhq_profile.py` + `direct_early` **门控片段** |
| 原表第三行 aux | 有，但 **可选/可分期**；多数 **不是** 纯 profile；**不做不算失败** |
| **遗漏（建议补进 3.1.2）** | 顶层 `scene_map`（勿进 qwen）；`profiles/qwen/register.py`；`[qwen]` extra；Store/旧 import 兼容层 |
| **明确不属于 3.1.2 整迁** | `MooncakeLC` / `lc-overlay/kvserve.py`、connector、QSA/GDN **传输与 Triton**、`qwen_kv_tune` 主体 → §3.1.3 / overlays |
| 完整 `verify_codec` | **§3.1.4**（本阶段最多正式 profile 的页级 smoke） |

---

## 2. 整迁还是分类重组？

**要分类重组，不要无脑整文件拷。**

| 源 | 怎么处理 |
|---|---|
| `qwen_mixhq_profile.py` | **几乎整文件进** `kvserve/profiles/qwen/`（可改名）；再包一层 `MixHQStrategy`；**权威持有 `FULL_LAYERS`** |
| `qwen_direct_early.py` | **只抽** WIDTH/PAGE/dtype/shape/`expected_layers`/静态 profile 名 → layout；**不**再拷 `SplitFrames` |
| `qwen_pd_state` / `int4_state` / `qwen_gdn_*` / `qwen_qsa_*` / `qsa_kv_pool*` | **拆**：策略进 profile（可骨架）；传输/Triton/编排进 sglang 或 overlays |
| `qwen_kv_tune.py` | **不要**整迁进 `profiles/qwen/aux_*`；见 §B |
| `kvserve/profiles.py` | → **`kvserve/profiles/scene_map.py`（顶层）**；**禁止**放进 `profiles/qwen/`（含 ssd/hbm 场景） |

---

## 3. 详细重组方案

### A. 本迭代必做（接上 3.1.1）

目标目录：

```text
kvserve/profiles/                 # import: kvserve.profiles
  __init__.py
  scene_map.py                    # 多场景浅表（非 qwen 专属）
  qwen/
    __init__.py
    layout_qwen38_d256_e5m2.py    # 实现 PageLayout
    mixhq_head_3_2_v1.py          # 表 + MixHQStrategy（含 FULL_LAYERS 权威）
    register.py                   # 注册名 → (layout, mixhq)
```

#### A.0 必须实现的 Protocol 字段清单（对齐 3.1.1 `kvserve.codec.layout`）

Qwen layout **至少**提供 `PageLayout`：

| 成员 | Qwen38 d256/e5m2 预期 |
|---|---|
| `width` / `page` / `tokens` / `group_pages` | 256 / 64 / 256 / 4 |
| `expected_layers` | `12`（`len(FULL_LAYERS)`） |
| `storage_dtype` | `"float8_e5m2"`（或等价别名，供 `torch_storage_dtype`） |
| `allowed_dtypes` | 如 `("torch.float8_e5m2", "torch.uint8")` |
| `allowed_cache_dtypes` | 如 `("fp8_e5m2", "float8_e5m2", "torch.float8_e5m2")` |
| `profile_label` | **静态**名，如 `qwen-split-lc-v1`（见下「静态 vs 运行时」） |
| `order_for_shape` | token: `(1,256)` / `(1,64,256)`；channel: `(1,256,64)` |
| `validate_page_bytes` | `== page * width` |
| `validate_layers(k, v)` | K/V 一致；长度 12；**`set(k) == set(FULL_LAYERS)`**（层表从 mixhq 模块读入，不在 layout 复制） |

Qwen MixHQ **至少**提供 `MixHQStrategy`：

| 成员 | 来源 |
|---|---|
| `name` | `MIXHQ_PROFILE`（如 `mixhq-head-3-2-v1`） |
| `kv_head_for_rank` | 现函数（TP∈{2,4}） |
| `levels_for_head` | 现函数（对照 `FULL_LAYERS` / `HIGH_HEAD_BY_LAYER`） |
| `sign_seed` | 现函数 |

**归属澄清（勿塞进 PageLayout）：**

| 概念 | 归属 |
|---|---|
| `FULL_LAYERS` / `HIGH_HEAD_BY_LAYER` / 档位 | **MixHQ 表权威**（`mixhq_head_3_2_v1`） |
| `format ∈ {fp8,mixhq}` | **`SplitOptions.format`**（codec），不是 layout 字段 |
| TP2/TP4 → head | **`MixHQStrategy.kv_head_for_rank`** |
| `qwen-d256-fused` + fused digest | **运行时**由 codec/`FusedMixHQ.digest` 拼进 `SplitFrames.profile`；profile 只保留静态命名空间，**不要**把 digest 写死进 layout |

#### A.1 `qwen_mixhq_profile.py` → `mixhq_head_3_2_v1.py`（近乎整表迁入）

迁入并保留语义：

- `MIXHQ_PROFILE` / `HIGH_LEVELS` / `LOW_LEVELS` / `HIGH_HEAD_BY_LAYER` / **`FULL_LAYERS`（权威）**
- `kv_head_for_rank` / `levels_for_head` / `sign_seed`

外包：`class QwenMixHQHead32V1` 实现 `MixHQStrategy`。

P/D 与 Store **共用此模块**；Store 阶段勿第二份拷贝。兼容见 §D。

#### A.2 原 `direct_early` 门控 → `layout_qwen38_d256_e5m2.py`

按 §A.0 填齐 Protocol；从原文件只抽几何/dtype/shape/静态名。  
`validate_layers` **import/对照** `FULL_LAYERS`（来自 mixhq 模块），禁止在 layout 内再写一份 `3,7,11,…`。

**不要进 profiles：** `SplitFrames` 流程、`align`/`digest`、wire、hadamard/fused/d256/packed（已在 codec）。

#### A.3 窄 Done（主 KV）+ smoke 用真层号

1. `SplitFrames(..., page_layout=qwen_layout, mixhq=qwen_mixhq)` 可替代 `codec/fixtures`。  
2. Smoke / 测试构造的 `layout_rows` 必须用 **`FULL_LAYERS` 真实层号**（如 3,7,…,47），**禁止**再用夹具 `0..11` 冒充正式 Qwen profile。  
3. **组 `layout_rows` 元组**（Mooncake 风格 `(tag, part, layer, dtype, shape, page_bytes)`）在生产路径属 **§3.1.3 adapter**；3.1.2 smoke 可在测试里手写同样形状的行，profile 只提供「期望层集合 + 几何」。  
4. 可选：正式 profile 页级 smoke（仍 **不** 要求完整 `verify_codec` → 3.1.4）。  
5. **不** `import sglang`。

---

### B. aux：拆开；未做不算失败

| 文件 | → profiles（策略） | → 非 profiles（§3.1.3 / overlays） |
|---|---|---|
| `qwen_pd_state.py` | state kind、`data_format=qwen-pd-v1`、int4/GDN **开关语义** | `register_*` / `transfer_*` / 块拼装 |
| `int4_state.py` | 「GDN temporal int4、GROUP=128」等标签 | Triton pack/unpack、runtime 绑定 |
| `qwen_gdn_early.py` | 几乎无表 | 线程池 / early restore → sglang |
| `qwen_qsa_int4.py` | QSA int4、GROUP/BLOCK 策略 | Triton 与传输 |
| `qwen_qsa_replica.py` | 是否启用 dedup | TP2 replica / 通信 → sglang |
| `qsa_kv_pool*` | 池几何/压缩比 **描述**（若有） | SGLang pool 补丁 → overlays/sglang |
| **`qwen_kv_tune.py`** | 若需：暴露「是否启用某 tune / tile 名」的 **开关项**（极薄） | **主体**（`GDN_TILE`/`QSA_TILE`/`active`、读 hc-control 等）→ overlays 或 sglang；**禁止**整文件塞进 `profiles/qwen/aux_*` |

主路径建议：先不做 aux 落盘；最多骨架：

```text
aux:
  ple / qsa / gdn: pass-through | int4 | (未实现则显式拒绝)
```

---

### C. 场景表、注册与 `[qwen]` extra

| 源 | 目标 | 说明 |
|---|---|---|
| `kvserve/profiles.py` | **`kvserve/profiles/scene_map.py`** | `pd` / `ssd_l3` / `hbm_cpu_offload` 等；**硬约束：勿放入 `profiles/qwen/`** |
| （新建） | `kvserve/profiles/qwen/register.py` | `name → (layout, mixhq)`，显式选用 / 将来 `profile=auto` |

**`pyproject.toml`（本阶段必须改）：**

- 增加 optional-dependency **`[qwen]`**（勾选安装 `kvserve.profiles.qwen`；与 PLAN / 文档 03 一致）。  
- **已落地**：`pyproject.toml` 含 `[project.optional-dependencies] qwen`，并 `py-modules = ["qwen_mixhq_profile"]` 顶层兼容 shim。  
- `package-data` 若有纯数据文件再补；Python 模块由 `packages.find` 收录即可。

---

### D. Store / 旧路径兼容（迁表必做）

现交付仍有多处扁平 import：

- P/D：`qwen_direct_early` → `from qwen_mixhq_profile import …`
- Store：`native_l3_linker.py`、`profile_factory.py`、`lc67_codec.py` → `qwen_mixhq_profile` / `FULL_LAYERS` / `levels_for_head` / `sign_seed`

**要求：**

1. 产品内权威模块：`kvserve.profiles.qwen.mixhq_head_3_2_v1`（名称以落地为准）。  
2. **兼容层（二选一或组合，实施时记清）：**  
   - 在产品包提供 `qwen_mixhq_profile` **薄 re-export**（或 `kvserve.compat.qwen_mixhq_profile`），导出原符号名，供未改完的 Store/FILE_MAP overlay 继续 `import`；或  
   - 在仍使用的 Release/`runs/*/lc-overlay` 侧改 import 指向新路径（改动面大，不推荐作为唯一手段）。  
3. **禁止**为 Store 再拷一份 MixHQ 层表。  
4. 旧 `/capture` + `PYTHONPATH=lc-overlay` 路径与 pip 包并行期间，以兼容层保证「一张表」。  
5. Store linker 全面迁入产品目录属 **阶段 B / §3.2**；3.1.2 只保证 **表模块可被双方引用**。

---

## 4. 与 3.1.1 / 3.1.3 / 3.1.4 的边界

```text
3.1.1 codec     ← 已完成：引擎 + Protocol + 夹具 + so
       ↓
3.1.2 profiles  ← 本文：正式 Qwen layout + MixHQ + register + scene_map + [qwen] + 兼容层
       ↓           （aux 策略可骨架；未做 aux 文件不算失败）
3.1.3 sglang    ← Mooncake / disagg / 状态传输；生产路径组装 layout_rows
       ↓
3.1.4 harness   ← verify_codec / E2E / raw·lc 用正式 profile 对齐现交付
```

`verify_codec` **不以 3.1.2 Done 为门禁**（纠正文档 10 早期「3.1.2+verify」并读歧义；以本文与现行 §3.1.2 Done 为准）。

---

## 5. 实施顺序建议

1. 迁 MixHQ 表 → `mixhq_head_3_2_v1` + `MixHQStrategy`；加 **兼容 re-export**（§D）。  
2. 新建 `layout_qwen38_d256_e5m2`（§A.0 字段齐全；`validate_layers` 对照 **`FULL_LAYERS` 权威**）。  
3. `register.py` + **`scene_map.py`（顶层，勿进 qwen）**；`pyproject` 增加 **`[qwen]`**。  
4. Smoke：正式 profile + **`layout_rows` 使用真实 `FULL_LAYERS` 层号**。  
5. （可选）aux 策略骨架；**不**搬 Triton/传输/`qwen_kv_tune` 主体。  
6. 文档 10 §3.1.2 Done 勾选后，再进 3.1.3。

**落地状态（产品根 `…/KVServe_GLM-5.3-Flash/kvserve/`）：** A+C 已完成；B 为 `aux_policy` 骨架；`check_profiles_312.py` + `smoke_profile_qwen.py`（mixhq/fp8，`FULL_LAYERS`）在 DCU 容器已通过。下一步 → §3.1.3。

---

## 6. 一句话

**3.1.2 = 用正式 Qwen 表实现 codec 的 Protocol 并注册，处理好 Store/旧 import 与 `[qwen]` extra；不是整文件搬 lc-overlay。** `FULL_LAYERS` 只在 MixHQ 表维护；smoke 必须用真层号；`scene_map` 留在 `profiles/` 顶层；`qwen_kv_tune` 与 aux 传输后置。
