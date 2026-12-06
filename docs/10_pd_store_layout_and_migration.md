# 10 · P/D 与 Store 目录细分 + 现交付迁移对照

本文回答三件事：

1. 现 `KVServe_DCU_Release/kvserve` 下 **native / operators / adapters** 中与 **P/D** 相关的目录树（文件级注释）；**Store 只列目录/顶层用途，不展开文件**。  
2. 产品源码是否应在 `codec/`、`sglang/` 下再分 **`pd/` / `store/`**（结论：**更好，推荐**）。  
3. 现交付路径 → 新产品目录的**拷贝落点**（**§3.1 先 P/D，§3.2 后 Store**）。

路径前缀：`../KVServe_DCU_Release/kvserve/`，下文写相对 `kvserve/`。

---

## 1. 是否在产品目录下再分 PD / Store？

**更好，推荐采用。**

| 做法 | 优点 | 注意 |
|---|---|---|
| `codec/`、`sglang/` 下再分 `pd/`、`store/`，其下再按功能分子目录 | 与现交付场景一致；P/D 先做、Store 后做时可分目录推进；共用 LC/FP8 前端仍可放 `codec/common/` | 共用前端（如 `libqwen-fused-page-base.so`）不要在 pd/store 各拷一份，用 `common` 或 pd 为权威、store 引用 |
| 只按六分顶层、不按场景分 | 目录更扁 | P/D 与 Store 文件混放，迁移与 shim 难拆 |

**推荐产品树（在 PLAN 顶层六分之上细化）：**

```text
<repo>/
├── codec/
│   ├── api/                      # 通用 encode/restore/probe、so 加载器
│   ├── common/                   # P/D 与 Store 共用：LC67 源、共用 FP8 front so/头
│   ├── pd/                       # P/D 专用压解核
│   │   ├── hip/                  # d256 HIP 源码
│   │   ├── native/               # d256 与备用 libqwen-*.so
│   │   └── python/               # 从 adapters 抽出的纯算子绑定（无 Mooncake）
│   └── store/                    # Store 专用压解核（二期可充实）
│       ├── hip/                  # 若有 Store 独有 HIP（多数 LC 在 common）
│       ├── native/               # liblc67-*.so 等
│       └── python/               # 页帧编解码胶水（无 linker/IO）
├── profiles/
│   ├── qwen/
│   └── glm/
├── sglang/
│   ├── shims/
│   │   ├── hygon_0_5_18/
│   │   └── sglang_model_glm/
│   ├── pd/                       # P/D：disagg / Mooncake hook、传输编排
│   └── store/                    # Store：linker 注册、external-linker 接线
├── overlays/
│   └── qwen/
├── harness/
├── reference/
├── pyproject.toml
└── docs/
```

---

## 2. 现交付：P/D 相关目录树（带功能注释）

### 2.1 `native/`（预编译库）

```text
native/
├── pd/                                    # P/D（及被 Store 复用的 FP8 前端）运行库
│   ├── d256/                              # 现役默认 D256 三件套目录
│   │   ├── libqwen-fused-page-base.so     # 融合读页 + Hadamard + MixHQ（P/D 与 Store 共用前端）
│   │   ├── libqwen-pair.so                # K/V 配对 LC 编码
│   │   └── libqwen-restore.so             # 融合解码 + 反量化 + 写回 FP8 页
│   ├── lc-build/                          # LC 运行时优化附属构建产物
│   │   ├── liblc_runtime_opt.so           # LC runtime 优化库
│   │   └── lc_opt_meta.json               # 上述库元数据
│   ├── libqwen-fused.so                   # 备用/旧 fused 路径
│   ├── libqwen-fused-base.so              # 备用 fused-base
│   ├── libqwen-encode-current.so          # 「current」编码库
│   ├── libqwen-restore-current.so         # 「current」恢复库
│   └── libqwen-writeback-base.so          # 写回基座库（旧/旁路路径）
└── store/                                 # 【Store】Store 专用预编译库目录（此处不展开文件）
                                           # 作用：liblc67-*、uring/IO、历史 P0/P1 等；运行时由 Store adapter 加载
```

### 2.2 `operators/`（源码）

```text
operators/
├── pd/                                    # P/D 现役算子源码树
│   └── d256/                              # head/width=256 的 P/D HIP 工程
│       ├── fused-page-base.hip            # 读页 + Hadamard + MixHQ 融合
│       ├── encode.hip                     # 并行 LC 编码 / 组帧
│       ├── encode-completion.hip          # 编码完成相关辅助 HIP
│       ├── restore.hip                    # 融合解码写回
│       ├── build.sh                       # 编译脚本（产出 native/pd/d256/*.so）
│       └── PROVENANCE.json                # 源与实测 so 的溯源/哈希
├── lc67/                                  # LC 公用源（P/D 帧与 Store 页帧都依赖；属 common 资产）
│   ├── include/                           # LC 公共头与组件/预处理器/校验器头
│   ├── lc-source/                         # LC 组件、预处理器、校验器源码树
│   ├── build.sh                           # 编 liblc67-* 等
│   ├── page_encode.hip / page_restore.hip / page_control.hip 等
│   ├── qwen-*.hip / model12-*.hip 等      # 与 Qwen 页/front 相关的演进 HIP
│   ├── PROVENANCE.json / UPSTREAM_...     # 溯源
│   └── *.build.log                        # 构建日志
└── team/                                  # 【旁路/历史】独立 P0/P1、d128、旧 v1、store_base 等
                                           # 作用：非现役默认 LC 产品路径 → 迁入 reference，不进必选 codec
```

### 2.3 `adapters/`（Python 胶水；P/D 展开，Store 只目录）

```text
adapters/
├── common/                                # P/D 与 Store 共用配置
│   └── qwen_mixhq_profile.py              # MixHQ 层/档位/TP→head 表（应进 profiles/qwen）
├── pd/                                    # P/D 适配与编排
│   ├── lc-overlay/                        # 挂到 SGLang disagg 的 overlay 模块集
│   │   ├── prefill.py                     # Prefill 侧 disagg/发送相关挂载逻辑
│   │   ├── decode.py                      # Decode 侧接收/写回相关挂载逻辑
│   │   ├── base-conn.py                   # disagg 连接基类/公共连接逻辑
│   │   ├── conn.py / conn-next.py         # 连接实现（含演进版）
│   │   ├── utils.py                       # overlay 公用工具
│   │   ├── kvserve.py                     # P/D 压缩传输编排（调 codec、组帧）
│   │   ├── kv_cache_configurator.py       # KV cache / 压缩相关配置落地
│   │   ├── qwen_d256_service.py           # ctypes 调 d256 三件套 so（算子服务门面）
│   │   ├── qwen_fused.py                  # fused 路径绑定/编排
│   │   ├── qwen_direct_early.py           # 页布局门控、SplitFrames、早路径编排
│   │   ├── qwen_hadamard.py               # Hadamard 相关 Python 侧逻辑
│   │   ├── qwen_packed_symbols.py         # 打包符号/布局辅助
│   │   ├── qwen_kv_ready.py               # KV 发送就绪判定
│   │   ├── qwen_kv_tune.py                # KV/压缩相关调参辅助
│   │   ├── qwen_pd_state.py               # P/D 辅助状态注册（GDN/QSA/PLE 等）
│   │   ├── qwen_gdn_early.py              # GDN 早路径/状态
│   │   ├── int4_state.py                  # INT4 辅助状态编解码/传输
│   │   ├── qwen_qsa_int4.py               # QSA INT4 相关
│   │   ├── qwen_qsa_replica.py            # QSA 副本/复制相关
│   │   ├── qsa_kv_pool.py                 # QSA KV 池
│   │   ├── qsa_kv_pool_sorted.py          # QSA KV 池（排序变体）
│   │   └── prefill_flush_before_forward.py # Prefill forward 前 flush 钩子
│   ├── mooncake-package/                  # Mooncake connector 包级补丁
│   │   ├── __init__.py
│   │   ├── conn.py                        # Mooncake 连接/传输补丁入口
│   │   ├── kvserve.py                     # connector 内压缩路径编排
│   │   ├── source_drain.py                # 源端 drain/排空相关
│   │   └── utils.py                       # Mooncake 包工具
│   ├── hc-control/                        # Prefill HC 等控制面小文件（非 overlays 内核树）
│   │   ├── mode.json / candidate-combo-mode.json / coalesce-ms
│   ├── kv_comm_stats.py                   # KV 通信统计
│   └── analyze-length-sweep.py            # 长度扫结果分析脚本（偏 harness）
└── store/                                 # 【Store】整目录：SSD/CPU linker、IO、LC 胶水、流水线等
                                           # 作用：external-linker 路径上 PUT/GET、恢复、与 liblc67/HBM/SSD 协作
                                           # 迁移时整目录按功能拆入 codec/store、sglang/store、profiles（不在此列文件）
```

`operators/lc67` 虽也被 Store 使用，但是 **P/D 与 Store 共用的 codec common**，不是「仅 Store」。

---

## 3. 现交付 → 产品目录：拷贝落点（按场景：先 P/D，后 Store）

约定：源路径相对 `KVServe_DCU_Release/kvserve/`；目标相对产品 `<repo>/`。  
**实施顺序：先做完 §3.1（P/D），再做 §3.2（Store）。** 两阶段清单分开，避免 Store 文件拖进 P/D 里程碑。

---

### 3.1 阶段 A — 仅 P/D（细）

本阶段目标：独立包上跑通 **Qwen P/D**（Codec 单测 + E2E + raw/lc）。**不要**迁 `adapters/store/`、`native/store/` 主清单（除下方「P/D 也依赖的共用 LC」）。

#### 3.1.1 P/D → `codec/`

| 源 | 目标 | 说明 |
|---|---|---|
| `operators/pd/d256/*` | `codec/pd/hip/` | P/D 现役 HIP（含 `build.sh`、`PROVENANCE.json`、`encode-completion.hip`） |
| `native/pd/d256/*.so` | `codec/pd/native/d256/` | **现役默认**三件套 so |
| `native/pd/libqwen-*.so`（非 d256 子目录） | `codec/pd/native/legacy/` | **纠正**：现 `FusedMixHQ`/`enable_d256` **仍会加载** fused-base + writeback（± current）；本阶段按「必须拷」处理，除非已重构为纯 NativeD256 |
| `native/pd/lc-build/*` | `codec/pd/native/lc-build/` 或 `reference/` | 附属；若用则 **改写** meta 内绝对路径；非 Store liblc67 |
| `operators/lc67/**` | `codec/common/lc67/` | **重编 d256 时** `build.sh` 用 `-I` 指向此处；pair/restore 的 LC 主体依赖 |
| `adapters/pd/lc-overlay/qwen_d256_service.py`、`qwen_fused.py`、`qwen_direct_early.py`、`qwen_hadamard.py`、`qwen_packed_symbols.py` | **本阶段只迁 codec 侧**：算子绑定/编排引擎 → `codec/pd/python/`；几何门控/MixHQ·层策略 **留给 3.1.2** | **细表见 [11](11_qwen_pd_python_split.md)**；允许先做 codec、后做 profiles（见下方「codec 先行」） |

##### 3.1.1 策略：允许 codec 先行（再 3.1.2）

**可行。** 本阶段目标是把 **`codec/` 目录内**资产与 Python 引擎就位；**不**要求本迭代建 `profiles/qwen/` 或迁 `qwen_mixhq_profile.py`。

约束（避免把 Qwen 表永久写死进 codec）：

1. 在 `codec/` 定义 **Layout / MixHQ 策略的接口**（`Protocol` / dataclass / 回调），`SplitFrames` **只吃注入对象**，不 `import profiles.qwen`。  
2. 页级 smoke 用 **codec 内测试夹具**（假 layout + 假 `levels`），**不是**正式 Qwen profile。  
3. `direct_early` 的门控常量：本阶段改为「构造参数 / 接口方法」；可暂留注释「待 3.1.2 抽出」，**禁止**作为 codec 全局硬编码长期保留。  
4. **真实** Qwen MixHQ/几何表、正式 `verify_codec` 对齐现交付 → **3.1.2（+ 必要时 3.1.4）**。

##### 3.1.1 实施前必读（方案缺口补全）

只做「文件拷贝」不够；**本阶段也不必绑死 3.1.2**。须补齐：

| # | 缺口 | 为何必要 | 建议做法 |
|---|---|---|---|
| 1 | **与 3.1.2 解耦，但要留注入点** | 现 `direct_early` 硬依赖 MixHQ；若整文件拷进 codec 会把 Qwen 表锁死 | codec 先行：引擎 + **Layout/Profile Protocol**；Qwen 实现放到 **3.1.2**；本阶段用夹具 smoke |
| 2 | **产品根目录与 import 名** | PLAN 目录是顶层 `codec/`，发行包名是 `kvserve` | **已定**：产品根 `…/KVServe_GLM-5.3-Flash/kvserve/`；Python 包 `kvserve.codec.*`；`package-data` 含 `pd/native/**` / hip / lc67 |
| 3 | **`/capture/...` 路径** | `d256_service`/`fused` 写死容器路径 | `importlib.resources` → `codec/pd/native/...`；`KVSERVE_NATIVE_DIR` 可覆盖 |
| 4 | **Runtime / CodecSession 表面比「stream ABI」更宽** | `SplitFrames`/`FusedMixHQ` 实际用：`encode/decode_stream_abi`、`device`、`raw`、`wire`、`lib.lc_max_compressed_size`、`_call`、`encode_device`/`decode_device`、`stream`、**`chain`** | 从 `LCBuffers` 抽出最小会话；**勿**整份 `MooncakeLC`；见下方「Runtime 清单」 |
| 5 | **`chain` + ALGORITHM 未写进清单** | `qwen_fused` writeback/restore 传 `runtime.chain`；`kvserve.py` 用固定 `ALGORITHM = "TUPL8_1 BIT_8 RZE_2"`（id 来自 `lc_opt_meta.json`） | CodecSession 加载/内嵌该 chain id（或改写后的包内 meta）；夹具 runtime 必须带 `.chain` |
| 6 | **`runtime.lib` 绑哪颗 so** | pair/restore **已导出** `lc_max_*` / `lc_*_device_stream`，无 Store `liblc67` 的 `DT_NEEDED` | 明确：会话 LC ABI 来自 **d256 pair 和/或 restore**（或 `lc-build`+重写 meta）；**不要**门禁 Store `liblc67-*.so` |
| 7 | **现役 d256 路径仍拉 legacy so（与「legacy 可选」冲突）** | `FusedMixHQ` 总是 `CDLL(fused[-base])`；`enable_d256` 前要 `enable_lc_writeback` → `writeback-base` 或 `restore-current`；`QWEN_PD_CURRENT_PATH` 还拉 encode/restore-current | **纠正门禁**：本阶段若走现有 Python 路径，**须拷并加载**至少 `libqwen-fused-base.so` + writeback 相关 legacy；或重构为 NativeD256 只依赖 page-base/pair/restore（工作量大，可二期） |
| 8 | **DTK 运行时（不只 hipcc）** | 预编译 so：`NEEDED libgalaxyhip.so.5`，`RUNPATH=/opt/dtk/...`；无 DTK 则 `CDLL` 失败 | Done 分级：import 可不靠 DTK；**打开 so / 页级 smoke** 需要 DTK 或正确 `LD_LIBRARY_PATH` |
| 9 | **环境变量星座 → API** | 现役需组合：`QWEN_PD_SPLIT=mixhq`、`CURRENT_PATH`、`LC_WRITEBACK`、`D256_SERVICE`、`SCHEDULE` 等 | codec API/ctor 显式开关；保留旧 env 映射表一份；另：`KVSERVE_OLD_LC_META_PATH`、`QWEN_PD_LC_ENCODE_LIB` 要迁成包内 meta + `KVSERVE_*` |
| 10 | **wire / 会话契约未单列** | `align(8)`、`extra` 8 元组、`wire[:8]` LC 长度前缀、chunk `16384`、`ROOM_BIT=1<<26`、可选 SHA `digest` | 写入 codec `wire_v1`（与 MixHQ 表无关）；夹具与引擎共用 |
| 11 | **HIP 重编范围** | `build.sh` 编 **四份** hip→三 so；`#include` 吃完整 lc67 TU（`qwen-opt67-tuned.hip`、`qwen-d256-packed.h`、`lc.h`…） | 迁 **整棵** `operators/lc67`；改 `-I`；四 hip 均必选；默认仍用预编译 so |
| 12 | **页级 smoke 前置** | ctor 要 CUDA stream / device tensor / `float8_e5m2`；无 GPU+fp8 torch 不能 roundtrip | Done **分级**（见下）；夹具可去掉 MixHQ 表，**去不掉** GPU/DTK |
| 13 | **依赖声明** | torch（含 fp8）、可选 triton；无 triton 跳过 packed | `pyproject.toml` 写明 |
| 14 | **完成定义** | 易「拷完」却不可用 | 见下方 Done |

**Runtime / CodecSession 最小表面（从 `LCBuffers` 抽，供 `SplitFrames`）：**

`device` · `stream` · `raw` · `wire` · `lib`（含 `lc_max_compressed_size`）· `encode_device` / `decode_device` · `encode_stream_abi` / `decode_stream_abi` · `_call(...)` · **`chain`**（ALGORITHM 对应 id）·（可选）`profile` 列表字段。  
LC 库选择：优先 d256 **pair/restore** 上的符号；若走 `lc-build/liblc_runtime_opt.so`，须 **重写** `lc_opt_meta.json` 内容器绝对路径。

**本阶段须拷的 native（纠正后）：**

| 优先级 | 路径 | 说明 |
|---|---|---|
| 必须 | `native/pd/d256/` 三件套 | 现役 d256 |
| 必须（走现有 fused 路径时） | `native/pd/libqwen-fused-base.so`、`libqwen-writeback-base.so`（及 CURRENT 时的 encode/restore-current、fused.so） | 现 Python 在 enable_d256 前就会加载 |
| 可选 | `native/pd/lc-build/` | 旁路 LC；meta 路径要改写 |
| 不要门禁 | `native/store/liblc67-*.so` | Store 阶段 |

**3.1.1 Done（分级，codec 先行）：**

| 级 | 标准 | 环境 |
|---|---|---|
| **D0 落盘** | `codec/pd/hip/`（含四 hip+`build.sh`）、`native/d256/`、按上表的 legacy、`common/lc67/` 整树；`build.sh` `-I` 已改；包结构/`kvserve.codec` import 通 | 任意 |
| **D1 加载** | 无 `/capture`；包内 loader 能 `CDLL` 打开 d256（+ 现路径所需 legacy） | **DTK / libgalaxyhip** |
| **D2 API** | hadamard / NativeD256 / FusedMixHQ / PackedSymbols（可跳过）/ SplitFrames 引擎 + Layout/Profile **Protocol** + CodecSession（含 `chain`）可 import；**不**依赖 `profiles/qwen` | 同 D1 若测 CDLL |
| **D3 夹具 smoke** | codec 内假 layout+levels，一次页级 encode→restore | **GPU + HIP torch fp8** + DTK |

本迭代至少 **D0+D2**；**D1/D3** 在有 DCU 节点上做。进 profiles 的门控未迁出不算失败，但注入点必须已有。不要求正式 Qwen `verify_codec`（→ 3.1.2 / 3.1.4）。

#### 3.1.2 P/D → `profiles/qwen/`（在 3.1.1 Done 之后）

| 源 | 目标 | 说明 |
|---|---|---|
| `adapters/common/qwen_mixhq_profile.py` | `profiles/qwen/` | P/D 与 Store 共用表；**近乎整迁** + `MixHQStrategy` 包装 |
| `qwen_direct_early.py` 中的 WIDTH/PAGE/层数/dtype/shape 门控、profile 名、MixHQ/TP/sign 选用 | `profiles/qwen/`（layout + 策略） | **只抽门控**；引擎已在 codec，**勿整文件再迁** |
| `qwen_pd_state.py`、`int4_state.py`、`qwen_gdn_*`、`qwen_qsa_*`、`qsa_kv_pool*` 中的 **策略/布局** | `profiles/qwen/aux_*`（可分期） | **拆**：策略≠传输；传输见 §3.1.3 |
| `kvserve/profiles.py` + 新建 register | `profiles/` / `profiles/qwen/register.py` | 场景浅表 + `name→(layout,mixhq)` 工厂（原表易漏） |

**不要**把上表理解成「整文件无脑拷」。清单补全、整迁 vs 拆分、A/B/C 实施顺序与窄 Done 见 **[12_qwen_profiles_split.md](12_qwen_profiles_split.md)**（门控细则仍对照 [11](11_qwen_pd_python_split.md)）。

**3.1.2 Done（已落地，产品根 `…/kvserve/`）：**

| 项 | 状态 |
|---|---|
| A：`layout_qwen38_d256_e5m2` + `mixhq_head_3_2_v1`（`FULL_LAYERS` 权威）+ `register` | ✅ |
| C：`scene_map`（顶层，非 qwen）+ `[qwen]` extra + `qwen_mixhq_profile` 兼容 shim | ✅ |
| B：`aux_policy` 骨架（pass-through） | ✅（可分期） |
| 结构检查 | `python scripts/check_profiles_312.py` |
| GPU smoke（正式 profile 注入 `SplitFrames`） | `python scripts/smoke_profile_qwen.py --gpu 0`（mixhq / fp8） |

完整 `verify_codec` 对齐现交付 → §3.1.4。

#### 3.1.3 P/D → `sglang/`

| 源 | 目标 | 说明 |
|---|---|---|
| `lc-overlay/{prefill,decode,base-conn,conn*,utils,kv_cache_configurator,prefill_flush_*}.py` | `sglang/shims/hygon_0_5_18/pd/` | 大 fork：**近乎整迁** + 改 import / 去 `/capture` |
| `lc-overlay/kvserve.py` 中 **`MooncakeLC` + `prepare_runtime` + layout_rows** | `sglang/pd/mooncake_lc.py` | **拆**：`LCBuffers` 已在 codec `CodecSession`，勿整文件再迁 |
| `lc-overlay/qwen_kv_ready.py` | `sglang/pd/kv_ready.py` | 发送就绪判定 |
| `adapters/pd/mooncake-package/**` | `sglang/pd/mooncake/` | Mooncake connector 补丁 |
| `adapters/pd/hc-control/**` | `sglang/pd/hc_control/` | 控制面小文件；路径参数化 |
| `qwen_pd_state` / `int4_state` / `qwen_gdn_*` / `qwen_qsa_*` / `qsa_kv_pool*` 的 **传输/注册/池** | `sglang/pd/state/`（可分期） | **拆**：策略≠传输；策略见 §3.1.2 / profiles |
| （禁止再整迁）五文件 codec + MixHQ/layout | — | 已在 §3.1.1 / §3.1.2；此处只留调用点 |

**不要**把上表理解成「lc-overlay 整目录无脑拷」。清单补全、整迁 vs 拆分、A/B/C 与窄 Done 见 **[13_qwen_sglang_pd_split.md](13_qwen_sglang_pd_split.md)**。

**3.1.3 目标（对齐 PLAN：可 import 适配层 + 开关注册，bind-mount 仅过渡）** — 细则见 **[13](13_qwen_sglang_pd_split.md)**。

| 项 | 状态 |
|---|---|
| `mooncake_lc.py` + `mooncake/kvserve.py` re-export（注入 codec/profiles） | ✅ Done；权威对齐 **mooncake-package**（含 QSA int4 / `distribute_qsa_many` / tune 帧） |
| 包内 `pd/mooncake/` + `hc_control/` | ✅ Done；`conn`/`state`/shim **包内 import**（无扁平 `qwen_*`） |
| **开关注册 / entrypoint / `[sglang]` 骨架**（不靠 mount 也能加载适配层） | ✅ Done：`enable()` = meta_path hook（先于 SGLang）+ mooncake/shim overlay；`KVSERVE_PROFILE`→conn-next/QSA pool；默认 LC=`lc-build/lc_opt_meta.json` |
| shim 大 fork | 落盘 + 可由 `enable(shims=True)` 选装；完整无 mount E2E 仍 → M2 |
| 结构检查 | ✅ `scripts/check_sglang_313.py` |
| **M2 退出：去掉 mount 的 E2E** | → §3.1.4 / M2（附录 mount 矩阵见文档 13） |

#### 3.1.4 P/D → `harness/` / `overlays/` / `reference/`（本阶段相关）

下表为**摘要**；权威清单 / 整迁 vs 重组 / 窄 Done·M2 见 **[14_qwen_harness_overlays_split.md](14_qwen_harness_overlays_split.md)**。路径相对现交付 `KVServe_DCU_Release/`（产品落点在 `…/KVServe_GLM-5.3-Flash/kvserve/`）。

| 源 | 目标 | 模式 |
|---|---|---|
| `adapters/pd/analyze-length-sweep.py`、`kv_comm_stats.py` | `harness/pd/analyze/` | 近乎整迁（**可选**；未迁不算失败） |
| `benchmarks/pd/{client_*,coalesced_*,prefix_*,hotpot*}.py`、`hotpotqa.jsonl` | `harness/pd/clients/` + `data/` | 近乎整迁；节点/IP **配置化** |
| `benchmarks/pd/launch_worker.sh`、`run.sh`；`benchmarks/run.py` 的 **pd** 臂 | `harness/pd/launch_*.sh` / `launch.py` / `run_pd.py` + `configs/*.json` | **必须重写**：无 FILE_MAP/`-v` 唯一路径；先 `enable`；`SGLANG_KVSERVE_CONFIG` |
| `benchmarks/common/{runtime,collect_pd,qualify}.py`（+ 产品 `scripts/collect_pd_*`） | `harness/common/` | **改写/对齐**；去掉 Store 硬依赖 |
| `benchmarks/pd/verify_fp8_codec*`；产品 `scripts/smoke_profile_qwen.py` 等 | `harness/codec/`（smoke **交叉链接**） | 页级入口走包内 codec+profiles；fp8 副本仅对照 |
| `benchmarks/common/{analyze,bench_*,io_snapshot}.py`、`start_master.sh`；`build_native.py` | `harness/common/` 或 `reference` 指针 | **按需**；重编 ≠ 验收 |
| `sglang/overlays/pd/{moe,gdn,hc,qsa*,prefill-tune,profiling}/`、`overlays/graphs/**`；`lc-overlay/qwen_kv_tune.py` | `overlays/qwen/{moe,gdn,hc,qsa,graphs,tune}/` | **可选分期**；默认不进 `[sglang,qwen]`；可用 `[qwen-overlays]` |
| `operators/team/**`、`sglang/python/**`、`docs/results/**`、`FILE_MAP.json`、`images/**`、`env.sh`、`MANIFEST.json` | `reference/README.md` 指向 | **不进**必选 wheel |

**明确不迁入本阶段 / 默认包 / M2 门禁：**

| 勿迁 | 原因 |
|---|---|
| 顶层 `benchmarks/verify_codec.py`、`verify_release.py` | Store/LC67 轨，≠ P/D SplitFrames 页测 |
| `adapters/store/**`、`native/store/**`、`benchmarks/ssd_l3/**`、`hbm_cpu_offload/**`、`common/launch_store.sh` | → §3.2 |
| `sglang/overlays/store/**` | Store |
| 整棵 `sglang/python/**`、`operators/team/**` 打进通用 wheel | 仅 reference |
| 整桶 overlays 进 `pip install "kvserve[sglang,qwen]"` | PLAN §8；性能对表须标明 `overlays=on` |
| 历史 `docs/results` / 参考 JSON 作门禁数 | 不进 Done |

**不要**把上表理解成「benchmarks/overlays 整目录无脑拷」。

**3.1.4 目标（对齐 PLAN §6.1 + docs/13 无 mount）** — 细则见 **[14](14_qwen_harness_overlays_split.md)** §5。

| 项 | 状态 |
|---|---|
| `harness/codec`（包内 profile 页级单测入口） | ✅ Done：`harness/codec/verify_qwen_pd.py` → `scripts/smoke_profile_qwen.py` |
| `harness/pd` 无 mount launch/run + raw/lc | ✅ Done：`launch_worker.sh` / `launch.py` / `run_pd.py` + `configs/*.json`；**M2 GPU E2E 仍待跑** |
| analyze / clients / common 闭包 | ✅ Done：`clients/`、`analyze/`（可选）、`common/{runtime,collect,qualify}` |
| `overlays/qwen` / `reference` 边界 | ✅ Done：README + `tune/` 副本；`[qwen-overlays]` 标记；前向目录骨架分期 |
| 结构检查 | ✅ `scripts/check_harness_314.py` |
| **M2 退出：无 mount E2E + raw/lc** | → 文档 14 §5 / 文档 13 §4（测法入口已齐；钉死镜像上实跑仍属 M2） |

**P/D 阶段明确不做：** 不迁 `adapters/store/`、不迁 `native/store/` 作为交付清单（`liblc67-*.so` 可留到 Store 阶段再进 `codec/store/native/`；若 P/D 运行时已链到同款 LC so，可按需提前拷到 `codec/common/native/` 或从 `operators/lc67` 构建，在实施时二选一记清）。
---

### 3.2 阶段 B — Store（粗；P/D 完成后再做）

本阶段目标：在 P/D 包装稳定后，再接 SSD / CPU offload。下列**不展开到每个 `.py`**，只给目录级落点。

#### 3.2.1 Store → `codec/`

| 源 | 目标 | 说明 |
|---|---|---|
| `native/store/liblc67-*.so` | `codec/store/native/` | Store LC 三库（若阶段 A 未放入 common） |
| `native/store/` 其它 so/.c（uring、P0/P1 等） | `codec/store/native/` 或 `reference/` | 按是否现役主链决定 |
| `adapters/store/` 中纯编解码（如 `lc67_codec.py`、`lc67_control.py`、`composed_codec.py`、`native_codec.py`、`paged_encode.py`、`paged_restore.py` 等） | `codec/store/python/` | 无 linker/IO |
| `operators/lc67/**` | （若阶段 A 已迁 `codec/common/lc67/`） | Store 复用；勿第二份拷贝 |

#### 3.2.2 Store → `sglang/`

| 源 | 目标 | 说明 |
|---|---|---|
| `adapters/store/` 中 linker / IO / 流水线（如 `native_l3_linker.py`、`qwen38_linker*`、`native_mooncake_io.py`、`cpu_memory_io.py`、`hbm_*`、pipeline 等） | `sglang/store/` | external-linker 接线；与 codec/store 的编解码分离 |

#### 3.2.3 Store → `profiles/` / `harness/`

| 源 | 目标 | 说明 |
|---|---|---|
| Store 专用 namespace / 场景标签（若有，独立于 P/D 帧） | `profiles/qwen/` 增补或 `profiles/qwen/store_*` | MixHQ 表阶段 A 已迁，此处只补 Store 差异 |
| `../benchmarks/ssd_l3/**`、`hbm_cpu_offload/**`、`launch_store.sh` 等 | `harness/store/` | Store 测法；**本方案现阶段门禁可不跑** |

#### 3.2.4 Store 顶层目录速查

| 现路径 | 作用 | 产品落点（粗） |
|---|---|---|
| `native/store/` | Store 预编译库 | `codec/store/native/` + 旁路 → `reference/` |
| `operators/lc67/` | 共用 LC 源 | 阶段 A 已进 `codec/common/lc67/` |
| `adapters/store/` | linker、IO、LC 胶水、流水线 | `codec/store/python/` + `sglang/store/` |

---

## 4. 与 PLAN 顶层目录的关系

- PLAN 中的 `codec/`、`sglang/`、`profiles/`… 仍是**六分顶层**。  
- 本文件规定：在 **`codec/` 与 `sglang/` 内部**再分 `pd/` / `store/`（及 `codec/common/`）。  
- **迁移清单按场景拆开：§3.1 = 先 P/D；§3.2 = 后 Store。**  
- 客户安装仍是 **一个包 `kvserve` + extras**，目录细分不增加 pip 包数量。

实施时以 §3.1 表格作为 P/D 完成定义的文件清单；Store 未开始前不要把 §3.2 算进 M2。
