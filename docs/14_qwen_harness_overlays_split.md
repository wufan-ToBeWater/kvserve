# 14 · 3.1.4 P/D → `harness/` / `overlays/` / `reference/`：清单补全与重组方案

前置：文档 [10](10_pd_store_layout_and_migration.md) §3.1.1–3.1.3；边界见 [09](09_boundary_taxonomy.md)；测法见 [06](06_validation.md) 与 [PLAN.md](../PLAN.md) §6.1；无 mount 退出见 [13](13_qwen_sglang_pd_split.md) §4。

**产品实现仓根（钉死）：** `…/KVServe_GLM-5.3-Flash/kvserve/`  
其下布局：

```text
kvserve/                          # 实现仓根（含 pyproject）
├── kvserve/                      # 可安装包（codec / profiles / sglang）
├── harness/                      # 测法脚手架（本阶段新建；可不打进必选 wheel）
├── overlays/                     # 可选 model-overlays（本阶段可空骨架）
├── reference/                    # 指针 README（本阶段可先只有 README）
├── scripts/                      # 已有 check_* / smoke_*（可归并或交叉链接到 harness）
└── pyproject.toml
```

**禁止**把 `harness/` 塞进 `kvserve/sglang/`。  
现交付对照根：`…/KVServe_DCU_Release/`（下文路径相对该仓，除非另注）。

对齐目标：支撑 PLAN **三项测法**（Codec 单测 / Qwen E2E / raw·lc A/B），并在 **无 FILE_MAP、不以 bind-mount 为唯一手段** 下可重复执行（→ M2）。

---

## 0. 结论（先读）

1. 文档 10 §3.1.4 **原表方向对**；**不能**理解成「只有那五行、且整目录搬走」。  
2. **`benchmarks/**` 与 `overlays/**` 必须分类重组**；分析小脚本可近乎整迁（**可选**，不算 3.1.4 失败）。  
3. 顶层 `benchmarks/verify_codec.py` **不要**整迁冒充 P/D 页测：现交付该脚本走 **Store/LC67 composed** 轨，与 P/D `SplitFrames`/fp8 页测 **不是同一条轨**。P/D 页测应对齐 `benchmarks/pd/verify_fp8_codec*` + 产品 smoke / 新 `harness/codec`。  
4. **`launch_worker` / `run.py` 的 pd 臂必须重写**：`KVSERVE_ENABLE` + profile + **`SGLANG_KVSERVE_CONFIG`（压缩 JSON）**；禁止 `-v`/FILE_MAP 为唯一路径。  
5. **`overlays/pd`（MoE/HC/QSA/GDN/…）默认不进** `pip install "kvserve[sglang,qwen]"`（PLAN §8）。可选 `kvserve[qwen-overlays]`（名称暂定，见 §B）。  
6. **无 overlays 的 M2 E2E 验的是路径/开关，不是与现网带 overlays 的性能曲线对表**（见 §0.1）。  
7. **M1 ≠ 必须等 3.1.4 落盘**（见 §0.2）；3.1.4 落盘 ≠ M2；**M2 = 无 mount E2E + raw/lc**。

### 0.1 overlays 与性能对表边界

| 场景 | 是否要 overlays | 说明 |
|---|---|---|
| M2 出门（路径 / raw·lc） | **不要求** | 证明独立包 + enable 可跑通；日志有绑定证据即可 |
| 复现现网 Qwen 带补丁曲线 | **需要** 对应 `qsa-tune` / `moe-overlay` / `hc-kernels` 等 | `launch_worker.sh` 现网大量 `-v` 这些目录；收益属前向 overlays，**禁止**算成压缩收益 |
| 性能对比写法 | 必须标明「是否启用 overlays」 | 对齐 docs/09 §4.3 |

### 0.2 M1 与 3.1.4 的关系

| | M1（PLAN） | 3.1.4 `harness/codec` |
|---|---|---|
| 目的 | 证明 codec+profiles+so **可安装、页级正确** | 把测法入口 **收成正式 harness**，与 E2E 并列 |
| 可否已部分满足 | **可以**：产品已有 `scripts/smoke_profile_qwen.py` 等 | 归并或交叉链接即可 |
| 是否阻断 3.1.2/3.1.3 | 否（codec/profiles/sglang 已可先 Done） | 否 |
| 3.1.4 是否重做 M1 | **不重做核**；只要求有一条稳定、文档化的包内页测入口 | |

---

## 1. 相对文档 10 原表：够不够？

| 项 | 判定 |
|---|---|
| 原表五行 | **方向对，粒度不够** |
| **应补进 3.1.4** | `pd/verify_fp8_codec*`；`benchmarks/common`（含 **runtime / collect_pd / qualify / analyze / bench_***）；无 mount launch/run；**压缩 config JSON**；`qwen_kv_tune` 主体→overlays；产品 `scripts/smoke_*` / `check_*` / `collect_pd_benchmarks`；`build_native.py`；`env`/镜像/`FILE_MAP`→reference |
| **可选** | `sglang/overlays/pd/**`（含 `qsa-index-audit`）、`overlays/graphs/**` |
| **不做 / 勿塞默认包** | Store 场景；`overlays/store`；整棵 `sglang/python`；`operators/team` 整树进 wheel |

### 1.1 现交付盘点（P/D 相关）

| 桶 | 路径 |
|---|---|
| 分析（可选） | `kvserve/adapters/pd/analyze-length-sweep.py`、`kv_comm_stats.py` |
| P/D 测法 | `benchmarks/pd/{launch_worker,run,client_*,coalesced_*,prefix_*,hotpot*,verify_fp8_codec*}.sh/.py`、`hotpotqa.jsonl` |
| 统一入口 | `benchmarks/run.py`（`scene=pd` **与** Store——后者不进 3.1.4 门禁） |
| 共用（要点名） | `benchmarks/common/runtime.py`、`collect_pd.py`、`qualify.py`、`analyze.py`、`bench_long.py`、`bench-full.py`、`io_snapshot.py`、`start_master.sh`；Store-only：`launch_store.sh` 等 → §3.2 |
| 构建辅助 | `benchmarks/build_native.py` → `harness/` 或 `reference`（编过 ≠ 验收） |
| 顶层 codec 脚本 | `benchmarks/verify_codec.py`、`verify_release.py`（**Store/LC67 / 旧轨**，≠ P/D SplitFrames） |
| overlays | `sglang/overlays/pd/{moe-overlay,gdn-overlay,hc-kernels,qsa-tune,qsa-index-audit,prefill-tune,profiling,…}`、`overlays/graphs/` |
| tune | `kvserve/adapters/pd/lc-overlay/qwen_kv_tune.py`（主体；包内已有 `_kv_tune_stub`） |
| 旁路/对照 | `kvserve/operators/team/**`、`sglang/python/**`、`docs/results/**`、`kvserve/FILE_MAP.json`、`env.sh`、`images/` |

---

## 2. 整迁还是分类重组？

| 类型 | 怎么处理 |
|---|---|
| 分析小脚本 | **近乎整迁** → `harness/pd/analyze/`（**可选**） |
| 客户端 / 小数据 | **近乎整迁** → `harness/pd/clients/` + `data/`；节点/IP **配置化** |
| `launch_worker` / `run.sh` / `run.py` pd | **必须重组/重写**：无 mount + config JSON；Store 臂不进本阶段 |
| `verify_fp8_codec*` + 产品 smoke | **重组** → `harness/codec/`，走 `kvserve.codec` + `profiles` |
| 顶层 `verify_codec.py` | **不**整迁冒充 P/D；Store 阶段再议或 reference 注明「另一条轨」 |
| `benchmarks/common` | **按模块迁** → `harness/common/`（见 §A.5）；Store-only 剔出 |
| `collect_pd` / `qualify` | **必迁或改写** → `harness/common/`（E2E 证据收集与路径资格） |
| `overlays/pd/**`、graphs、`qsa-index-audit` | **可选分类** → `overlays/qwen/`；默认不装 |
| `qwen_kv_tune` 主体 | → `overlays/qwen/tune/`（若要完整 AB）；否则继续 stub |
| `operators/team`、上游树、results、FILE_MAP、镜像 | **`reference/README` 指向** |

---

## 3. 详细重组方案

### 目标树（仓内钉死）

```text
…/KVServe_GLM-5.3-Flash/kvserve/     # 实现仓根
├── kvserve/                         # 安装包
│   ├── codec/
│   ├── profiles/
│   └── sglang/
├── harness/
│   ├── README.md                    # 三项测法 + 镜像/config 说明
│   ├── common/                      # runtime, collect_pd, qualify, …
│   ├── codec/                       # 页级单测入口
│   │   └── verify_qwen_pd.py
│   ├── pd/                          # E2E + raw/lc
│   │   ├── launch_worker.sh / launch.py
│   │   ├── run_pd.py
│   │   ├── configs/                 # SGLANG_KVSERVE_CONFIG 样例 JSON
│   │   ├── clients/
│   │   ├── analyze/                 # 可选
│   │   └── data/
│   └── (可选) build_native.py
├── overlays/
│   └── qwen/                        # 对应可选 extra；默认可不存在或空
│       ├── tune/
│       ├── qsa/ · qsa-index-audit/
│       ├── gdn/ · moe/ · hc/ · graphs/
├── reference/
│   └── README.md
├── scripts/                         # 过渡期保留；README 指向 harness
└── pyproject.toml                   # [qwen-overlays] 可选 extra（名称可微调）
```

### A. `harness/`（必做）

#### A.1 Codec 单测入口（收纳 M1，不重新发明核）

| 内容 | 归属 |
|---|---|
| 页级 encode→restore、坏帧拒绝、包内 so | `harness/codec/verify_qwen_pd.py`（主入口） |
| 现交付对照 | 可选保留 `verify_fp8_codec*` 副本 |
| 产品已有 | `scripts/smoke_profile_qwen.py`、`smoke_d3_fixture.py`、`check_codec_*.py` → **交叉链接或迁入**；不删除能力 |

**禁止：** `/capture`、`PYTHONPATH=lc-overlay`、FILE_MAP 才能跑。

#### A.2 E2E 启动（M2 主体）

| 源 | 处理 |
|---|---|
| `benchmarks/pd/launch_worker.sh` | **重写**：进程内先加载 `kvserve.sglang`；`KVSERVE_ENABLE=1`；`KVSERVE_PROFILE` / `KVSERVE_ARM` / `KVSERVE_CONN` / `KVSERVE_QSA_POOL`；**默认无 `-v`** |
| 压缩配置 | 提供 `harness/pd/configs/*.json`，经 **`SGLANG_KVSERVE_CONFIG`** 注入（对齐 `prepare_runtime`：`enable-compression-pipeline` / `chunk_bytes` / `profile` 等） |
| 钉死镜像 | README 写明使用 `KVServe_DCU_Release/images/` 中与 0.5.18-hygon 对应的镜像（或等价 tag）；细节指针 → `reference/` |
| `run.sh`、`run.py` 的 pd | → `harness/pd/run_pd.py`；只留 `scene=pd` + `arm=raw|lc` |
| 旧 mount | 可选 `legacy_mount_launch.sh`；标明债务（docs/13 附录 A） |

#### A.3 客户端与数据

| 源 | 目标 |
|---|---|
| `client_qwen.py`、`coalesced_client.py`、`prefix_client.py`、`hotpot-client.py` | `harness/pd/clients/` |
| `hotpotqa.jsonl` | `harness/pd/data/` 或外部数据根（README 写清） |

#### A.4 分析脚本（可选）

| 源 | 目标 |
|---|---|
| `analyze-length-sweep.py`、`kv_comm_stats.py` | `harness/pd/analyze/` |

**未迁不算 3.1.4 失败。**

#### A.5 `harness/common/`（收集 / 资格 / 运行时）

| 源模块 | 处理 |
|---|---|
| `runtime.py` | **必迁/改写**；去掉 Store 硬依赖或分支到 store |
| `collect_pd.py` | **必迁/改写** → E2E 日志与传输量收集；产品已有 `scripts/collect_pd_benchmarks.py` 应对齐或合并 |
| `qualify.py` | **必迁/改写** → 路径资格（绑定证据、arm、是否误开 overlays 等） |
| `analyze.py`、`bench_long.py`、`bench-full.py` | 按需；偏性能复现时再迁 |
| `io_snapshot.py`、`start_master.sh` | 按需 |
| `launch_store.sh` 等 | **不进** 3.1.4；→ §3.2 |

### B. `overlays/qwen/`（可选）

| 源 | 建议 |
|---|---|
| `qsa-tune/`、`qsa-index-audit/` | `overlays/qwen/qsa/`（精选） |
| `gdn-overlay/`、`moe-overlay/`、`hc-kernels/`、`prefill-tune/`、`profiling/` | 分期；**禁止**打进默认 `[sglang,qwen]` |
| `overlays/graphs/` | `overlays/qwen/graphs/` 可选 |
| `qwen_kv_tune.py` | 完整 tune AB → `overlays/qwen/tune/`；否则 stub |

**Packaging（暂定）：** `pip install "kvserve[qwen-overlays]"` 才带上本树（或文档写明 path 安装）；名称可在实施时与 docs/03 对齐微调。

**与 M2：** 默认 E2E **不**启用本桶；若启用，报告必须写「overlays=on」。

### C. `reference/`（指针）

| 源 | 处理 |
|---|---|
| `operators/team/**`、`sglang/python/**`、`docs/results/**` | README 指向 |
| `FILE_MAP.json`、`images/`、`env.sh`、`MANIFEST.json` | 对照；安装态禁止 FILE_MAP-only |
| `build_native.py` | 可指针或薄拷到 harness；**重编成功 ≠ GPU/E2E 验收** |

### D. 明确不做（本阶段）

- `benchmarks/ssd_l3/**`、`hbm_cpu_offload/**`、`common/launch_store.sh` → §3.2  
- `sglang/overlays/store/**` → Store  
- 历史性能 JSON/表作门禁  
- 默认包打进 MoE/HC/QSA overlays  
- 用无 overlays 的 M2 数字去「对齐」现网带 overlays 的加速比  

---

## 4. 与 3.1.1–3.1.3 / M1 / M2 的边界

```text
3.1.1 codec     ← 压解核（+ 夹具 smoke）
3.1.2 profiles  ← 正式 Qwen 几何/MixHQ
3.1.3 sglang    ← enable / MooncakeLC / shim
3.1.4 harness…  ← 三项测法入口 + 可选 overlays + reference
M1              ← codec 可安装 + 页级正确（可先用 scripts/smoke；3.1.4 收纳入口）
M2 退出         ← 无 mount E2E + raw/lc（测法在 harness，挂点在 sglang）
```

| 测法（PLAN §6.1） | 主要落点 |
|---|---|
| Codec 单测 | `harness/codec`（或已归并的 `scripts/smoke_*`） |
| Qwen E2E | `harness/pd` + `kvserve.sglang.enable` + `SGLANG_KVSERVE_CONFIG` |
| raw / lc A/B | 同一场景，`KVSERVE_ARM` / `--arm`；`qualify` 区分两臂 |

---

## 5. 窄 Done（3.1.4）与 M2

**3.1.4 Done：**

1. 仓内存在钉死的 `harness/`（与 `kvserve/` 包并列）；`harness/README` 写明三项测法、镜像、config。 ✅  
2. `harness/codec` 主入口（或等价 smoke **已文档化归并**）可用包内 codec+profiles 跑页级。 ✅ `verify_qwen_pd.py` → `smoke_profile_qwen.py`  
3. `harness/pd` 有一条 **默认无 mount** 的 launch/run；**先 enable 再 SGLang**；样例 **`SGLANG_KVSERVE_CONFIG` JSON** 可加载。 ✅  
4. `arm=raw|lc` 可配置（与 `KVSERVE_ARM` 对齐）。 ✅  
5. `harness/common` 至少具备 **collect** 与 **qualify**（或产品 scripts 等价物 + README 指向）。 ✅  
6. analyze 迁入或标明可选（**不做不算失败**）。 ✅ 已迁入 `harness/pd/analyze/`  
7. `overlays/` / `reference/` 边界与「性能对表须标明 overlays」写清。 ✅；`[qwen-overlays]` 标记已加  
8. 文档 10 §3.1.4 状态表更新。 ✅  
9. 结构检查：`python scripts/check_harness_314.py` ✅  

**M2 退出（在 3.1.4 之上）：** 钉死镜像上的 Qwen3.8 + 0.5.18-hygon；无 mount E2E 请求成功；raw/lc 对照；绑定证据日志（`kvserve_runtime_bound` **或等价**，如 enable/MooncakeLC ready 可辨日志）可查（docs/13 §4、PLAN M2）。

**不算 Done：** 整拷 overlays；整迁顶层 `verify_codec.py` 冒充 P/D；仅 legacy mount 能跑；Store 混进门禁；用 overlays=on 曲线冒充默认包压缩收益。

---

## 6. 实施顺序

1. 钉仓内目录与本文 / 文档 10 交叉引用（本节已钉）。  
2. `harness/codec`（归并 smoke；不重做核）。  
3. `harness/pd/configs` + 无 mount launch/`run_pd` + clients。  
4. `harness/common`：`runtime` + **collect_pd** + **qualify**。  
5. `reference/README`；overlays 按需分期 + `[qwen-overlays]`（可选）。  
6. 跑通 M2 → 更新 PLAN / 文档 10 状态。

---

## 7. 一句话

**3.1.4 = 在实现仓根钉死 `harness/`（含 common 收集/资格与 config JSON），overlays 可选且与性能对表隔离，reference 只指向；M1 页测可先用已有 smoke，3.1.4 负责收纳入口；无 mount E2E + raw/lc 才是 M2。**
