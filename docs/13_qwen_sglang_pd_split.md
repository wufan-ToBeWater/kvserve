# 13 · 3.1.3 P/D → `sglang/`：清单补全与重组方案

前置：文档 [10](10_pd_store_layout_and_migration.md) §3.1.1 / §3.1.2 Done；五文件见 [11](11_qwen_pd_python_split.md)；profiles 见 [12](12_qwen_profiles_split.md)；边界见 [09](09_boundary_taxonomy.md)；shim 见 [08](08_sglang_version_compat.md)；总目标见 [PLAN.md](../PLAN.md) §1–2。

产品落地根：`…/KVServe_GLM-5.3-Flash/kvserve/`（包名 `kvserve`）。  
包路径：一律 `import kvserve.sglang…`；**不要**再做一个顶层包名 `sglang`。

对齐发行：`pip install "kvserve[sglang,qwen]"`（见 PLAN §3）——**可 import 的适配层 + 开关注册**，而不是把 Docker bind-mount / FILE_MAP 当作唯一安装态。

---

## 0. 结论（先读）

1. 文档 10 §3.1.3 **原表方向对**；须分类重组，禁止 lc-overlay 整目录无脑拷。  
2. **阶段目标（对齐 PLAN）：**  
   - **可 import**：`from kvserve.sglang.pd import MooncakeLC, prepare_runtime`（及版本 shim 入口）；  
   - **开/关注册点**：`KVSERVE_ENABLE` / `--enable-kvserve` / entry point（或等价 plugin），使 Serving **不必**再靠 bind-mount 才能找到压缩路径；  
   - 压缩调用只走 **codec + profiles**（3.1.1/3.1.2 已备）。  
3. **bind-mount / FILE_MAP = 现交付现状与兼容迁移对照**（附录 A），**不是** 3.1.3 终局安装态。短期若仍用 mount 验证，必须写明 **M2 退出条件：去掉 mount**（见 §4）。  
4. **实现优先级（先做高价值）：**  
   ① `MooncakeLC` 接线 codec/profiles；  
   ② 包内 mooncake 胶水（`pd/mooncake/` + re-export）；  
   ③ **开关 / entrypoint**；  
   ④ 大 fork（prefill/decode/…）——**禁止**「只为再挂一次」而整迁上千行却无开关路径。  
5. **conn / 压缩权威：** 传输栈权威在包内 `pd/mooncake/`（对应现网覆盖 `disaggregation.mooncake` 的那份）；压缩编排权威在 **`mooncake_lc.py`**（`mooncake/kvserve.py` 薄 re-export）。shim 里 `conn*` 为旁路/对照。  
6. 已进 codec/profiles 的五文件与 MixHQ **禁止再整份迁入 sglang**。aux 可分期；`qwen_kv_tune` 主体 → overlays。  
7. 完整 Serving E2E / raw·lc → **§3.1.4 / M2**（验收「无 mount 可开关」）。

---

## 1. 相对文档 10 原表：够不够？

| 项 | 判定 |
|---|---|
| 原表四行 | **方向对，粒度不够**；且未写「开关/import 终局」 |
| **应补进 3.1.3** | `MooncakeLC`+layout_rows+注入；**enable/entrypoint**；`[sglang]` extra；`LCBuffers` 别名；去 `/capture` so |
| **附录保留** | 现网 bind-mount 矩阵（对照迁移，非 Done 条件） |
| **不做** | 五文件/MixHQ 再迁；Store；以「落盘大 fork + 继续 mount」冒充独立包完成 |

### 1.1 `lc-overlay` 全量盘点（**23** 个 `.py`）

| 桶 | 文件 |
|---|---|
| **已迁 codec（勿再整迁）** | `qwen_d256_service` / `qwen_fused` / `qwen_direct_early` / `qwen_hadamard` / `qwen_packed_symbols`（5） |
| **已迁 profiles** | MixHQ + layout；aux 策略骨架 → 传输仍归本阶段 |
| **shim 候选（版本补丁，优先最小 diff）** | `prefill` / `decode` / `base-conn` / `utils` / `kv_cache_configurator` / `prefill_flush_*`；`conn`/`conn-next` 旁路（8） |
| **必须拆 / 分期** | `kvserve.py`→`mooncake_lc`；aux 传输；`qwen_kv_tune` 仅 stub（9） |
| **整迁小件** | `qwen_kv_ready.py`（1） |
| **目录级** | `mooncake-package/**`→`pd/mooncake/`；`hc-control/**`→`pd/hc_control/` |

---

## 2. 整迁还是分类重组？

| 类型 | 怎么处理 |
|---|---|
| **压缩胶水** | `kvserve.py`→`mooncake_lc.py`：只留 MooncakeLC/prepare_runtime/layout_rows；LC→`CodecSession`；SplitFrames 注入 profile |
| **包内 mooncake** | 整目录进 `pd/mooncake/`；`kvserve.py` **只 re-export** `mooncake_lc`（含 `LCBuffers=CodecSession`） |
| **开关 / 注册** | `kvserve.sglang` 提供 `enable()` / entry point；env+CLI 映射见 docs/02、03、04；**优先于**大 fork 整迁 |
| **大 SGLang fork** | 进 `shims/hygon_0_5_18/pd/`；目标是**可被适配层选用的最小补丁**，不是永久 mount 源。短期 mount 仅兼容，见 §4 退出条件 |
| **aux** | 策略→profiles；传输→`pd/state/`（可先整拷） |
| **hc-control** | 包内化 + path API |
| **overlays/pd** | 不进 3.1.3 Done |

---

## 3. 详细方案

### A. 必做（按优先级）

```text
kvserve/sglang/
  enable.py / plugin.py      # ③ 开关与 entrypoint（包顶层，不靠 mount）
  pd/
    mooncake_lc.py           # ① 权威胶水 → codec + profiles
    mooncake/                # ② 包内 connector 树；kvserve.py re-export
    mount.py                 # 仅兼容提示（附录），非终局路径
    state/, kv_ready.py, hc_control/, _kv_tune_stub.py
  shims/hygon_0_5_18/pd/     # ④ 版本补丁；禁止「只为再挂一次」而无开关
```

#### A.1 `MooncakeLC`（最高优先）

| 内容 | 归属 |
|---|---|
| LC ABI | 已有 `CodecSession` |
| MooncakeLC / prepare_runtime / layout_rows / 握手 | `mooncake_lc.py` |
| SplitFrames | `kvserve.codec` + `default_qwen38()` |
| `LCBuffers` 名 | 别名 → `CodecSession` |
| Original MixHQ | 仍可依赖上游 `kvserve_mixhq`；非 split 主路径 |

#### A.2 包内 mooncake 胶水

- 权威目录：`kvserve/sglang/pd/mooncake/`。  
- 终局：由 **enable/shim** 让 `sglang.srt.disaggregation.mooncake` 解析到包内实现（或上游可插拔 hook），**而不是**要求用户 `-v mooncake-package:…`。  
- 过渡期可用附录 A 的 mount 对照验证。

#### A.3 开关 / entrypoint（与 ①② 同级优先）

目标用户路径（PLAN / docs/03）：

```text
pip install "kvserve[sglang,qwen]"
KVSERVE_ENABLE=1  （或 --enable-kvserve）
→ import/plugin 注册 P/D shim
→ MooncakeLC 使用 CodecSession + Qwen profile
→ 关闭开关则走原生路径
```

P/D 无 Store 那种完整 `register_radix_cache_backend` 时，允许「薄 monkeypatch / 加载 shim 模块」，但**必须**由包内 API 触发，而不是 Docker 文件覆盖作为唯一手段。

#### A.4 大 fork（prefill/decode/…）——靠后

- 落盘到 `shims/hygon_0_5_18/pd/` 可以，但 **Done 不以「已落盘可挂」为准**。  
- 只迁**为开/关路径所必需**的最小 diff；禁止为复刻 `launch_worker -v` 列表而把整文件当交付完成。  
- 带连字符的 `base-conn.py` 等：历史挂载源文件名；终局应变成正常模块/补丁入口。

### B. Aux

策略→profiles；传输→`state/`。现状整拷+`_kv_tune_stub` 可接受，标明未拆完。`qwen_kv_tune` 主体→overlays。

### C. （已降级）兼容迁移 — 见 **附录 A**

bind-mount 矩阵仅作现状对照与过渡验证，**不是**阶段目标。

### D. 后置（§3.1.4 / M2）

E2E、raw·lc、launch 去掉 mount、import 闭包、aux 真拆、overlays。

---

## 4. M2 退出条件：去掉 mount（含义）

**问题：** 现网靠 Docker `-v` 把补丁文件盖到 SGLang 安装树里。若产品只是把同样文件换个目录再挂一次，则 **未完成 PLAN 目标 2**。

**M2（Qwen 独立包 + 开关 + 0.5.18-hygon）退出条件：**

| 必须为真 | 说明 |
|---|---|
| `pip install "kvserve[sglang,qwen]"` 后 | 无需 `FILE_MAP` / 无需把 lc-overlay、mooncake-package bind 进容器，即可打开压缩 |
| `KVSERVE_ENABLE=0`（或等价） | 行为回到未装/未开压缩 |
| `KVSERVE_ENABLE=1` + 必要 CLI | Prefill/Decode 走到 `MooncakeLC`→codec；日志/profile 可辨认 |
| 验收脚本 | 允许**临时** mount 做 A/B，但门禁用例须有一条 **无 mount** 路径通过 |

短期开发可继续 mount 以复现旧曲线；**每保留一种 mount，就记一项债务**，M2 清零。

---

## 5. 窄 Done（3.1.3）与边界

```text
3.1.1 codec     ← 已完成
3.1.2 profiles  ← 已完成
3.1.3 sglang    ← 可 import 胶水 + 开关注册点骨架 + 包内 mooncake；大 fork 非主交付
3.1.4 / M2      ← 无 mount E2E + raw·lc
```

**3.1.3 Done（✅ 已满足）：**

1. ✅ `mooncake_lc` 可从 `kvserve.sglang.pd` import；split 注入 `CodecSession`+`default_qwen38()`；`mooncake/kvserve.py` re-export。  
2. ✅ 包内 `pd/mooncake/` + `hc_control/`；权威关系写清。  
3. ✅ 开关注册骨架：`enable()` / `KVSERVE_ENABLE` / entry points / `[sglang]`；不靠 mount 加载方式见 §6 落地备注。  
4. ✅ `check_sglang_313.py` 结构检查通过。  
5. ✅ aux 可分期；大 fork **不**作为「已挂即可」的 Done 项。

**不算 3.1.3 Done（属 M2）：** 仅 shim 落盘 + 附录 mount 能跑冒充完成；完整 Serving **无 mount** E2E；raw·lc 门禁。

---

## 6. 实施顺序（纠正后）

1. 钉本文与 PLAN 目标 2（开关 / 非唯一 mount）。  
2. ① `mooncake_lc` 接线 codec/profiles。  
3. ② 包内 mooncake re-export + hc_control。  
4. ③ `enable` / entrypoint / `[sglang]` extra 骨架。  
5. ④ 仅按开关路径需要的 shim 最小集；附录 A 仅对照。  
6. 结构检查 → 文档 10；E2E 无 mount → §3.1.4 / M2。

**落地备注（3.1.3 窄 Done 已满足）：**

| Done 项 | 落点 |
|---|---|
| ① `mooncake_lc` + CodecSession / `default_qwen38` | 权威 = Release **`mooncake-package/kvserve.py`**（非 lc-overlay 简版）；含 QSA int4、wire 扩容、`distribute_qsa_many`、FRAME_* tune |
| ② 包内 mooncake + hc_control | `pd/mooncake/` re-export；**扁平 `qwen_*` 已改为包内 import** |
| ③ 开关注册骨架 | `enable()`：mooncake overlay + 默认选装 disagg shim（`KVSERVE_SHIMS=0` 可关；`KVSERVE_PREFILL_FLUSH` / `KVSERVE_QSA_POOL`）；entry points 同前 |
| ④ 结构检查 | `kvserve/scripts/check_sglang_313.py`（禁扁平 import、检查 `distribute_qsa_many`） |
| 过渡 | `mount.py` 仅提示；完整无 mount E2E → M2 |

**不靠 mount 的加载方式：**

```text
pip install "kvserve[sglang,qwen]"
export KVSERVE_ENABLE=1
export KVSERVE_PROFILE=mixhq-qsa-pipeline   # 驱动 conn-next / QSA pool（对齐 launch_worker）
# 可选覆盖：KVSERVE_CONN=conn-next  KVSERVE_QSA_POOL=sorted  KVSERVE_SHIMS=0
# LC：未设 env 时 enable 写入 KVSERVE_LC_META_PATH → 包内 lc-build/lc_opt_meta.json

# 必须先 import kvserve.sglang，再起 SGLang（meta_path hook + 急切 overlay）
python -c "import kvserve.sglang; from kvserve.sglang import status; print(status())"
```

Profile 自动规则（可用 env 覆盖）：`fp8-qsa-raw`/`mixhq-qsa-frame48` → `conn-next`；`mixhq-qsa-*`/`fp8-qsa-raw` → 装 `qsa_kv_pool`（`QWEN_BENCH_SORTED_SCATTER=1` → sorted）。

完整 Serving 无 mount E2E、raw·lc → **§3.1.4 / M2**（§4）；大 fork 债务按退出条件清零。

---

## 7. 一句话

**3.1.3 = 可 `import` 的 P/D 适配层（codec/profiles 已接线）+ 开关注册骨架（`enable` / entrypoint / `[sglang]`）；bind-mount 只是附录过渡。窄 Done 已完成；无 mount E2E 属 M2。**

---

## 附录 A · 现交付 bind-mount 对照（兼容迁移，非终局）

来源：`KVServe_DCU_Release/benchmarks/pd/launch_worker.sh`（`$package` ≈ `…/sglang/srt`）。

| 挂载源（Release） | 覆盖到 | 角色 |
|---|---|---|
| `lc-overlay/base-conn.py` | `disaggregation/base/conn.py` | disagg 基类 |
| `lc-overlay/decode.py` | `disaggregation/decode.py` | Decode |
| `lc-overlay/prefill*.py` | `disaggregation/prefill.py` | Prefill |
| `lc-overlay/utils.py` | `disaggregation/utils.py` | 公用 |
| `lc-overlay/kv_cache_configurator.py` | `mem_cache/kv_cache_configurator.py` | 配置 / prepare_runtime |
| **`mooncake-package/` 整目录** | **`disaggregation/mooncake/`** | **现网 Mooncake + kvserve 入口** |
| 可选 `qsa_kv_pool*.py` | `mem_cache/qsa_kv_pool.py` | QSA |
| `PYTHONPATH=…/lc-overlay` | — | 扁平 `qwen_*` |

说明：

- 脚本里虽有 `conn=conn.py|conn-next.py`，**现行 `-v` 并未用该变量**；connector 实际来自 **mooncake-package 内 conn**。  
- 产品对照：`pd/mooncake/` ↔ 整目录覆盖；`mooncake_lc` ↔ 压缩权威；`shims/…/conn*` ↔ 旁路副本。  
- **M2 后**验收应能不依赖本表。
