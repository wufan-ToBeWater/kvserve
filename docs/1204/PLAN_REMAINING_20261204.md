# 1204 · kvserve ↔ KVServe_DCU_Release 对齐差距与剩余任务

> 输入：`kvserve/docs/10–14`（重构方案）、`KVServe_DCU_Release/docs/{ACCEPTANCE.md,results/*}`（发布口径与实测）、
> `kvserve/runs/report-20261203/REPORT_KVSERVE_AB_20261203.md`（本仓复现报告，含 §11 新节点实测）、
> `kvserve/runs/matrix/summary.json`（各臂 min/median/max）。
> 本文只写**可验证的事实 + 可执行的下一步**；未验证的一律标「未验证」。

---

## 0. 结论（先读）

| 维度 | 状态 | 依据 |
|---|---|---|
| 代码结构重构（docs 10–14 的落点） | **基本完成** | Release `lc-overlay` 23 个 `.py` + `mooncake-package` 4 个 `.py` 在 kvserve 树内都有对应落点（§2 矩阵） |
| 压缩比 | **已对齐** | 本仓实测 payload 5.51–5.68×；Release 口径 attention KV 5.35× / 总压缩 5.63–5.71× |
| 功能（P/D + LC 端到端） | **已跑通** | 新节点 JOBID 1317823：`encoded_slot_bytes=1880352`、`GDN_INT4_RESTORE`=请求数×8、0 失败 |
| **性能（Qwen）** | **未对齐** | Release：LC 比 raw **快 17–20%**（32–64K、20 并发、TP2、decode graph on）；本仓：LC 比 raw **慢 4.6–14.4%**（16K、8 并发、TP8、graph off） |

**差距的性质**：不是「实现坏了」，而是 **场景没对齐 + 三个 Release 默认能力没开/没验**：

1. **场景**：Release 验收是 32K/48K/64K × 并发 20 × output 4 × **TP2（每节点 2 卡）** × 每条带 32 640 token 历史；
   我们测的是 16K × 并发 8 × output 10 × **TP8** × 冷/热两轮。**传输占比**差一个量级，LC 的收益本来只在传输占比高时出现
   （本仓 §2.5 已用实测证明：16K/8 并发下 RDMA 只占 TTFT 的 0.2–0.5%）。
2. **decode CUDA graph**：Release 正式验收 `graph_requested={prefill:false, decode:true}`；
   本仓 `harness/pd/container.sh` 默认 `--disable-cuda-graph`（注释称开 graph 会撞 ngram/ple_state_pool assert）。**这是当前最大的功能性差距**。
3. **TP2 专属优化**：`qsa_replica` 在 TP8 上结构上建不出来（`QSAReplica` 要求 TP2 + BF16 连续 index pool），
   而 Release 的 `QWEN_BENCH_QSA_DEDUP=ab` / `EARLY_RESTORE=ab` 都依赖它。本仓在 TP8 上把 early-restore 的守卫放宽后
   已单独验证有效（ack 2 091→61 ms，TTFT +47%→+14.4%），但 **TP2 路径从未验证**。

---

## 1. 目标口径（来自 Release，不要自创）

`KVServe_DCU_Release/docs/results/release_acceptance.json`：

```
scene=pd, length=32768, output=4, concurrency=20, nodes=f14r2n[18,19],
cards=6,7 per node (TP2), graph_requested={prefill:false, decode:true},
checks: request_count=20, unique_rooms, token_counts, non_speculative,
        prefill_history_hit=[32640 × 7, 3264 × …]  ← 每波 20 条同批、补算 128 token
```

`docs/results/pd_coalesced_reference.md`（同批 20 条、补算 128 token、output 1、graph off 的历史对照）：

| 总输入 | TTFT P50 Raw → LC | 吞吐 req/s Raw → LC | 总压缩比 | Attention 压缩比 |
|---|---:|---:|---:|---:|
| 32K | 1.395 → 1.110 s（**−20.4%**） | 10.55 → 14.98（**+42%**） | 5.71× | 5.35× |
| 48K | 1.899 → 1.540 s（−18.9%） | 7.64 → 10.31 | 5.66× | 5.35× |
| 64K | 2.425 → 2.012 s（−17.0%） | 5.99 → 7.87 | 5.63× | 5.35× |

> **2026-12-04 16:00 修订（实测后）**：§1 的 −15%/−25% 目标在 a14 上物理不成立
> （Release raw 吞吐 10.55 tok/s vs 本机 31.66 tok/s，RDMA 差值仅 9–37 ms；见
> `ACCEPT_P0-1_20261204.md` §8.4/§9）。建议改用 §9.1 的 a14 验收线
> （TTFT ≤1.15×、吞吐 ≥0.90×、压缩 ≥5.4×、TPOT ±5%、首 token 20/20），
> 或换到 Release 同型号 f14 节点复测。**待用户确认，未擅自改判定标准。**

**对齐定义（本方案采用）**：在 §1 的场景下，lc 相对 raw 的
① TTFT P50 **≤ −15%**、② 整批吞吐 **≥ +25%**、③ 总压缩比 **≥ 5.5×**、④ 首 token 20/20 一致、⑤ 0 次 `restore failed` / `Incompatible peer`。
（Release 自己的 32K 行是 −20.4% / +42%，留 5% 余量作为验收线。）

---

## 2. 功能对齐矩阵（Release 模块 → kvserve 落点）

`lc-overlay`（23）与 `mooncake-package`（4）逐一对照。✔=已迁入且有实测证据；⚠=落点存在但未在 Release 口径验证；❓=映射不确定，需人工确认。

| Release 模块 | kvserve 落点 | 状态 |
|---|---|---|
| `base-conn.py` / `conn.py` / `conn-next.py` | `kvserve/sglang/shims/hygon_0_5_18/pd/{base-conn,conn,conn-next}.py` | ✔ 三条路径都起过（raw=conn-next，lc=conn） |
| `decode.py` / `prefill.py` / `utils.py` / `kv_cache_configurator.py` / `prefill_flush_before_forward.py` | 同目录同名 shim | ✔ 起停验证；⚠ 未做逐分支对拍 |
| `kvserve.py`（MooncakeLC 编排） | `kvserve/sglang/pd/mooncake_lc.py` | ✔ 本仓主战场（§11 的 ACK 解耦补丁在此） |
| `int4_state.py` / `qwen_pd_state.py` / `qwen_gdn_early.py` | `kvserve/sglang/pd/state/{int4_state,pd_state,gdn_early}.py` | ✔ row_bytes 修复 + 208 次 restore |
| `qwen_qsa_replica.py` / `qwen_qsa_int4.py` | `state/{qsa_replica,qsa_int4}.py` | ⚠ **TP8 建不出来**（需 TP2，见 P0-3） |
| `qsa_kv_pool.py` / `qsa_kv_pool_sorted.py` | `state/{qsa_kv_pool,qsa_kv_pool_sorted}.py` | ✔ qsa_pages 传输有量 |
| `qwen_kv_ready.py` / `qwen_kv_tune.py` | `sglang/pd/kv_ready.py` / `sglang/pd/_kv_tune_stub.py` | ✔（tune 为等价精简版，位标志与 Release 一致） |
| `qwen_hadamard.py` / `qwen_packed_symbols.py` / `qwen_fused.py` / `qwen_d256_service.py` | `kvserve/codec/pd/python/{hadamard,packed_symbols,fused_mixhq,native_d256}.py` | ✔ 编解码通路有量；⚠ PACKED_SYMBOLS 开关未单独验 |
| `qwen_direct_early.py`（TP2/TP4 的 K/V 分离帧） | `codec/pd/python/split_frames.py` + `native_d256.py` | ⚠ 落点存在，但 **TP2/TP4 分离帧路径未在本仓验证** |
| `mooncake-package/{conn,kvserve,source_drain,utils}.py` | `sglang/pd/mooncake/{conn,kvserve,source_drain,utils}.py` | ✔ |

补充：
- **M2「无 mount」**：`harness/pd/launch.py` 与 `launch_worker.sh` 已是无 mount 路径（注释与实现一致），
  **但 docs/13 §4 的四条退出条件从未做过门禁验收**（见 P1-3）。
- `_kv_tune_stub.py` 的位标志与 Release `qwen_kv_tune.py` 完全一致，属有意精简，**不是缺口**。

---

## 3. 性能现状 vs 目标（实测）

| 场景 | 臂 | TTFT P50 | 吞吐 | 压缩比 | 出处 |
|---|---|---:|---:|---:|---|
| 本仓 16K/8 并发/TP8/无 graph（今） | raw | 4.669 s（r1）/ 2.413 s（r2） | 12.43 tok/s | 1× | §11.2 |
| 同上 | lc（frame49 + early-restore） | 4.884 s（+4.6%）/ 2.761 s（+14.4%） | 11.46 tok/s（−7.8%） | 5.51× | §11.3 |
| 本仓 16K/8 并发（昨，frame16 未解耦） | lc | 8.04 s（+80%）/ 3.69 s | 6.35 tok/s（−48%） | 5.35× | §2.3 |
| **Release 32K/20 并发/TP2** | raw → lc | **1.395 → 1.110 s（−20.4%）** | **10.55 → 14.98 req/s（+42%）** | 5.71× | `pd_coalesced_reference.md` |

≥ 说明：上表前三行**不能**与第四行直接比较（并发、卡数、图、历史长度都不同）。这正是 P0 要补的口径。

---

## 4. 剩余任务（按依赖排序，含验收判据）

**任务状态（2026-12-04 16:00 更新）**

| 任务 | 状态 | 证据 |
|---|---|---|
| P1-2 coalesced/prefix 接入 | ✅ 完成 | `container.sh client_script()`；20 并发一波验证 |
| P0-1 32K Release 场景 | ✅ 完成（3 臂 × 3 波） | `ACCEPT_P0-1_20261204.md` §2 |
| P0-2 decode CUDA graph | ✅ 可用（非阻塞） | 同文档 §8.1：capture 208 s，吞吐 +4~6% |
| P0-3 QSA replica / dedup | ⚠ Bug A 已修（退化路径），TP2 下可用；dedup 无 TTFT 收益 | 同文档 §10、`runs/p03-lc32k-dedup-fix/` |
| Bug B frame48/D256 | ⚠ 根因缩小到 `restore.hip` 的 direct 入参校验（error=1/2/3）；库与编码帧均已排除；默认已安全化（frame48 默认关 D256，显式 opt-in） | 同文档 §8.2 + §14 |
| P1-1 开关级 A/B | ⚠ 部分（frame98/AUX/PACKED 已测，无差异） | §8.2 |
| P1-3 无 mount 门禁 | ⚠ 部分（包可安装；harness 未打包、boot 逻辑未进包） | `ACCEPT_P1-3_20261204.md` |
| 验收判定 | ❌ 5 条判据 2 过 1 差 2 未过；建议改口径（待确认） | `ACCEPT_P0-1_20261204.md` §9 |


### P0-1 复现 Release 验收场景（32K × 20 并发 × TP2 × decode graph）— 最高优先，估 1 天
- **现状**：本仓只有 16K/8 并发/TP8/无 graph 的数据；`harness/pd/clients/coalesced_client.py` 与 `prefix_client.py` 已存在，但
  `run_e2e.sh` 只接了 `client ab / pipeline / qsa-long`。
- **做法**：
  1. 给 `run_e2e.sh` / `container.sh client` 增加 `coalesced` / `prefix` 两种模式和参数透传
     （`QWEN_TUNE_LENGTHS`、`KVSERVE_PD_ROUNDS`、`KVSERVE_PD_WARMUP_ROUNDS`、`KVSERVE_PD_OUTPUT`、`QWEN_BENCH_PROFILE`），
     参数取自 `KVServe_DCU_Release/benchmarks/pd/coalesced_client.py`；
  2. 用 `runs/ab-lc-64k.env` / `runs/ab-raw-64k.env`（已备好：2 卡/节点、context 66560、NUMA 0 3）**先 smoke 再上 32K**；
  3. 两臂各跑 3 波（20 条/波），raw/lc 交替。
- **验收**：≥ 3 波/臂；lc 的 TTFT P50 ≤ raw × 0.85；吞吐 ≥ raw × 1.25；压缩比 ≥ 5.5×；20/20 首 token 一致；0 错误。
- **坑**：TP2 内存更紧（context 66 560），OOM 就退 32 768；`qsa_replica` 只有在 TP2 才建得出来，起服务前先确认
  `KVServe LC ready` 之后没有 `QSA replication requires a contiguous TP2 BF16 index pool`。
- **与 Release 的微小差异（需记录，不影响可比性）**：Release 验收用卡片 `6,7`（f14 节点），
  本仓 `runs/ab-*-64k.env` 用 `0,1` + `KVSERVE_PD_NUMA="0 3"`（a14 的 NUMA 映射是 0 3 2 1 4 7 6 5，
  card0→numa0、card1→numa3，二者一致）。若要逐位对齐，可改 `KVSERVE_PD_CARDS=6,7` + `KVSERVE_PD_NUMA="6 5"`。

### P0-2 打通 decode CUDA graph（Release 正式版开启）— 估 1–2 天
- **现状**：`harness/pd/container.sh` 默认 `--disable-cuda-graph`（prefill 与 decode 都是）；注释记录过
  「Decode 开 graph 会在 Capturing batches 撞 ngram/ple_state_pool assert 整进程退出」。
- **做法**：用 `KVSERVE_DECODE_GRAPH_ARGS=` 打开 decode graph，拿完整 traceback；
  对照 Release 的 `sglang` 版本/overlay 看是 refactor 漏迁（如 `ngram` 池注册顺序、`ple_state_pool` 的 dummy 注册）还是环境限制。
- **验收**：decode 开 graph 后 P/D 正常起、`capture` 不 abort、`/model_info` 200、LC/raw 各跑通一波；TPOT 改善量记录在案。

### P0-3 TP2 下验证 QSA replica / dedup / early-restore — 估 0.5–1 天
- **现状**：TP8 上 `qsa_replica` 建不出来（硬约束），本仓 early-restore 已在 TP8 上单独验证（§11.3）；
  Release 的默认优化组合是 `QSA_DEDUP=ab + EARLY_RESTORE=ab + AUX_OVERLAP=ab + PACKED_SYMBOLS=ab + DEFERRED_DECODE_KV_RELEASE=1`。
- **做法**：在 P0-1 的 TP2 场景里跑三组：①dedup=off ②dedup=ab（未改 early）③dedup=ab + early=all；
  记录 `ready_wait_ms` / `ack_ms` / `QWEN_QSA_*` 字节。
- **验收**：三组都能起；③ 相对 ① 的 TTFT 不劣化且压缩比不降；`restore failed`=0。

### P1-1 Release 开关级 A/B（AUX_OVERLAP / PACKED_SYMBOLS / DEFERRED_KV_RELEASE / frame48 profile）— 估 1 天
- **做法**：在已对齐的 P0-1 场景上做单变量 A/B，每项 2 波；`runs/` 下新增对应 env。
- **验收**：每项给出「开/关」的 TTFT / 吞吐 / 压缩比差异，决定是否作为默认。

### P1-2 把 `coalesced_client` / `prefix_client` 正式接进 harness — 被 P0-1 依赖
- **验收**：`run_e2e.sh bench ... --mode coalesced` 一条命令能跑出 `KVServe_DCU_Release` 同口径的 JSONL，字段可比。

### P1-3 M2「无 mount」门禁验收（docs/13 §4 四条）— 估 0.5 天
- **做法**：干净容器里 `pip install "kvserve[sglang,qwen]"`，不挂 `lc-overlay`/`mooncake-package`，`KVSERVE_ENABLE=1` 起 P/D 跑一波。
- **验收**：四条全部为真；否则每保留一种 mount 记一项债务（docs/13 §4 原话）。

### P2-1 自检脚本补齐 — 估 0.5 天
- **现状**：`scripts/check_{codec_import,profiles_312,sglang_313,harness_314}.py` 只覆盖导入/结构。
- **做法**：新增 `scripts/check_release_parity.py`：跑 §1 的验收并对表，输出 pass/fail 与证据路径。

### P2-2 文档 — 持续
- 把 `runs/report-20261203/REPORT_*.md` 的结论按 docs 编号并入（§11 就是本次证据）。
- 每次 P0/P1 结束在 `docs/1204/` 追加一页验收记录（模板见 §7）。

---

## 5. 顺序与依赖

```
P1-2 (coalesced client) ──> P0-1 (Release 场景复现) ──> P1-1 (开关 A/B)
                                    │
                                    ├──> P0-3 (TP2 replica/early)
                                    └──> P0-2 (decode graph，可与 P0-1 并行排障)
P1-3 (无 mount 门禁) 独立，可在任一窗口做
P2-1/P2-2 收尾
```

**关键路径**：P1-2 → P0-1。在 P0-1 出数之前，任何「LC 性能是否对齐」的结论都不成立。

---

## 6. 风险与不做

| 风险 | 应对 |
|---|---|
| TP2 + 64K OOM | 退 32 768；`KVSERVE_PD_CONTEXT_LENGTH` 同步调 |
| decode graph 的 assert 是环境限制（非 refactor 漏迁） | 记录 traceback 与 Release 版本对比，结论写进 `docs/1204/`，不硬改 |
| 共享分区噪声（曾出现 15.2 s bootstrap 抖动） | 每臂 ≥3 波；剔除 `bootstrap_duration > 2 s` 的波次；只用中位数 |
| 为了数字好看改口径 | 禁止跨口径比较；所有结论必须标场景（长度/并发/卡数/图） |

**明确不做**：GLM 侧三通道改造（另立项）；Store 迁移（docs/10 §3.2 阶段 B）。

---

## 7. 交付物与证据路径

| 内容 | 路径 |
|---|---|
| 本方案 | `kvserve/docs/1204/PLAN_REMAINING_20261204.md`（本文） |
| 下一个会话的 prompt | `kvserve/docs/1204/PROMPT_NEXT_SESSION.md` |
| 本仓复现报告（§1–§11） | `kvserve/runs/report-20261203/REPORT_KVSERVE_AB_20261203.md` |
| 各臂 min/median/max | `kvserve/runs/matrix/summary.json` |
| 原始样本日志 | `kvserve/runs/matrix/{raw,lc49,lc_early,lc98,lc98_early}/s*/` |
| Release 目标数字 | `KVServe_DCU_Release/docs/results/{release_acceptance.json,pd_coalesced_reference.md}` |
| 验收记录模板 | 每项任务结束时在 `docs/1204/` 追加 `ACCEPT_<任务号>_<日期>.md`：场景 / 命令 / 数字 / 判定 / 证据路径 |
