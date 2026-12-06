# ACCEPT · lc 性能差距分析（P4）· 2026-12-05

## 1. 前提变了：先看两边 lc 是否可跑

| | 16 卡（TP8） | TP2（它的设计点） |
|---|---|---|
| kvserve（我们） | ✅ 可跑（统一帧 49 + 每长度独立进程），32K 1 396 / 48K 1 641 / 64K 2 081–3 379 ms | ✅ 可跑 |
| Release_1202 | ❌ `QSA replica requires TP2`；打 skip 补丁后 ❌ `Invalid fused LC frame` | ❌ 同样 `Invalid fused LC frame` |

⇒ **在当前镜像（`461f8146`）上，Release_1202 的 lc 根本跑不出数字**，所以
「我们的 lc 提升比它差」这个判断**无法用它自己的运行结果来判定**。本轮不做无依据的结论，
下面给出两条可执行的替代路径，以及已经确认的、与「补齐差距」直接相关的差异清单。

## 2. 已确认的差异（来自它的 launch_worker.sh 与 overlay 清单）

它的 16 卡 launch 比我们的 `harness/pd` 多挂了**模型计算侧**的补丁（与 LC 无关，但影响两端 raw/lc 的绝对值）：

| 类别 | 它挂载的文件 | 我们的对应 |
|---|---|---|
| 模型实现 | `hc-kernels/qwen4_exp.py` → `models/qwen4_exp.py` | 未覆盖（用镜像内版本） |
| HyperConnection | `hc-kernels/{hyperconnection,hc_packed,hc_adjacent,hc_recompute,hc_folded}.py` | 未覆盖 |
| GDN kernel | `gdn-overlay/{chunk_fwd,chunk_delta_h,gdn_kkt_filled,gdn_kkt_grouped}.py` | 未覆盖 |
| 预填 GDN 布局 / 量化 | `profiling/{gdn_layout.py,lightop_int8.py,quant_runtime.py}` | 未覆盖 |
| decode CUDA graph | `--cuda-graph-backend-decode breakable --cuda-graph-bs-decode 1 2 4 8 12 16 20` | 我们默认 graph 开，但 capture 策略不同 |
| 前缀缓存 | `--mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 120` | 我们 `COALESCED` 模式下未开 |
| 并行状态 | `hc-kernels/parallel_state.py` | 未覆盖 |

这正是 `ACCEPT_RELEASE1202_16C` §1 里它 32K raw ≈ 我们、48/64K 略慢的合理解释方向之一：
它的补丁偏向 prefill 计算，而 64K 的主要成本在 decode 侧。

## 3. 能直接做的「补齐」清单（按性价比排序）

1. **把它的 4 组模型侧补丁搬进 kvserve 的 shim**（`qwen4_exp.py`、`hc-*`、`gdn-overlay`、`profiling/*`），
   逐组单变量测 32K：这一步最可能补上 prefill 侧差距，且与 LC 解耦、风险可控。
2. **对齐 decode CUDA graph 的 capture 策略**（它的 bs 集合 `1 2 4 8 12 16 20` 覆盖了 20 并发）；
   我们此前只测过默认 capture（32K lc 1 394 ms / 30.5 tok/s，比 raw 慢 12%）。
3. **前缀缓存策略对齐**（`--mamba-radix-cache-strategy extra_buffer` + `max-mamba-cache-size`）：
   对「20 条 32K 前缀 + 128 token」这种场景直接影响 mamba/GDN 态的复用率。
4. **LC 本身**：由于它的 frame48+D256 是坏的，**我们不该去对齐它的 D256 融合路径**；
   我们当前「D256 默认关 + 普通 LC 路径」就是更可用的选择，保持即可。

## 4. 判据状态

- P4 的原始判据（「我们的 lc 提升 ≥ 它的」）**无法在运行层面判定**（它跑不出 lc 数字）；
- 已完成的替代判断：16 卡 raw 我们 1 287/1 455/1 904 vs 它 1 300/1 620/2 200 —— **我们不落后**；
- 下一步（真要做「补齐」）：按 §3 第 1~3 项移植 + 复测 32K raw/lc，再做 48/64K。

## 5. 证据

```
release1202-run2/lc-overlay/qwen_qsa_replica.py      # TP2 硬约束 + 我们的 skip 补丁位置
release1202-run2/fp8-qsa-raw-*.log                   # raw 16 卡（含 --cuda-graph-* 参数）
release1202-run2/mixhq-qsa-frame48-*.log             # lc 启动失败 / Invalid fused LC frame
kvserve/runs/p12-r1202-raw/                          # 我们的客户端测它 raw
kvserve/docs/1204/ACCEPT_RELEASE1202_16C_20261205.md
kvserve/docs/1204/ACCEPT_FRAME_BOUNDARY_20261205.md
```
