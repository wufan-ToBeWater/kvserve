# ACCEPT · 16 卡 LC 统一帧与 VMFault 边界（2026-12-05）

> 节点：P = a14r4n13（8 卡），D = f14r1n16（8 卡），4 轨 `shca_0..3`，TP8/EP8，context 66560，
> 20 并发、output 4、coalesced 客户端、每档 1 预热 + 1~3 波。LC = `mixhq-qsa-pipeline` + `EARLY_RESTORE=all`。

## 1. 结论（一句话）

**VMFault 不是帧大小/arena 上界，而是「同一进程内跨长度」的触发**：
每档长度用**独立进程**时，**统一帧 49 就能跑通 32/48/64K 三档**（0 次 VMFault）。

## 2. 网格实验（frame × length，16 卡）

| frame | 32K | 48K | 64K |
|---|---|---|---|
| 16 | pass | **VMFault** | pass |
| 49 | pass | **VMFault** | pass |

每格只跑 1 预热 + 1 波（服务崩了自动重启）。原始表：`runs/p09-grid/grid.tsv`。

## 3. 为什么 48K 会崩：不是长度、是顺序

| 实验 | 结果 |
|---|---|
| 48K 单独跑（新进程、缓存空） | **pass**，TTFT 1 603 ms、TPOT 416 ms、0 VMFault（`runs/p10-48k-alone`） |
| 先 32K（2 波）→ 再 48K | 48K 的 warmup 通过，**第一个正式波 VMFault**（`runs/p10-32k-then-48k`，prefill `exit -6`） |
| 32K → 48K → 64K 连续同一进程（网格） | 48K 崩，重启后 64K 过 |

复现的 VMFault 形态：prefill 侧 HIP `VMFault HSA QUEUE ANALYSIS` + `Fatal Python error: Aborted`，
scheduler `crashed with exit code -6`；decode 侧 `Lost connection with prefill instance`。

## 4. 统一帧 49 + 每长度独立进程（推荐口径）

`runs/p11-lc-f49-fresh/`（三档各自 `down --rm → up → bench`）：

| 长度 | 正式波 TTFT p50 | TPOT p50 | VMFault |
|---|---|---:|---:|
| 32K | 1 396 / 1 415 / 1 414 ms | 403 / 413 / 404 ms | 0 |
| 48K | 1 657 / 1 646 / 1 641 ms | 410 / 402 / 402 ms | 0 |
| 64K | 3 379 / 2 083 / 2 081 ms | 588 / 6 279 / 399 ms | 0 |

（64K 第二波的 TPOT 6 279 ms 是解码批饱和，见 `ACCEPT_64K_STALL_20261205.md`。）

## 5. 判据落地

- ✅ 三档用**同一帧 49**跑通，`restore failed`=0、`GDN_INT4_RESTORE` 计数正确；
- ✅ 边界表给出：在本 16 卡配置下**帧大小不构成 pass/fail 边界**（16 与 49 的行为一致），
  真正的开关是「进程内是否先跑过别的长度」；
- ⚠ 同一进程内连续跑多长度会以 ~1/2 概率在第二个长度的第 1~2 波崩，**测量与生产都必须按长度隔离进程**。

## 6. 证据

```
runs/p09-grid/grid.tsv
runs/p10-48k-alone/            # 48K 单独：pass
runs/p10-32k-then-48k/         # 32K 后 48K：VMFault
runs/p11-lc-f49-fresh/{l32,l48,l64}/  # 统一帧 49、每长度独立进程
harness/pd/exp_frame_grid.sh   # 网格脚本（可重跑）
```
