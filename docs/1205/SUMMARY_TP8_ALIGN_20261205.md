# TP8 对齐 · 阶段总结（2026-12-05）

> 场景：P=a14r4n13（8 卡）、D=f14r1n16（8 卡）、4 轨、32K、C40、output 4、6 预热 + 4 正式波。

## 1. 数字对照（同一节点、同一口径）

| 臂 | 我们 | 1205 | 备注 |
|---|---:|---:|---|
| raw | **1.97–2.28 s / 36.8–37.6 tok/s** | 7.07 s / 17.79 tok/s | 我们 raw 快约 2×（它 raw 是 vendor 兼容档） |
| lc（INT4 关，f49） | 2.13–2.20 s / 34.2–35.9 tok/s | — | C40 稳定 |
| **lc（packet127）** | **2.03–2.09 s / 36.3–36.9 tok/s** | **2.18 s / 44.27 tok/s** | 我们仍慢约 17%（绝对） |
| lc 相对 raw | ≈0.98× | **2.49×** | 它的相对收益来自 raw 极慢 |

## 2. 各阶段状态

| 阶段 | 状态 | 证据 |
|---|---|---|
| P0 C40 稳定 | ✅ 以 `QWEN_PD_INT4_GDN=0` 交付；❌ INT4 路径 VMFault 未修（已排除 8 类假设） | `FIX_C40_STABILITY_20261205.md` §7–§11 |
| P1 packet127 | ✅ 在线集成，8 rank READY，10 波全绿，36.3–36.9 tok/s | `PORT_PACKET127_20261205.md` |
| P2 bulk256 | ❌ 三种帧长（128/256/512）都在请求期失败（`LC67 frame error 10` / 进程 abort） | `PORT_BULK256_20261205.md` |
| P3 selected153 | ✅ 随 packet127 生效（READY 日志 `selected153=1 full153=1`）；加速未单独量化 | `PORT_PACKET127` §5 |
| P4 前缀帧复用 | ⚠ 代码在 import 时已安装（`install_prefix_reuse(PacketFrames)`），但日志未见命中 | 待确认触发条件 |
| P5 汇总 | ⚠ 32K/C40 已测；48/64K 未测 | 本文 §1 |

## 3. 关键结论

1. **packet127 是我们目前最好的 LC 路径**：C40 稳定（0 VMFault）、36.3–36.9 tok/s，比旧 f49 路径（34.2–35.9）快约 3%，TTFT 从 2.13–2.20 s 降到 2.03–2.09 s。
2. **bulk（`KVSERVE_PD_BULK_ENCODE=1`）在三种帧长下都失败**，是纯原生帧格式对接问题，不是并发问题（失败时 0 VMFault，且有 `QWEN_BULK_ENCODE pages=64` 日志）。
3. **GDN INT4 的 VMFault 与 packet127 无关**：packet127 + INT4 仍崩（139 处）。
4. 与 1205 的绝对差距（44.27 vs 36.9 tok/s）主要来自它 raw 基线慢带来的额外收益空间 + 我们尚未跑通的 bulk/前缀复用。

## 4. 下一轮优先级

1. 修 bulk：对比 `pd_bulk_encoder.BulkEncoder.encode` 与 `libpd-packet-copy-bulk.so` 的入参（desc 布局/长度上限/帧缓冲大小），先用离线脚本复现 `LC67 frame error 10`；
2. 确认 P4 触发条件（为何 `prefix_reuse` 没有日志），并量化「相同前缀只编码一次」；
3. P5：48K/64K 各跑一次（packet127，C40），完成对照表。


## 5. P5 三档实测（packet127 + `QWEN_PD_INT4_GDN=0`，C40，6 预热 + 4 正式波）

| 长度 | TTFT p50（正式 4 波） | TPOT | 输出吞吐 | VMFault | 证据 |
|---|---|---:|---:|---:|---|
| 32K | 2 082 / 2 070 / 2 035 / 2 053 ms | 433–440 ms | **36.3–36.9 tok/s** | 0 | `runs/p30-packet127` |
| 48K | 2 327 / 2 293 / 2 311 / 2 297 ms | 448–457 ms | **33.9–34.3 tok/s** | 0 | `runs/p35-p127-l48` |
| 64K | 3 114 / 3 114 / 3 057 / 3 012 ms | 435–452 ms | **28.0–28.5 tok/s** | 0 | `runs/p36-p127-l64` |

同口径对照：

| 项 | 我们（packet127） | 1205 |
|---|---:|---:|
| 32K raw | 1.97–2.28 s / 36.8–37.6 tok/s | 7.07 s / 17.79 tok/s |
| 32K lc | 2.03–2.09 s / 36.3–36.9 tok/s | 2.18 s / 44.27 tok/s |
| 32K lc/raw | ≈0.98× | 2.49× |

**结论**：packet127 让三档都在 C40 稳定（0 VMFault），绝对吞吐 36.6 / 34.1 / 28.2 tok/s；
与 1205 的 44.27 tok/s（仅 32K）相比仍慢约 17%，差距待 bulk（P2）与前缀复用（P4）补齐后复测。

## 6. 踩到的新坑（已记录）

- **登录节点 `/` 分区 100% 满**会导致 `run_e2e.sh` 的 `mktemp` 失败（`cannot create temp file for here-document`）；
  规避：`export TMPDIR=/public/home/wufan3/tmp`（`/public` 有 948 GB 空闲）。


## 7. 更新（2026-12-06）：decode graph 默认开启后的三档

| 长度 | TTFT p50 | TPOT | 输出吞吐 | 与 1205 F 对比 |
|---|---:|---:|---:|---|
| 32K | 2 025 ms | 399 ms | 38.61 tok/s | 2 038 / 402 / 38.02（我们已持平略优） |
| 48K | 2 232 ms | 417 ms | 35.81 tok/s | 未测 |
| 64K | 2 996 ms | 393 ms | 29.43 tok/s | 未测 |

改动：`harness/pd/container.sh` 的 decode graph 默认从 `--disable-cuda-graph` 改为
`--cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode 20 --cuda-graph-bs-decode 1 2 4 8 12 16 20`；
回退用 `KVSERVE_DECODE_GRAPH_ARGS="--disable-cuda-graph"`。
详细分析与证据见 `TPOT_THROUGHPUT_GAP_20261205.md` §6。
