# docs/1204 · kvserve ↔ KVServe_DCU_Release 对齐工作

| 文件 | 内容 |
|---|---|
| `PLAN_REMAINING_20261204.md` | **主方案**：目标口径（Release acceptance）、功能对齐矩阵（23+4 模块）、性能现状 vs 目标、剩余任务 P0/P1/P2（含验收判据与命令）、风险与交付物 |
| `PROMPT_NEXT_SESSION.md` | 下一个会话可直接复制的 prompt（背景、口径、现场事实、执行顺序、铁律、交付物） |

## 证据（不在本目录，避免重复占空间）

- 本仓复现报告（§1 功能、§2 A/B、§9 ACK 根因、§11 新节点复测）：`kvserve/runs/report-20261203/REPORT_KVSERVE_AB_20261203.md`
- 各臂 min/median/max：`kvserve/runs/matrix/summary.json`
- 原始样本日志：`kvserve/runs/matrix/{raw,lc49,lc_early,lc98,lc98_early}/s*/`
- Release 目标：`KVServe_DCU_Release/docs/results/release_acceptance.json`、`pd_coalesced_reference.md`

## 验收记录模板

每完成一项任务，在本目录新增 `ACCEPT_<任务号>_<YYYYMMDD>.md`：

```
# ACCEPT P0-1 (2026-12-05)
场景：32K / 并发20 / output4 / TP2(卡片 0,1) / prefill graph off + decode graph on
命令：<逐条可复现>
数字：raw TTFT P50=…、lc=…（−x%）；吞吐 …→… req/s；压缩比 …；首 token 20/20
判定：判据 1..5 逐条 pass/fail
证据：runs/release32k/… （日志/JSONL 路径）
遗留：…
```
