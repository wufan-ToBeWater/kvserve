# 任务：让 kvserve 在 Qwen 上的功能与性能对齐 KVServe_DCU_Release（Release 口径）

> 把本文件全文作为 prompt 使用。上下文、判据、命令、坑都在里面，不要重复探索已完成的部分。

## 0. 背景与目标

- `kvserve/` 是 `KVServe_DCU_Release/` 的重构（方案见 `kvserve/docs/10–14`），**功能与性能都应与其对 Qwen 的表现对齐**。
- 已确认：代码结构迁移基本完成、压缩比已对齐（本仓 5.51–5.68×，Release 5.35× attention / 5.63–5.71× 总）、P/D + LC 端到端已跑通。
- **未确认**：性能对齐。Release 的 LC 在「32K/20 并发/TP2/decode graph 开」下比 raw **快 17–20%**；
  本仓现有数据是「16K/8 并发/TP8/无 graph」下比 raw **慢 4.6–14.4%**。口径不同，不能直接比。
- 你的任务：**先把口径对齐并复现 Release 场景，再逐项补齐未验证的 Release 默认能力，最终给出 release-parity 验收结论。**
- 详细背景、功能矩阵、任务拆解见：`kvserve/docs/1204/PLAN_REMAINING_20261204.md`（先读它）。

## 1. 目标口径（Release，别自创）

```
length=32768（再补 48K/64K）, concurrency=20, output=4, nodes=2 × 2 卡（TP2，卡片 6,7）,
graph_requested={prefill:false, decode:true},
每波 20 条同批、补算 128 token（history hit ≈ 32640）
```
对齐判据（每臂 ≥3 波，raw/lc 交替，取中位数）：
1. lc 的 TTFT P50 ≤ raw × 0.85（Release 为 ×0.80）；
2. 整批吞吐 ≥ raw × 1.25（Release +42%）；
3. 总压缩比 ≥ 5.5×；
4. 首 token 20/20 一致；
5. `restore failed`=0、`Incompatible KVServe LC peer`=0、`paced_rows`=0。

## 2. 现场事实（已核实，勿重做）

- 工作区：`/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/kvserve`
- 镜像：`sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5`
  （tar 在 `KVServe_DCU_Release_1130/images/sglang-*.tar.gz`，新节点用 `docker load` 加载，耗时 ~3.5 min/节点）
- 新节点上已验证的基线（16K/8/TP8）：raw 12.43 tok/s、TTFT 4.669/2.413 s；lc(frame49+early) 11.46 tok/s、4.884/2.761 s；
  `GDN_INT4_POOL encoded_slot_bytes=1880352`、`GDN_INT4_RESTORE`=请求数×8。
- 已有工具（可直接用，勿重写）：
  - `runs/exp-matrix.sh`：交错采样器（每样本 down --rm → up → smoke → bench，侧信道校验，`DRY_RUN=1` 干跑）
  - `harness/pd/analyze/{ab_compare,ab_matrix,phase_budget,early_restore_check}.py`
  - 配置：`runs/ab-raw.env`、`runs/ab-lc.env`(frame49)、`runs/ab-lc-early.env`(+early=all)、
    `runs/ab-lc-98*.env`、`runs/ab-lc-64k.env`/`runs/ab-raw-64k.env`（2 卡/节点、context 66560、NUMA 0 3，**未验证**）
- 已知坑（都踩过，别再踩）：
  1. `pam_slurm_adopt`：作业不在跑就 ssh 被拒；先 `scontrol show job <JOBID>`。
  2. 镜像/容器：容器日志经 `/runs` 挂载直接落在 `KVSERVE_RUN_DIR`；**不要**再 `cp runs/qwen-*.log`（会覆盖成历史日志）。
  3. NFS 属性缓存：刚写好的 jsonl 会短暂显示 0 字节（采样器已加 10 s 重试）。
  4. `qsa_replica` 只在 **TP2** 建得出来；TP8 会 `QSA replication requires a contiguous TP2 BF16 index pool`。
  5. early-restore 需要双 slot（`QWEN_BENCH_PIPELINE=on` 且两角色对称）；给 decode 硬编码 `pipeline=off` 会导致
     `Incompatible KVServe LC peer`。
  6. 健康检查用**容器内** curl（host 上 curl 12.x 会 000）。
  7. 首次请求有 170–340 s 的 Triton JIT，必须先用 512 smoke 吸收，否则 TTFT 数据全废。

## 3. 执行顺序

### 步骤 1（P1-2，动手前唯一允许的改动）：把 Release 客户端接进 harness
- 目标：`run_e2e.sh bench <P> <D> --mode coalesced`（以及 `--mode prefix`）能跑出与
  `KVServe_DCU_Release/benchmarks/pd/coalesced_client.py` 同口径的 JSONL。
- 参考实现：Release 客户端用 `QWEN_TUNE_LENGTHS / KVSERVE_PD_ROUNDS / KVSERVE_PD_WARMUP_ROUNDS /
  KVSERVE_PD_OUTPUT / QWEN_BENCH_PROFILE`；`container.sh client` 里按 `mode` 分派，参数透传照 `ab` 模式。
- 验收：干跑打印正确命令；一次 512 smoke 能通；字段与 Release JSONL 可比（length/concurrency/rounds/ttft/tpot/吞吐）。

### 步骤 2（P0-1）：复现 Release 场景
- 用 `runs/ab-raw-64k.env` / `runs/ab-lc-64k.env`（2 卡/节点）。上 32K 前必须先 512 smoke；
  OOM 就退 `KVSERVE_PD_CONTEXT_LENGTH=33792` / length 32768。
- 预热 + 3 波 × 20 条，raw/lc 交替；lc 用 `frame=49 + early=all`（`runs/ab-lc-early.env` 改 2 卡即可）与
  `dedup=ab` 两组。
- 产出：`runs/release32k/{raw,lc,lc_dedup}/w<k>/` + 一张对比表（TTFT P50/P95、吞吐 req/s、压缩比、RMS 字节）。

### 步骤 3（P0-3）：TP2 下的 replica / dedup / early
- 先确认启动日志 `KVServe LC ready ... early_restore=all` 且没有 `QSA replication ...` 报错；
- 三组对照：dedup=off / dedup=ab / dedup=ab+early=all；记录 `ready_wait_ms`、`ack_ms`、`QWEN_QSA_*` 字节。

### 步骤 4（P0-2）：decode CUDA graph
- `KVSERVE_DECODE_GRAPH_ARGS=` 打开 decode graph，抓完整 traceback；
- 判定是 refactor 漏迁还是环境限制；**不要**为了让 graph 通过去改模型侧语义。

### 步骤 5（P1-1/P1-3）：开关级 A/B 与无 mount 门禁
- 单变量：`AUX_OVERLAP` / `PACKED_SYMBOLS` / `DEFERRED_DECODE_KV_RELEASE` / frame48 profile；
- 无 mount：干净容器 `pip install "kvserve[sglang,qwen]"`，`KVSERVE_ENABLE=1` 起 P/D（docs/13 §4 四条）。

## 4. 铁律

1. 只用给你的节点/作业；不要申请新作业，不要 scancel 别人的作业，不要动别人前缀的容器。
2. 每波都要侧信道校验（jsonl 非空、summary 行数、`GDN_INT4_RESTORE`=请求数×8、0 失败、0 peer、`paced_rows=0`）。
3. 剔除 `bootstrap_duration > 2 s` 的波次；每臂 ≥3 波取中位数；单波差异 <1 s 不当结论。
4. 所有结论必须标场景（长度/并发/卡数/图），禁止跨口径比较。
5. 未验证的东西标「未验证」；改了代码要写清「改了什么/为什么/默认是否关闭」。

## 5. 交付物（全部落盘）

- 验收记录：`kvserve/docs/1204/ACCEPT_P0-1_<日期>.md`（场景/命令/数字/判定/证据路径），其余任务同理；
- 每次采样的原生日志留在 `runs/<场景>/...`；
- 更新 `kvserve/docs/1204/PLAN_REMAINING_20261204.md` 的任务状态；
- 结尾给出：5 条判据逐条 pass/fail + 证据位置，以及「还差什么才能宣布 release-parity」。
