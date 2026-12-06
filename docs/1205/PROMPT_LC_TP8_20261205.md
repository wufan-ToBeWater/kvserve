# 任务：修 C40 稳定性 → 按序移植 1205 的四个 LC 组件（packet127 / bulk256 / selected153 / 前缀帧复用）

> 把本文件全文当 prompt 用。节点、镜像、现状、证据、1205 组件位置、判据、命令、坑都在里面，
> 不要重复探索已完成的部分。**产物一律落盘到 `/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/kvserve/docs/1205/`**。

## 0. 目标与顺序（严格按序，每步都要有测量证据才进下一步）

| 步骤 | 目标 | 判据 |
|---|---|---|
| **P0** | 修掉我们 LC 在 **C40** 下的 `VMFault` / decode 死亡 | 32K、C40、6 预热 + 4 正式波**全部成功**，0 VMFault、0 `Decode instance could be dead`、首 token 一致率 ≥ 99% |
| **P1** | 移植 **packet127**（QSA 每页 2048 个 BF16 走 INT4 打包） | `QWEN_PACKET127_READY ... selected153` 在 8 个 rank 齐；payload 字节下降；首 token 与 raw 一致 |
| **P2** | 移植 **bulk256**（批量提交 + 256 页帧） | `pd_frame_pages=256`、bulk 提交生效；波耗时下降且不崩 |
| **P3** | 移植 **selected153**（稀疏注意力选页） | prefill 耗时下降；首 token 一致率不降 |
| **P4** | 移植**前缀帧复用**（相同 32640 前缀只编码一次） | 相同前缀只出现 1 次编码（日志可证）；payload/TTFT 下降 |
| **P5** | 汇总复测 | 32K/C40 与 1205 的 `2.49×、44.27 tok/s、TTFT 2.18 s` 对比；48/64K 各跑一次 |

**不要跳步**：P0 不过，后面每个组件都会在不稳定环境里"看起来有收益/没收益"，无法归因。

## 1. 现场事实（已核实）

- 作业 **1322471**（`rg_inf`，30 天）：`a14r4n13`（Prefill，8 卡）+ `f14r1n16`（Decode，8 卡）。
  另有 `1322573`（a14r4n[07-12]）、`1322097`（a12）不是本任务的，**不要动**。
- 镜像 `sha256:461f8146…` 两节点已加载；模型
  `/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp`。
- 我们的工作区：`/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/kvserve`。
- 1205 源码：`/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1205/KVServe_DCU_Release/`
  （**与 1202 代码树逐字节相同**，差别只在 `docs/PD_TP8.md` 记录的 TP8 预设）。
- 1205 的 TP8 参考口径（我们节点实测，`runs/p13-r1205-tp8/`）：
  raw 17.79 tok/s / TTFT p50 7.07 s / p95 7.81 s；kvserve 44.27 tok/s / 2.18 s / 2.29 s；
  TPOT 460→354 ms；payload 压缩 5.05×；→ **2.49× / 3.25×**。
  复现命令（32K/C40/output 4/warmup 6+4 波/graph off/256 页帧）：
  ```bash
  cd /public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/KVServe_DCU_Release_1205/KVServe_DCU_Release
  bash benchmarks/pd/run.sh --tp 8 --job-id 1322471 --tag pd8-runN --workdir /dev/shm/kvserve-pd8-runN \
    --node a14r4n13 --decode-node f14r1n16 --prefill-ip 12.1.14.73 --decode-ip 12.6.14.16 \
    --prefill-numa 0,3,2,1,4,7,6,5 --decode-numa 0,3,2,1,4,7,6,5 \
    --cards 0,1,2,3,4,5,6,7 --decode-cards 0,1,2,3,4,5,6,7 \
    --pd-ib '{"0":"shca_0","1":"shca_0","2":"shca_1","3":"shca_1","4":"shca_2","5":"shca_2","6":"shca_3","7":"shca_3"}' \
    --execute
  ```

## 2. 我们 LC 的现状与 C40 失败证据（P0 的出发点）

- 我方 LC 配方：`runs/ab-lc-16c.env`（8 卡/端、4 轨 `shca_0..3`、context 66560、
  `QWEN_BENCH_PIPELINE=on`、`QWEN_BENCH_EARLY_RESTORE=all`、`QWEN_BENCH_FRAME_MIB=49`、
  profile `mixhq-qsa-frame48`）。
- **C20 可用**：32K TTFT p50 1.40 s、p95 1.45 s、29.6 tok/s（`runs/p11-lc-f49-fresh/l32`）。
- **C40 崩**（`KVSERVE_PD_CONCURRENCY=40`，客户端已支持该 env）：
  - `runs/p14-lc40c/`（f49 + early=all）：prefill **`VMFault`**（`scheduler crashed with exit code -6`），
    155 处 VMFault 关键字；
  - `runs/p15-lc40c-f98/`（f98 + `EARLY_RESTORE=off`）：prefill 侧
    `KVTransferError: Decode instance could be dead`，decode 全请求失败。
- 已知的**非**原因（不要再走一遍）：帧大小（f16/f49/f98 都试过）、arena 上界、
  「同进程跨长度跑」（这个在 C20 时代已确认，规避方式是**每长度独立进程**；C40 是另一类问题）。

## 3. P0：C40 稳定性排查（按这个顺序，别乱试）

1. **先量容量**：C40 × 32K = 1.31 M token 的 KV。查 decode 侧 `#running-req`、`full token usage`、
   KV pool 容量（`max_total_num_tokens`）、`retracted`/`preempt` 计数；
   对比 C20（0.65 M）。若 C40 时 usage >0.95，就是池子不够 → 调 `--mem-fraction-static`、
   `KVSERVE_PD_CONTEXT_LENGTH`，或把 `--max-running-requests` 显式设成 20（让 40 并发排队而不是硬塞）。
2. **看 VMFault 的 kernel**：VMFault dump 会打印 kernel/queue 信息（`runs/p15-*` 的 decode 日志
   **不要被下一次 serve 截断** —— 每次 cell 用独立 `KVSERVE_RUN_DIR` 重建容器，或跑完立刻 `cp`）。
3. **二分变量**（每次只改一个，32K/C40/1 预热 + 1 波即可判 pass/fail）：
   - `QWEN_BENCH_PIPELINE=off`（单 arena）；
   - `QWEN_BENCH_EARLY_RESTORE=off`；
   - `QWEN_BENCH_FRAME_MIB=16/98`；
   - `KVSERVE_PD_MAX_RUNNING=20`（若容器参数支持）；
   - 把 client 并发降到 30/24/20，找崩溃阈值。
4. **拿到边界后**：写出「并发 × 配置 → pass/fail」表，并在 C40 下把配置固定下来（新 env
   `runs/ab-lc-16c-c40.env`），作为 P1~P5 的基线。

**判据**：32K/C40/6+4 波全绿，连续 2 次；同时给出「C40 稳定配置」与它的容量余量数字。

## 4. P1~P4：四个组件的移植（源文件都在 1205 的 `kvserve/adapters/pd/lc-overlay/` 与 `kvserve/native/pd/`）

### P1 packet127（QSA 每页 2048 个 BF16 → INT4 打包）
- 源：`lc-overlay/qwen_packet127.py` + `lc-overlay/qwen_packed_symbols.py` +
  `kvserve/native/pd/packet127/*.so`（FILE_MAP 映射到运行目录 `packet127-native/`）。
- 1205 的开关：`KVSERVE_PD_PACKET127=1`、`KVSERVE_DCU_NATIVE_DIR=<run>/packet127-native`、
  `KVSERVE_PD_FRAME_PAGES=256`、`KVSERVE_PD_GDN130=1`、`CODEC_OPT=rows,vstore,direct,...`、
  `RESTORE_PORT_LIB=libgroup127-restore.so`（见 `benchmarks/pd/launch_worker.sh` 254~262 行附近）。
- 我们这边的挂点：`kvserve/codec/pd/python/`（native 加载骨架 `native_d256.py`）与
  `kvserve/sglang/pd/mooncake_lc.py`（帧编码/恢复）；原生库放 `kvserve/codec/pd/native/` 或
  `KVSERVE_DCU_NATIVE_DIR` 指定的目录。
- 判据：8 个 rank 都有 `QWEN_PACKET127_READY layers=12 rank=R head=H ... selected153=1`；
  payload 字节下降（`QWEN_KV_PIPE`/`KVCOMM_RDMA` 的 bytes）；首 token 与 raw 一致（≥99%）。

### P2 bulk256（批量提交 + 256 页帧）
- 源：`lc-overlay/pd_bulk_encoder.py`；1205 的 CLI：`--pd-lc-submit bulk`、`--pd-lc-frame-pages 256`。
- 我们这边：`mooncake_lc.py` 的帧组装/发送与 `split_frames.py` 的分帧路径；需要一个 `BULK` 提交模式
  （把多个 room 的编码/发送合并），以及 `frame_pages` 可配（256）。
- 判据：日志显示 bulk 提交、frame_pages=256；C40 下波耗时下降；不崩；字节不增加。

### P3 selected153（稀疏注意力选页）
- 源：`benchmarks/pd/qsa-tune/sparse_attn_selected.py`（1205 里通过 `QWEN_TUNE_QSA=selected` 挂载到
  `sglang/srt/layers/attention/qsa/sparse_attn.py`）+ `store/.../selected153-env.json` 的配置；
  它由 packet127 上报 `selected153=1`。
- 我们这边：`kvserve/sglang/shims/hygon_0_5_18/` 下对应 attention/qsa 的 shim（若没有就新建），
  以及 `enable.py` 的挂载逻辑。
- 判据：prefill 耗时下降（`phase_budget` 的 prefill forward）；首 token 一致率不降；无 VMFault。

### P4 前缀帧复用（相同 32640 前缀只编码一次）
- 源：`lc-overlay/pd_prefix_reuse.py`（1205 的 `--pd-lc-prefix-reuse-verify` 是校验模式，别用于性能）。
- 我们这边：`mooncake_lc.py` 的 encode 入口 + 一个按 prefix 指纹缓存的 frame 表；
  注意与 `early=all` 的两槽流水线兼容。
- 判据：相同前缀只编码 1 次（日志计数）；payload 与 TTFT 下降；复用帧与重新编码逐字节一致（校验模式跑一次）。

## 5. 总判据与对照

- 目标：**32K/C40** 下我们的 LC 相对 raw 的提升**接近 1205 的 2.49×**（先到 1.5×，再到 2×+），
  且 TTFT p50 从我们当前 C40 的崩/不可用，做到与 2.18 s 同量级；
- 每完成一个组件：跑一次 32K/C40（6+4 波），记录 TTFT p50/p95、TPOT、输出 tok/s、payload 字节、
  `QWEN_KV_PIPE`/`KVCOMM_RDMA` 汇总、错误计数；
- 全部完成后：补 48K/64K 各一次（同样口径），并给出与 1205 `docs/results/TP8_PD_20261201.json` 的对比表。

## 6. 铁律

1. 只用 1322471 的两个节点；**不申请新作业、不 scancel 别人的作业**；只动 `kvserve-*` / `kvserve-unified-*` 前缀的容器。
2. 每轮测量：`down --rm → up → smoke → 正式 bench`；每档独立进程（跨长度同进程会 VMFault，见 §2）。
3. 新功能一律**默认关闭 + env 开关**，不改变现有默认路径；每个组件单独可回退。
4. 所有结论带场景（节点、卡数、轨数、并发、帧、graph、是否 early）。
5. 未验证的标「未验证」；数字从 jsonl/日志算，不手抄。
6. 作业随时可能被 uid 0 取消：**每完成一个组件就把数据与文档落盘**。

## 7. 命令速查（我们的 harness）

```bash
cd /public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/kvserve
set -a; source runs/ab-lc-16c.env; set +a          # 8 卡/端、4 轨、context 66560、f49、early=all
export KVSERVE_PD_ENV_FILE=$PWD/runs/ab-lc-16c.env KVSERVE_RUN_DIR=$PWD/runs/<新目录>
./harness/pd/run_e2e.sh down a14r4n13 f14r1n16 --rm
./harness/pd/run_e2e.sh up   a14r4n13 f14r1n16
KVSERVE_RUN_DIR=$PWD/runs/<新目录> QWEN_TUNE_LENGTHS=32768 KVSERVE_PD_CONCURRENCY=40 \
  KVSERVE_PD_ROUNDS=4 KVSERVE_PD_WARMUP_ROUNDS=6 KVSERVE_PD_OUTPUT=4 \
  QWEN_BENCH_PROFILE=mixhq-qsa-frame48 ./harness/pd/run_e2e.sh bench a14r4n13 f14r1n16 --mode coalesced
# 分析：python3 -m harness.pd.analyze.pd_throughput --root runs/<dir> --arm lc
```

坑（都踩过）：
- 忘了 `set -a; source runs/*.env` 会报 `请设置 KVSERVE_IMAGE`；
- 容器日志经 `/runs` 直接落在 `KVSERVE_RUN_DIR`，每次 `up` 会**截断**；
  想保留崩溃现场就先 `cp` 或给每个 cell 独立 RUN_DIR；
- 跨长度同进程会 VMFault（P0 已确认），测量必须**每长度独立进程**；
- 换长度首波 ~150 s 是 Triton JIT（warmup TTFT≈150 s 正常）；
- 1205 的容器启动要用 `docker run -d`（前台会被 ssh 会话回收），或用它的 `run.sh --tp 8`；
- 1205 与 1202 代码树完全一致，**别把 1205 当"修好的版本"**，差异只在预设/文档。

## 8. 交付物（全部落盘 `kvserve/docs/1205/`）

1. `FIX_C40_STABILITY_<日期>.md`：P0 的失败二分表、根因、C40 稳定配置、容量余量；
2. `PORT_PACKET127_<日期>.md`：改动文件、开关、判据、前后数字；
3. `PORT_BULK256_<日期>.md`；
4. `PORT_SELECTED153_<日期>.md`；
5. `PORT_PREFIX_REUSE_<日期>.md`；
6. `SUMMARY_TP8_ALIGN_<日期>.md`：四组件叠加后的 32K/C40 数字 vs 1205 的 2.49×/44.27 tok/s/2.18 s，
   48/64K 抽查，剩余差距与原因；
7. 每个测量样本目录保留 client jsonl + `qwen-{prefill,decode}.log`。
