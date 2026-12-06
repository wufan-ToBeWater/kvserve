# kvserve

KV-cache 压缩与 P/D 分离服务（Qwen3.8 / HYGON SGLang 0.5.18）。

本仓库是可直接部署的 `kvserve` 源码树：Python 包 `kvserve/`（含 LC codec 与 native 动态库）、
P/D 部署与压测 harness `harness/pd/`、以及各阶段验证文档 `docs/`。

## 目录结构

| 路径 | 内容 |
|---|---|
| `kvserve/codec/` | LC codec：`pd/hip`（HIP 源码与 `build.sh`）、`pd/native/{d256,legacy,lc-build,packet127}`（预编译 `.so`）、`pd/selection153/`（selected153/packet127 codec 栈）、`common/lc67/`（LC 源树） |
| `kvserve/sglang/` | SGLang 适配层：`enable.py`（启动注入）、`pd/`（Mooncake LC 运行时、状态编解码）、`shims/hygon_0_5_18/`（按版本覆盖的 P/D 组件） |
| `kvserve/profiles/` | 模型 profile（Qwen3.8 的 MixHQ/QSA/GDN 常量与策略） |
| `harness/pd/` | 双机 P/D 部署与压测：`run_e2e.sh`、`container.sh`、`clients/`（ab 与 coalesced 客户端）、`analyze/`（阶段预算、吞吐/延迟分析）、`configs/` |
| `overlays/` | 运行时 overlay（由 harness 挂载进容器） |
| `scripts/` | 自检与工具脚本 |
| `docs/` | 阶段文档：`1204/`（P/D 对齐与验收）、`1205/`（packet127/bulk/前缀复用移植、C40 稳定性、TPOT 归因）、`1206/`（与 Release 的最终对齐总结） |
| `configs/` | 环境变量样例（`pd-8x8-{lc,raw}.env.example`） |

## 快速开始（双机 8+8 卡、4 轨）

```bash
# 0) 两台节点各自导入交付镜像
docker load -i <sglang 镜像 tar>

# 1) 准备环境变量（按节点拓扑修改 NUMA 与 IP）
cp configs/pd-8x8-lc.env.example configs/my-lc.env
$EDITOR configs/my-lc.env       # 填 KVSERVE_IMAGE / CARDS / NUMA

# 2) 起 P/D 服务
set -a; source configs/my-lc.env; set +a
export KVSERVE_PD_ENV_FILE=$PWD/configs/my-lc.env KVSERVE_RUN_DIR=$PWD/runs/my-run
./harness/pd/run_e2e.sh down <prefill-node> <decode-node> --rm
./harness/pd/run_e2e.sh up   <prefill-node> <decode-node>

# 3) 压测（coalesced = 共享前缀 + 128 新 token，40 并发，输出 4）
KVSERVE_RUN_DIR=$PWD/runs/my-run QWEN_TUNE_LENGTHS=32768 \
  KVSERVE_PD_CONCURRENCY=40 KVSERVE_PD_ROUNDS=4 KVSERVE_PD_WARMUP_ROUNDS=6 \
  KVSERVE_PD_OUTPUT=4 QWEN_BENCH_PROFILE=mixhq-qsa-frame48 \
  ./harness/pd/run_e2e.sh bench <prefill-node> <decode-node> --mode coalesced

# 4) 分析
python3 -m harness.pd.analyze.pd_throughput --root runs/my-run --arm lc
```

## 当前性能（32K/48K/64K，双机 8+8 卡、4 轨、并发 40、6 预热 + 4 正式波）

| 长度 | TTFT p50 | TPOT p50 | 输出吞吐 |
|---|---:|---:|---:|
| 32K | 2 025 ms | 399 ms | 38.61 tok/s |
| 48K | 2 232 ms | 417 ms | 35.81 tok/s |
| 64K | 2 996 ms | 393 ms | 29.43 tok/s |

与 `KVServe_DCU_Release_1205` 的同口径对照、LC 与模型侧优化的归因、组件移植记录见
`docs/1206/SUMMARY_ALIGN_1205_20261206.md` 与 `docs/1205/REPORT_LC_VS_MODEL_OPT_20261205.md`。

## 关键设计点

- **P/D + Mooncake**：prefill/decode 分离，KV 通过 Mooncake TransferEngine 传输，支持 RDMA 计量与 ACK 流控；
- **LC 压缩**：MixHQ 帧 + QSA 页 + GDN INT4 时态状态 + 两槽 PID 流水线 + 早恢复；
- **packet127/selected153**：QSA 每页 2048 个 BF16 走 INT4 打包，12 层 FP8 主 KV 按四页组组帧；
- **decode CUDA graph**：默认 breakable graph（TPOT −7~11%、吞吐 +4~5%，TTFT 不回退）。

## 已知限制

- GDN 状态 INT4 在 40 并发下会触发 VMFault，默认关闭（`QWEN_PD_INT4_GDN=0`，见 `docs/1205/FIX_C40_STABILITY_20261205.md`）；
- bulk 批量提交移植未跑通（`docs/1205/PORT_BULK256_20261205.md`）；
- 前缀帧复用已接入但命中条件待修（`docs/1205/PORT_PREFIX_REUSE_20261205.md`）。

## 依赖与许可

- 运行依赖 HYGON SGLang 0.5.18 镜像（含 `sglang`/`mooncake`/HIP 运行时）；
- `kvserve/codec/pd/native/` 下的 `.so` 为预编译产物，源码与构建脚本在 `kvserve/codec/pd/hip/` 与 `kvserve/codec/common/lc67/`；
- 部分 GDN kernel 源自 flash-linear-attention（Apache-2.0），已在文件头保留版权声明。
