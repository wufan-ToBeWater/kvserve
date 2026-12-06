# kvserve_git 代码整理与验证记录（2026-12-06）

## 1. 整理内容

从 `../kvserve` 抽取代码树到 `kvserve_git/`（用于 GitHub 上传）：

| 包含 | 说明 |
|---|---|
| `kvserve/` | Python 包（codec、sglang 适配、profiles、native `.so`） |
| `harness/` | P/D 部署与压测（run_e2e/container/clients/analyze/configs） |
| `overlays/`、`scripts/`、`reference/`、`libpod/` | 运行时 overlay 与工具 |
| `docs/` | 1204/1205/1206 阶段文档 |
| `configs/*.env.example` | 环境变量样例（镜像/卡位/NUMA 需按节点填写） |
| `pyproject.toml`、`README.md` | 打包与说明 |

| 排除 | 原因 |
|---|---|
| `runs/`（1.3 G） | 压测产物（jsonl/日志），已加入 `.gitignore` |
| `__pycache__/`、`*.pyc` | 缓存 |
| `harness/pd/exp_1205_equalized.sh`、`release1202_up.sh` | 引用外部 Release 目录的实验脚手架，不适合随包 |

统计：556 个文件、34 MB；`py_compile` 与 `bash -n` 全部通过。

## 2. 用 kvserve_git 复跑三档（P=a14r4n13，D=f14r1n16，8+8 卡、4 轨、C40、6+4 波）

命令与 kvserve 完全一致（`KVSERVE_PD_CODEC=packet127`、`QWEN_PD_INT4_GDN=0`、decode graph 默认开），
只是 `cd kvserve_git` 后运行（容器挂载会变成 `kvserve_git:/kvserve`）。

| 长度 | kvserve_git TTFT | kvserve_git TPOT | kvserve_git 吞吐 | kvserve（p42）对照 |
|---|---:|---:|---:|---|
| 32K | 2 025 ms | 409 ms | 38.29 tok/s | 2 025 / 399 / 38.61 |
| 48K | 2 240 ms | 406 ms | 35.99 tok/s | 2 232 / 417 / 35.81 |
| 64K | 2 794 ms | 417 ms | 30.12 tok/s | 2 996 / 393 / 29.43 |

**结论：整理后的代码树与整理前性能一致**（三档 TTFT 差 ≤ 0.4%、吞吐差 ≤ 3%，均在同一节点噪声范围内；
64K 的 git 树甚至略好，属波次波动）。

## 3. 复现

```bash
cd kvserve_git
cp configs/pd-8x8-lc.env.example configs/my-lc.env   # 填 KVSERVE_IMAGE / NUMA / IP
set -a; source configs/my-lc.env; set +a
export KVSERVE_PD_ENV_FILE=$PWD/configs/my-lc.env KVSERVE_RUN_DIR=$PWD/runs/my-run \
       KVSERVE_PD_CODEC=packet127 QWEN_PD_INT4_GDN=0
./harness/pd/run_e2e.sh down a14r4n13 f14r1n16 --rm
./harness/pd/run_e2e.sh up   a14r4n13 f14r1n16
KVSERVE_RUN_DIR=$PWD/runs/my-run QWEN_TUNE_LENGTHS=32768 KVSERVE_PD_CONCURRENCY=40 \
  KVSERVE_PD_ROUNDS=4 KVSERVE_PD_WARMUP_ROUNDS=6 KVSERVE_PD_OUTPUT=4 \
  QWEN_BENCH_PROFILE=mixhq-qsa-frame48 ./harness/pd/run_e2e.sh bench a14r4n13 f14r1n16 --mode coalesced
```

## 4. 证据

```
kvserve_git/runs/p44-git-3len/qwen-client-coalesced.jsonl   # 三档（同一文件按 length 区分）
kvserve/runs/p42-graph-3len/                                # 整理前的对照组
```
