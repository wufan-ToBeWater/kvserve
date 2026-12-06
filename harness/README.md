# harness — P/D 三项测法入口（3.1.4）

对齐 PLAN §6.1 / docs/06 / docs/14。本目录与可安装包 `kvserve/` **并列**，默认不打进必选 wheel。

## 仓内位置

```text
kvserve/                 # 实现仓根
├── kvserve/             # pip 包
├── harness/             # 本目录
├── overlays/            # 可选前向补丁（非压缩主链）
├── reference/           # 指针
└── scripts/             # 过渡期 check/smoke（可由此交叉调用）
```

## 三项测法

| # | 测法 | 入口 | 说明 |
|---|---|---|---|
| 1 | Codec 单测 | `python -m harness.codec.verify_qwen_pd` 或下文 smoke | 包内 codec+profiles；需 DCU+torch fp8 |
| 2 | Qwen E2E | `harness/pd/launch_worker.sh` + `run_pd.py` | **先 enable 再 SGLang**；无 bind-mount |
| 3 | raw / lc A/B | 同一 launch，`--arm raw\|lc` | 与 `KVSERVE_ARM` 对齐 |

### Codec（正式入口 + smoke）

```bash
# 正式页级 verify（包内 codec + 正式 profile；可加 --fixture/--baseline/--d256）
python -m harness.codec.verify_codec --gpu 0 --format fp8 --iterations 60
python -m harness.codec.verify_codec --gpu 0 --format mixhq --d256 on --current-path

# 快速 smoke（转调 scripts/smoke_profile_qwen.py）
python -m harness.codec.verify_qwen_pd --gpu 0 --format mixhq
python scripts/smoke_profile_qwen.py --gpu 0 --format mixhq
```

`verify_codec.py` 直接使用 `kvserve.codec` + `kvserve.profiles.qwen`（真 `FULL_LAYERS`），
不读 `/capture`；输出 encode/decode p50/p95、GB/s、压缩比、room 不变性与坏帧拒绝，
`--baseline` 做逐字节回归。结构检查（无 GPU）：`python scripts/check_harness_314.py`

### E2E（无 mount）

```bash
# 1) 环境（钉死 0.5.18-hygon 镜像，见 reference/README）
export KVSERVE_ENABLE=1
export KVSERVE_PROFILE=mixhq-qsa-pipeline   # 或 mixhq-direct 等
export KVSERVE_ARM=lc                       # raw | lc
export SGLANG_KVSERVE_CONFIG="$(pwd)/harness/pd/configs/split_mixhq.json"

# 2) 打印/导出启动环境（不挂载 lc-overlay / mooncake-package）
#    会 setdefault Release 对齐项：QWEN_PD_LC / INT4_GDN / PIPELINE / WRITEBACK 等
./harness/pd/launch_worker.sh --print-env
# 或包装一条命令（在子进程内先 import kvserve.sglang）:
./harness/pd/launch_worker.sh -- python -c 'import kvserve.sglang; import sglang; ...'

# 3) 场景计划
python -m harness.pd.run_pd --arm lc --profile mixhq-qsa-pipeline --dry-run
```

压缩 JSON 样例：`harness/pd/configs/*.json` → `SGLANG_KVSERVE_CONFIG`。  
客户端端点 / 数据：见 `harness/pd/clients/README.md`（`KVSERVE_PD_*_IP`、`KVSERVE_PD_DATA`；无 `/capture`）。

### 真机 E2E（1P1D，需 DCU + 钉死镜像）

`python -m sglang.launch_server` 会先导入 SGLang，kvserve 钩子来不及生效；用
`harness/pd/entry_sglang.py`（先 `enable()` 再执行 SGLang main）。

**推荐两段式：先建常驻容器，再 `docker exec` 起服务。** 设备 / `ulimit` / 挂载只在
create 时固定一次；换 arm/profile、改参数只重启进程，日志直落 `runs/`，容器也不再
`--rm` 掉，崩了能进去看。

```bash
KVSERVE=/path/to/kvserve          # 本仓根
MODEL=/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp
export KVSERVE_IMAGE=sglang-0.5.18-dtk26041:latest   # images/ 内 tar 导入后的 tag
cd "$KVSERVE"
```

#### 推荐：登录节点一条命令（`run_e2e.sh`）

跨两台计算节点 ssh 编排：create → serve → wait → client → collect。  
P/D 默认各占整机 8 卡；业务 IP 默认取各节点 `ib0`（`12.x`）。

```bash
cd /public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash/kvserve
export KVSERVE_IMAGE=sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5

# 冒烟（P=a12r1n11, D=a12r1n10）
./harness/pd/run_e2e.sh all a12r1n11 a12r1n10

# 正式压测
./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 --mode full

# 只起服务 / 只压测 / 停服务
./harness/pd/run_e2e.sh up   a12r1n11 a12r1n10
./harness/pd/run_e2e.sh bench a12r1n11 a12r1n10 --mode full
./harness/pd/run_e2e.sh down a12r1n11 a12r1n10          # kill，保留容器
./harness/pd/run_e2e.sh down a12r1n11 a12r1n10 --rm     # 连容器一起删
```

显式指定业务 IP（跳过 ib0 自动解析）：

```bash
./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 \
  --prefill-ip 12.1.12.11 --decode-ip 12.1.12.10 --mode smoke
```

raw/lc A/B（不重建容器）：

```bash
# lc
KVSERVE_ARM=lc KVSERVE_PROFILE=mixhq-qsa-pipeline \
KVSERVE_PD_PREFILL_IP=12.1.12.11 KVSERVE_PD_DECODE_IP=12.1.12.10 \
SGLANG_KVSERVE_CONFIG=/kvserve/harness/pd/configs/split_mixhq.json \
  ./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 --mode m2

# raw（同一个 client 模式，换 arm/profile/config）
KVSERVE_ARM=raw KVSERVE_PROFILE=fp8-qsa-raw \
SGLANG_KVSERVE_CONFIG=/kvserve/harness/pd/configs/raw_disabled.json \
  ./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 --mode m2
```

`--mode m2` = 1024/4096 两个长度、3 请求、32 输出（M2 出门用，不替代 `full`）。
两臂各自在 `runs/` 产出 `*-client-m2.jsonl` + `harness_collect.json` + `harness_qualify.json`。

#### 手动分步（排障时用 `container.sh`）

```bash
# Prefill 节点
./harness/pd/container.sh create prefill
KVSERVE_PD_HOST=12.1.12.11 ./harness/pd/container.sh serve prefill --bg
./harness/pd/container.sh wait prefill

# Decode 节点
./harness/pd/container.sh create decode
KVSERVE_PD_HOST=12.1.12.10 ./harness/pd/container.sh serve decode --bg
./harness/pd/container.sh wait decode

KVSERVE_PD_PREFILL_IP=12.1.12.11 KVSERVE_PD_DECODE_IP=12.1.12.10 \
  ./harness/pd/container.sh client prefill full
```

降到 2 卡：`KVSERVE_PD_CARDS=6,7 ./harness/pd/container.sh create prefill`（tp/ep/numa 跟卡数联动）。

常用操作：

| 目的 | 命令 |
|---|---|
| 只杀服务、保留容器 | `./harness/pd/container.sh kill prefill` |
| 换 arm 重跑（不重建容器） | `KVSERVE_ARM=raw KVSERVE_PROFILE=fp8-qsa-raw ./harness/pd/container.sh serve prefill --bg` |
| 进容器排查 | `./harness/pd/container.sh shell prefill` |
| 换卡/挂载 | `./harness/pd/container.sh rm prefill && ./harness/pd/container.sh create prefill` |

`KVSERVE_PD_ROLE=decode` 时 `enable()` 自动把 `LC_PIPELINE` 置 `off`。
容器内实际启动的是 `python3 -m harness.pd.entry_sglang --model-path /model --host <IP>
--port 40202(=P)/40203(=D) --tp-size 8 --dp-size 1 --ep-size 8 --page-size 64
--kv-cache-dtype fp8_e5m2 --quantization slimquant_w4a8_marlin --moe-runner-backend triton
--attention-backend fa3 --context-length 24576 --disaggregation-mode <role>
--disaggregation-transfer-backend mooncake
--disaggregation-ib-device shca_0,shca_1,shca_2,shca_3`；P/D **默认都** `--disable-cuda-graph`
（对齐 Release `pd-32k-lc-nograph-8x8`；Decode 开 graph 会在 ngram/ple capture 时崩）。
要开 Decode graph：`KVSERVE_DECODE_GRAPH_ARGS='--cuda-graph-backend-decode breakable' ...`。
NUMA 默认 `0 3 2 1 4 7 6 5`。8 卡默认 4 轨网卡 + `MC_ENABLE_DEST_DEVICE_AFFINITY=1`。

> 未在本机验证：需 DCU + 镜像内 `torch`/`sglang`；本仓只保证 enable/LC/配置层。

<details>
<summary>旧写法：一条 `docker run`（单次验证，容器退出即销毁）</summary>

```bash
docker run --init --rm --network host --ipc host \
  --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v "$MODEL":/model:ro -v "$KVSERVE":/kvserve:ro \
  -e PYTHONPATH=/kvserve -e KVSERVE_ENABLE=1 -e KVSERVE_ARM=lc \
  -e KVSERVE_PROFILE=mixhq-qsa-pipeline \
  -e SGLANG_KVSERVE_CONFIG=/kvserve/harness/pd/configs/split_mixhq.json \
  -e KVSERVE_PD_ROLE=prefill -e KVSERVE_PD_CONTEXT_LENGTH=24576 \
  --entrypoint python3 "$IMAGE" -m harness.pd.entry_sglang \
    --model-path /model --host <本节点IP> --port 40202 --trust-remote-code \
    --tp-size 2 --dp-size 1 --ep-size 2 --page-size 64 --kv-cache-dtype fp8_e5m2 \
    --quantization slimquant_w4a8_marlin --moe-runner-backend triton \
    --attention-backend fa3 --context-length 24576 \
    --disaggregation-mode prefill --disaggregation-transfer-backend mooncake
```

</details>

### 收集 / 资格

```bash
python -m harness.common.collect --work-dir /path/to/run_dir
python -m harness.common.qualify --work-dir /path/to/run_dir --arm lc
```

## overlays 边界

默认 E2E **不**启用 `overlays/qwen`（MoE/HC/QSA 前向补丁）。  
M2 验路径/开关；**禁止**用无 overlays 的结果去对齐现网带 overlays 的性能曲线。复现曲线时须标明 `overlays=on`（见 `overlays/qwen/README.md`）。

无 mount 落盘（替代 Release 的 `-v qsa-tune` / `hc-kernels` 等）：

```bash
python overlays/qwen/apply.py --verify-manifest
python overlays/qwen/apply.py --sglang-root <sglang/srt> --slot hc --print-plan
python overlays/qwen/apply.py --sglang-root <sglang/srt> --slot hc --apply --backup
```

## 镜像

使用 `../KVServe_DCU_Release/images/` 中与 **sglang 0.5.18 + DTK** 对应的钉死镜像（细节 → `reference/README.md`）。
