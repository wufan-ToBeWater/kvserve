# TPOT / 输出吞吐差距定位（2026-12-05）

> 目标：在**不牺牲 TTFT** 的前提下，解释并追平 1205 的 TPOT / 输出吞吐。
> 场景：32K、C40、output 4、6 预热 + 4 正式波，P=a14r4n13，D=f14r1n16，4 轨。

## 1. 结论（先看这个）

**主要差距是 decode 侧的 CUDA Graph：我们默认 `--disable-cuda-graph`，1205 默认开 breakable graph。**

| 配置（32K，C40） | TTFT p50 | TPOT | 输出吞吐 |
|---|---:|---:|---:|
| 我们，decode graph **关**（原基线，packet127） | 2 035–2 082 ms | **433–440 ms** | **36.3–36.9 tok/s** |
| 我们，decode graph **开**（`runs/p41-p127-graph`） | **1 988–2 024 ms** | **398–407 ms** | **38.25–38.66 tok/s** |
| 1205 F（全开 + LC 开） | 2 038 ms | 402 ms | 38.02 tok/s |
| 1205 E（全开 + LC 关） | 2 002 ms | 366 ms | 38.41 tok/s |

- 开 graph 后：**TPOT −8%、吞吐 +5%、TTFT 反而略好（2.05 → 2.00 s）**；
- 与 1205 F 基本持平（402 ms / 38.0 vs 我们 401 ms / 38.6）。
- 与 1205 E 的 TPOT 差（402 vs 366 ms）就是 **LC 的 decode 解包/落地成本**（约 35 ms），这部分不是我们实现差。

## 2. 代码/配置差异清单（逐项核对过）

| 项 | 我们（原基线） | 1205 | 对 TPOT/吞吐的影响 | 对 TTFT 的影响 |
|---|---|---|---|---|
| decode CUDA graph | **关**（`--disable-cuda-graph`，除非显式设 `KVSERVE_DECODE_GRAPH_ARGS`） | **开**：`--cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode 20 --cuda-graph-bs-decode 1 2 4 8 12 16 20` | **主要**（TPOT −8%，吞吐 +5%） | **中性偏好**（实测 TTFT −2%） |
| 引擎 env（LIGHTOP / AITER / FUSED_TOPK_SOFTMAX / CAUSAL_CONV1D / DP_GATHERV / PLE_ETP…） | 已设（`container.sh` 与 1205 一致） | 同 | 无差异 | 无 |
| max-running / chunked-prefill / mem-fraction / page-size / context | 20 / 8192 / 0.80 / 64 / 66560 | 同 | 无差异 | 无 |
| decode 侧模型 overlay（qwen4_exp 解码拆分、MoE decode top4、hc、gdn、profiling） | 未挂 | 挂 | 剩余小头（若要进一步追 44 tok/s 再看） | 预填侧不受影响；需数值验证 |
| LC codec 开关（CURRENT_PATH / WRITEBACK / GDN130 / PACKED_SYMBOLS / AUX_OVERLAP） | 部分（packet127 路径已含 selected153） | 全开 | 与解包成本相关 | 可能轻微影响编码耗时 |

## 3. 为什么开 graph 不会伤 TTFT

- decode graph 只包 **decode 侧的 forward**，不改变 prefill 与 P/D 传输路径；
- 实测 TTFT 从 2.035–2.082 s 到 1.988–2.024 s（略降），原因可能是 decode 侧更快地消费 KV，
  让上游发送/ACK 更快完成；
- 唯一成本是**启动时的 capture**（本次 warmup 首波 TTFT 7.9 s，属于 capture+JIT，不是稳态）。

## 4. 建议落地

1. **默认打开 decode graph**：把 `container.sh` 的 decode 默认从 `--disable-cuda-graph` 改为
   `--cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode 20 --cuda-graph-bs-decode 1 2 4 8 12 16 20`
   （或保留 `KVSERVE_DECODE_GRAPH_ARGS` 显式覆盖，但默认值改为开）；
2. 复测 32/48/64K 三档，确认 TTFT 不回退、TPOT 稳定；
3. 若还要追 1205 的 44.27 tok/s（其自带客户端口径），再评估挂 decode 侧模型 overlay。

## 5. 证据

```
runs/p41-p127-graph/                     # 开 graph：TTFT 1.988-2.024s / TPOT 398-407ms / 38.25-38.66 tok/s
runs/p30-packet127/                      # 关 graph：TTFT 2.035-2.082s / TPOT 433-440ms / 36.3-36.9 tok/s
runs/p40-1205-equalized/lcon|lcoff/      # 1205 F / E
kvserve/harness/pd/container.sh:211-220   # 我们 decode graph 的默认值（--disable-cuda-graph）
```


## 6. 默认值修改后的三档复测（2026-12-06）

`container.sh` 已把 decode 默认改为 breakable graph（`runs/p42-graph-3len`，每长度独立进程，6 预热 + 4 正式波）：

| 长度 | TTFT p50（正式 4 波） | TPOT p50 | 输出吞吐 | 对比 graph 关（旧默认） |
|---|---:|---:|---:|---|
| 32K | 1 965 / 2 047 / 2 029 / 2 021 ms（中位 2 025） | **399 ms** | **38.61 tok/s** | TTFT −1~3%、TPOT **−8%**、吞吐 **+5%** |
| 48K | 2 240 / 2 222 / 2 223 / 2 246 ms（中位 2 232） | **417 ms** | **35.81 tok/s** | TTFT −2~4%、TPOT **−7%**、吞吐 **+4.5%** |
| 64K | 2 981 / 3 225 / 2 905 / 3 010 ms（中位 2 996） | **393 ms** | **29.43 tok/s** | TTFT −1~4%、TPOT **−11%**、吞吐 **+4%** |

- 三档日志均确认 `cuda graph: True`；
- **TTFT 未回退**（三档都比旧默认略低，属噪声内的改善）；
- 与 1205 F（2 038 ms / 402 ms / 38.02 tok/s）在 32K 已基本持平（2 025 / 399 / 38.61）。

### 6.1 落地改动

`harness/pd/container.sh`：

```bash
# decode 默认
graph=(${KVSERVE_DECODE_GRAPH_ARGS:---cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode 20 --cuda-graph-bs-decode 1 2 4 8 12 16 20})
# 回退方式
KVSERVE_DECODE_GRAPH_ARGS="--disable-cuda-graph"
```

prefill 侧保持 `--disable-cuda-graph`（与 Release 一致）。
