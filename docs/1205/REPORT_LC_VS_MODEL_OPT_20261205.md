# LC 压缩 vs 模型侧优化：收益归因与可复用性报告

> 场景：Qwen3.8 / HYGON SGLang 0.5.18 / P-D 分离，双机 16 卡（P 8 卡 + D 8 卡）、4 条 HCA、
> 输入 32K/48K/64K（共享前缀 + 128 新 token）、并发 40、output 4、预热 6 波 + 正式 4 波。
> 代码：我方 `kvserve` 与 `KVServe_DCU_Release_1205`。所有数字均为同一对节点
> （P=a14r4n13，D=f14r1n16）实测，正式波中位数。

---

## 1. 结论摘要

1. **1205 宣称的「相对 raw 2.49×」主要来自模型侧优化，不是 LC 压缩**。
   把模型侧优化在两臂都打开、只切换 LC 后，LC 对 TTFT 的影响是 **+1.8% / −1.0% / +2.7%（32/48/64K，噪声级）**，
   对吞吐是 **−1.0% / +3.5% / +0.1%**，而 decode 的 TPOT 反而**变差 7–11%**。
2. **模型侧优化本身带来约 3.5× 的 TTFT 改善**：同一份 1205 代码，模型侧优化全关时 32K TTFT **7.07 s**，
   全开时 **2.00 s**；吞吐 17.79 → 38.41 tok/s。
3. **LC 的价值在字节与传输受限场景**：payload 压缩 5.05–5.47×（省显存/带宽/CPU 池容量）；
   在 TP2、48K/64K、窄链路这类「传输占比高」的配置下，LC 仍有 TTFT 正收益（实测 −2.5% / −6.1%）。

---

## 2. 六组对比数据

| # | 代码 | 模型侧优化 | LC | 32K TTFT | 32K 吞吐 | 48K TTFT | 48K 吞吐 | 64K TTFT | 64K 吞吐 |
|---|---|---|---|---|---|---|---|---|---|
| **A** | 我们 kvserve | 开（我方现有配置） | 关 | 1.97–2.28 s | 36.8–37.6 | 未测 | — | 未测 | — |
| **B** | 我们 kvserve | 开 | 开（packet127） | 2.03–2.09 s | 36.3–36.9 | 2.27–2.33 s | 33.9–34.3 | 3.01–3.11 s | 28.0–28.5 |
| **C** | 1205 | **全关**（其原始 raw） | 关 | **7.07 s** | **17.79** | 未测 | — | 未测 | — |
| **D** | 1205 | 全开 | 开（其 TP8 预设 + 其客户端） | **2.18 s** | **44.27** | 未测 | — | 未测 | — |
| **E** | 1205 | 全开 | **关**（`fp8-qsa-raw`，overlay 保留） | **2.002 s** | **38.41** | **2.292 s** | **34.57** | **2.898 s** | **29.19** |
| **F** | 1205 | 全开 | **开**（packet127 + bulk256，我方客户端） | **2.038 s** | **38.02** | **2.270 s** | **35.78** | **2.976 s** | **29.21** |

> TTFT 为该长度正式 4 波的中位数；吞吐为输出 token/s。
> D 与 F 都是「1205 全开 + LC 开」，但 D 用的是它自带客户端与其预设，F 用的是我方客户端，
> **两者不可混用**（客户端/计时口径不同）；「只切 LC」的干净对比是 **E vs F**。

### 2.1 各组之间到底差了什么

| 对比 | 变量 | 结论 |
|---|---|---|
| **C → E** | 模型侧优化：全关 → 全开（LC 都关） | TTFT **7.07 → 2.00 s（3.5×）**，吞吐 **17.79 → 38.41（2.16×）** |
| **E → F** | 只切 LC（模型侧配置完全相同） | TTFT **+1.8% / −1.0% / +2.7%**；吞吐 **−1.0% / +3.5% / +0.1%**；TPOT **+7~11%（变差）** |
| A → B | 只切 LC（我方代码） | TTFT 基本持平（2.00 → 2.04 s），吞吐持平（约 37 tok/s） |
| D → F | 同一份 1205 代码，换客户端 | TTFT 2.18 vs 2.04 s、吞吐 44.3 vs 38.0 —— 差异来自客户端/计时口径，不是 LC |
| E → B | 不同代码库，同为「模型侧开 + LC 关/开」 | 我方 32K 2.00–2.09 s vs 1205 2.00–2.04 s，量级一致 |

---

## 3. 为什么「纯 LC 压缩」的收益不大

LC（KV 压缩 + P/D 传输帧）只改变一条流水线中的**传输段**，而 TTFT 由四段组成：

```
TTFT ≈ prefill 计算 + 排队 + KV 传输(压缩后) + decode 解包/落地
        └── 模型侧优化作用在这里 ──┘        └── LC 作用在这里 ──┘
```

1. **传输只占一小段**：16 卡 4 轨时，32K 每请求的 KV 传输时间远小于 prefill 计算与 decode 准入；
   LC 即使把字节压到 1/5，能省的绝对毫秒也有限。
2. **LC 有固定开销**：编码（32K 每 room pack 约 0.18 s）、decode 侧解包/落地，
   这些开销与并发、页数成正比，且在 E→F 的实测中直接体现为 **TPOT 变差 7–11%**。
3. **两个方向相抵**：省下的传输时间 ≈ 新增的编解码开销 ⇒ TTFT 净变化在 ±3% 内。
4. **它自己的指标也印证**：1205 的 `api_saved_s ≈ 1.30 s`，而其 TTFT 总降幅是 4.89 s（7.07→2.18），
   **LC 只占约 27%**，其余来自模型侧优化。

### 3.1 模型侧优化的量级（同一份 1205 代码）

| 阶段（正式波中位数） | 模型侧全关（C） | 模型侧全开（E） |
|---|---:|---:|
| prefill forward | **6 542 ms** | **962 ms**（我方配置；1205 内部同量级） |
| prefill queue | 21.7 ms | 250 ms |

即：**慢的那 5.6 s 在 prefill 计算里，LC 动不了它。**

### 3.2 LC 仍然有价值的场景

| 场景 | raw | LC | 结论 |
|---|---:|---:|---|
| TP2（2 卡/端）、48K、卡 6,7 | 1 636 ms | 1 595 ms | LC **−2.5%** |
| TP2、64K、卡 6,7 | 2 430 ms | 2 282 ms | LC **−6.1%** |
| 16 卡 4 轨、32K | 2.00 s | 2.04 s | LC ≈ 0（本文 A/B） |

**规律：传输占比越高（卡少、链路窄、前缀长），LC 的 TTFT 收益越明显；反之接近零。**
此外 LC 的字节压缩（5.05–5.47×）对显存容量、CPU 池容量、跨机房带宽这些「按字节计价」的资源始终有效。

---

## 4. 模型侧 8 类优化：原理与可复用性

| # | 优化项 | 原理（一句话） | 是否模型特定 | 可复用性 |
|---|---|---|---|---|
| 1 | **模型实现替换**（`qwen4_exp.py` / `qwen4_exp_prefill_hc_graph.py`） | 把模型 forward 改成「融合算子 + prefill graph」的实现，是所有其它优化的入口 | **是**（就是该模型的定义） | 仅 Qwen3.8 同架构；「patch 模型 forward 去调用融合 kernel」这个模式可复用 |
| 2 | **HyperConnection 融合**（`hyperconnection.py`、`hc_packed/hc_adjacent/hc_recompute/hc_folded.py`） | 把模型里的「4 分支混合 + 门控 + 残差 + LayerNorm」融成 1–2 个 Triton kernel；权重打包成一次 GEMM；归一化折进权重；必要的量改为重算 | **是**（硬编码 2560/4096 通道、4 分支） | 仅带同类 HC 块的模型；其中「重算代替存」「norm 折进权重」是通用技巧 |
| 3 | **GDN 线性注意力 kernel**（`gdn-overlay/chunk_fwd.py`、`chunk_delta_h.py`、`gdn_kkt_filled.py`、`gdn_kkt_grouped.py`） | 改编自 FLA 的 gated delta rule，把 GDN 递推按 chunk 并行化并做 DCU 适配 | **较通用** | **所有使用 GDNet/线性注意力的模型**（Qwen3-Next、Kimi 等）；换模型只需重调 chunk/形状 |
| 4 | **INT8 逐 token 量化**（`profiling/lightop_int8.py`、`quant_runtime.py`） | W4A8 中激活值的 INT8 量化 kernel + 按形状选择实现，让 GEMM 走 INT8/FP8 快路径 | **通用** | 所有 W4A8/INT8 量化模型；需权重格式一致，硬件绑定 Hygon lightop |
| 5 | **prefill 布局选择**（`profiling/gdn_layout.py`） | 按 batch 形状（16K/32K TP2）选最优 GDN 内存布局，减少搬运 | 半通用 | 方法通用，候选需按目标模型形状重新计时 |
| 6 | **MoE 融合**（`moe-overlay/aiter/fused_moe_c_combined*.py`、`slimquant_*_top4*.py`、`slimquant_w4a8_marlin.py`） | gate-up + SILU 融合、top-4 路由变体、W4A8 Marlin GEMM | 核心通用、变体特定 | 所有 MoE 模型可复用 fused 核心；top4/4k/batch10 需重调 |
| 7 | **可中断 CUDA Graph**（`breakable_cuda_graph_backend.py`、`prefill_graph_runner.py`、`qwen4_exp_decode_split.py`） | 把 graph 切成可中断段，以便在 P/D 中插入 KV 传输/控制流；prefill 侧按形状 bucket 捕获 | **通用** | 任何模型/引擎；强依赖 sglang 版本接口 |
| 8 | **基础设施 overlay**（`hc-kernels/parallel_state.py`、`schedule_batch.py`、`tokenizer_manager.py`、`profiling/gdn_backend.py`、`gdn_triton.py`） | 并行组、调度批次、tokenizer 管理器的替换版，配合图/内核做 trace 与调优 | 通用但版本耦合 | 同版本 sglang 可复用；升级需重新对齐 |

### 4.1 复用的三条前提

1. **版本锁定**：这些 overlay 通过「按绝对路径覆盖 `sglang/srt/...` 下具体文件」注入，
   换 sglang 版本（含 minor）就可能对不上接口；
2. **硬件锁定**：INT8 走 Hygon lightop、GDN kernel 按 DCU wave 调，换卡需要重调而非重编译；
3. **数值必须逐项验证**：融合/重算/折叠/量化都改变数值路径，需与 stock 实现逐 token 比对
   （1205 自带 `verify_codec.py`/`accuracy_verified` 流程可借鉴）。

### 4.2 对我方（Qwen3.8 / kvserve）的复用建议

| 优先级 | 项 | 理由 |
|---|---|---|
| 高 | #3 GDN kernel、#4 INT8 量化、#7 可中断 graph | 通用、直接搬收益大 |
| 中 | #6 MoE 融合 | 通用核心 + 重调变体 |
| 低 | #2 HC、#5 布局 | 仅在继续使用该模型/形状时才有意义 |
| — | #1 模型文件 | 换模型必须重写 |

---

## 5. 对后续工作的建议

1. **对比口径统一**：对外报「LC 的收益」时，必须固定模型侧配置，只切 LC；
   否则会把模型侧优化的 3.5× 误记成 LC 的收益。
2. **投资方向**：TTFT 的大头在模型计算（prefill forward 5.6 s 的差距），
   应优先移植 #3/#4/#6/#7；LC 侧继续做字节压缩与传输受限场景的优化。
3. **LC 的 decode 开销要压**：E→F 显示 TPOT 变差 7–11%，这是解包/落地路径的固定成本，
   在「TTFT 已足够好」之后，它会成为吞吐的瓶颈。
4. **保持可复现**：所有实验保留 client jsonl + 两端日志（见第 6 节路径）。

---

## 6. 证据与复现

| 内容 | 路径 |
|---|---|
| 我方 raw（模型侧开 + LC 关，32K C40） | `kvserve/runs/p20-raw-c40/` |
| 我方 LC（packet127，32/48/64K） | `kvserve/runs/p30-packet127/`、`p35-p127-l48/`、`p36-p127-l64/` |
| 1205 原 raw（模型侧全关） | `kvserve/runs/p13-r1205-tp8/`（`RESULTS.json`、`COMPARISON.csv`） |
| 1205 全开 + LC 关（E） | `kvserve/runs/p40-1205-equalized/lcoff/l{32768,49152,65536}/client.log` |
| 1205 全开 + LC 开（F） | `kvserve/runs/p40-1205-equalized/lcon/l{32768,49152,65536}/client*.log` |
| 六组对比与结论 | `kvserve/docs/1205/ACCEPT_EQUALIZED_LC_AB_20261205.md` |
| LC 各组件移植记录 | `kvserve/docs/1205/PORT_PACKET127_20261205.md`、`PORT_BULK256_20261205.md`、`PORT_PREFIX_REUSE_20261205.md` |
| C40 稳定性与 64K 停滞 | `kvserve/docs/1205/FIX_C40_STABILITY_20261205.md` |
| 三档汇总 | `kvserve/docs/1205/SUMMARY_TP8_ALIGN_20261205.md` |

复现要点：
- 两臂必须用同一份 1205 代码与同一套 overlay；`fp8-qsa-raw`（LC 关）与
  `mixhq-qsa-frame48 + KVSERVE_PD_PACKET127=1 + BULK_ENCODE=1 + FRAME_PAGES=256`（LC 开）；
- 1205 的 frame48 在 TP8 下需跳过 QSA replica（运行副本打最小 skip 补丁，日志 `QWEN_QSA_REPLICA_SKIP`）；
- 客户端统一用同一个 coalesced 客户端（并发 40、预热 6、正式 4）；
- 登录节点 `/` 分区可能满，运行前 `export TMPDIR=/public/home/wufan3/tmp`。

---

## 7. 数据口径与已知不确定项

- 表中「未测」表示该配置在该长度未做实测，不做推断；
- A（我方 raw）只测了 32K/C40；B（我方 LC）三档齐全；
- C、D 来自 1205 自带 harness（其客户端与其预设），只测了 32K；
  E、F 来自同一套 1205 代码 + 我方客户端，三档齐全；
- TPOT 的差异（E→F 的 +7~11%）受解码批组成影响，建议以「同长度、同波次、同并发」成对比较；
- 所有 TTFT/吞吐取正式 4 波的中位数，未剔除任何波次（若有剔除会在对应原始目录的日志中可见）。
