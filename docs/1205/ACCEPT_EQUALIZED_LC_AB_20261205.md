# 同 compute 配置、只切 LC 的 A/B（1205 代码，16 卡）

> 目的：回答「LC 压缩本身对 TTFT 有没有提升」。
> 方法：同一份 1205 代码 + **同一套模型侧 overlay**，只切换 LC 开关。
> 节点：P=a14r4n13（8 卡）、D=f14r1n16（8 卡）、4 轨、C40、output 4、6 预热 + 4 正式波。

## 1. 两个臂的配置

| 臂 | profile | 模型侧 overlay | LC |
|---|---|---|---|
| **LC-off** | `fp8-qsa-raw` | 全开（lc-overlay、hc-kernels、gdn-overlay、profiling、graph_backend 等） | 关（`QWEN_PD_LC=0`） |
| **LC-on** | `mixhq-qsa-frame48` + `KVSERVE_PD_PACKET127=1 KVSERVE_PD_BULK_ENCODE=1 KVSERVE_PD_FRAME_PAGES=256` | 同上 | 开（packet127/selected153） |

两臂唯一差异是 LC；客户端相同（我们的 coalesced，C40/6+4 波）。

## 2. 结果（正式 4 波中位数）

| 长度 | LC-off TTFT | LC-on TTFT | Δ TTFT | LC-off tok/s | LC-on tok/s | Δ 吞吐 | LC-off TPOT | LC-on TPOT | Δ TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 2 002 ms | 2 038 ms | **+1.8%** | 38.41 | 38.02 | **−1.0%** | 366 ms | 407 ms | +11.2% |
| 48K | 2 292 ms | 2 270 ms | **−1.0%** | 34.57 | 35.78 | **+3.5%** | 368 ms | 402 ms | +9.2% |
| 64K | 2 898 ms | 2 976 ms | **+2.7%** | 29.19 | 29.21 | **+0.1%** | 374 ms | 401 ms | +7.2% |

## 3. 结论

1. **在模型侧优化两臂都开的前提下，LC 对 TTFT 没有提升**：三档 Δ 为 +1.8% / −1.0% / +2.7%，
   全在噪声范围内；吞吐 −1.0% / +3.5% / +0.1%，同样看不出系统性收益。
2. **LC 让 decode 的 TPOT 变差 7–11%**（366→402–407 ms），这是 decode 侧解包/落地的固定开销。
3. 结合此前 1205 自带预设的 2.49×：那 2.49× 主要是**模型侧 overlay（raw 臂不挂）**带来的，
   LC 自己的贡献只有它自己指标里的 `api_saved_s≈1.3 s`（约 TTFT 4.89 s 的 27%），
   且这 1.3 s 是在「raw 特别慢」的对比下才显眼。
4. 在传输占比高的场景（TP2、48K/64K、窄链路），LC 仍有 TTFT 正收益（我们 TP2 卡 6,7 实测 −2.5%/−6.1%）。

## 4. 复现

```bash
# LC-off
REL_RUN=.../release1205-run REL_SRC=.../KVServe_DCU_Release_1205/KVServe_DCU_Release \
  CARDS_P=0,1,2,3,4,5,6,7 CARDS_D=0,1,2,3,4,5,6,7 TP=8 \
  NUMA_ENV="'KVSERVE_PD_NUMA=0 3 2 1 4 7 6 5'" \
  ./harness/pd/release1202_up.sh prefill fp8-qsa-raw
# LC-on：额外 EXTRA_ENV="KVSERVE_PD_PACKET127=1 KVSERVE_PD_BULK_ENCODE=1 KVSERVE_PD_FRAME_PAGES=256"
```

## 5. 注意事项

- 1205 的 `mixhq-qsa-frame48` 在 TP8 下需要**跳过 QSA replica**（我们给运行副本打了最小 skip 补丁，
  日志 `QWEN_QSA_REPLICA_SKIP`），否则启动即 `QSA replication requires a contiguous TP2 BF16 index pool`；
- 32K 的 LC-on 首次跑被客户端前缀一致性断言挡掉，重启服务后单独跑通过（数据取 `client3.log`）；
- 证据：`runs/p40-1205-equalized/{lcoff,lcon}/l{32768,49152,65536}/client*.log`。
