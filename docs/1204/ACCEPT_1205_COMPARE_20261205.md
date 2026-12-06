# ACCEPT · KVServe_DCU_Release_1205 TP8 对比与对齐方案（2026-12-05）

> 节点：P = a14r4n13（8 卡），D = f14r1n16（8 卡），4 轨（per-GPU HCA 映射
> `0,1→shca_0; 2,3→shca_1; 4,5→shca_2; 6,7→shca_3`），镜像 `461f8146`，作业 1322471。

## 1. 1205 自带 TP8 预设，我们节点实测（它的口径）

命令（`--tp 8` 自动选 32K / C40 / output 4 / warmup 6 + 4 波 / graph off / 256 页帧）：

```bash
bash benchmarks/pd/run.sh --tp 8 --job-id 1322471 --tag pd8-run1 \
  --workdir /dev/shm/kvserve-pd8-run1 \
  --node a14r4n13 --decode-node f14r1n16 --prefill-ip 12.1.14.73 --decode-ip 12.6.14.16 \
  --prefill-numa 0,3,2,1,4,7,6,5 --decode-numa 0,3,2,1,4,7,6,5 \
  --cards 0,1,2,3,4,5,6,7 --decode-cards 0,1,2,3,4,5,6,7 \
  --pd-ib '{"0":"shca_0","1":"shca_0","2":"shca_1","3":"shca_1","4":"shca_2","5":"shca_2","6":"shca_3","7":"shca_3"}' \
  --execute
```

结果（`runs/p13-r1205-tp8/RESULTS.json`、`COMPARISON.csv`）：

| 指标 | raw | kvserve（1205 LC） | 提升 |
|---|---:|---:|---:|
| 输出吞吐 | 17.79 tok/s | **44.27 tok/s** | **2.49×** |
| TTFT p50 | 7.07 s | **2.18 s** | 3.25× |
| TTFT p95 | 7.81 s | **2.29 s** | 3.41× |
| TPOT mean | 460 ms | 354 ms | 1.30× |
| 实际 payload 压缩 | — | 5.05× | — |
| 首 token 一致 | — | 319/320 | — |

注意：两臂共用 `raw_profile=vendor_compat_noopt` 基线，但 raw 臂不含 KVServe 的
selected153/packet127/bulk256/前缀帧复用，所以 2.49× 是「LC 栈 + 稀疏/打包优化」对「无优化基线」的差距。

## 2. 我们同节点、同口径的对照

我方 LC（`mixhq-qsa-pipeline` + frame49 + early-restore=all，8+8、4 轨）：

| 并发 | 结果 |
|---|---|
| **C20**（历史可跑） | TTFT p50 **1.40 s**、p95 1.45 s、29.6 tok/s |
| **C40**（本轮新测） | **崩溃**：f49 + early=all → prefill `VMFault`（`exit -6`）；f98 + early=off → decode 侧 `KVTransferError: Decode instance could be dead`，请求全失败 |

因此在我们这套 LC 上 **C40 根本跑不住**，无法与它 C40 的 44.27 tok/s 直接对比；
C20 的绝对水平（1.40 s / 29.6 tok/s）也明显低于它 C40 的 2.18 s / 44.27 tok/s
（换算单请求成本：我们 70 ms/请求，它 55 ms/请求）。

## 3. 代码对比：差距是什么（已定位到具体组件）

1205 的 TP8 LC 预设（`docs/PD_TP8.md` + `run.py --tp 8`）用到了我们树里**完全没有**的四套东西：

| 组件 | 它的实现位置 | 我们的对应 |
|---|---|---|
| **packet127**（QSA 每页 2048 个 BF16 走 INT4 打包） | `lc-overlay/qwen_packet127.py`、`packet127-native/*.so` | ❌ 无 |
| **bulk256**（批量提交编码/发送，256 页帧） | `lc-overlay/pd_bulk_encoder.py`、`--pd-lc-submit bulk`、`--pd-lc-frame-pages 256` | ❌ 无（我们只有 frame49/98 的按请求发送） |
| **selected153**（稀疏注意力选页，降低 prefill 注意力成本） | `lc-overlay/storage_selected153.py`、`selected153-env.json`、`qwen_qsa_int4.py` | ❌ 无 |
| **前缀帧复用**（相同前缀只编码一次，后续请求复用帧） | `--pd-lc-prefix-reuse-verify`、`pd_prefix_reuse.py` | ❌ 无（我们在 TP2 用 QSA dedup，但 16 卡上被 TP2 约束挡住） |
| GDN 130 / int4_state | `qwen_gdn130.py`、`int4_state.py` | 部分（我们修过 `row_bytes`，但版本不同） |

我们的 `harness/pd` 与 `kvserve/` 里**没有** `KVSERVE_PD_PACKET127` / `KVSERVE_PD_BULK_ENCODE` /
`KVSERVE_PD_FRAME_PAGES` / `--pd-lc-submit` 这些开关（grep 为空），所以这不是改参数能对齐的，
需要移植组件。

## 4. 对齐方案（按依赖顺序，可分期）

1. **帧格式与批量提交**（收益最大、依赖最少）：把 `pd_bulk_encoder.py` + `qwen_packet127.py` 的帧格式
   移植到 `kvserve/codec/pd`，先只做「相同前缀复用 + 256 页帧 + bulk 提交」，用 32K/C40 验证能跑住。
2. **packet127 原生库**：`packet127-native/*.so` 已随 1205 交付，可直接作为 `KVSERVE_DCU_NATIVE_DIR`，
   接进我们的 native 加载路径（我们已有 `native_d256.py` 的加载骨架）。
3. **前缀帧复用**（`pd_prefix_reuse.py`）：这是它 2.49× 的关键之一（相同 32640 前缀只编码一次）。
4. **selected153 稀疏注意力**：影响 prefill 计算，和 LC 解耦，可最后做；它需要 `selected153-env.json` 的配置。
5. 每步都用同一预设（32K/C40/6+4 波/graph off）复测，并与 1205 的数字逐项对比。

## 5. 现状与判定

- ✅ 1205 TP8 预设在我们节点跑通并取得完整数字（2.49×、TTFT 7.07→2.18 s）；
- ✅ 已定位我们落后的具体组件（packet127 / bulk256 / 前缀帧复用 / selected153），不是玄学；
- ❌ 我们的 LC 在 C40 下**不稳定**（VMFault / decode 死亡），即使不考虑性能也先要解决稳健性；
- ⏳ 对齐未完成：需要移植上述组件（工作量以周计），本轮不具备完成条件，已给出分期方案。

## 6. 证据

```
runs/p13-r1205-tp8/{RESULTS.json,COMPARISON.csv}   # 1205 TP8 在我们节点的实测
runs/p14-lc40c/                                     # 我们 C40 f49：prefill VMFault
runs/p15-lc40c-f98/                                 # 我们 C40 f98+early off：decode 死亡
KVServe_DCU_Release_1205/KVServe_DCU_Release/docs/PD_TP8.md
KVServe_DCU_Release_1205/KVServe_DCU_Release/kvserve/adapters/pd/lc-overlay/{qwen_packet127,pd_bulk_encoder,pd_prefix_reuse}.py
```
