# P0 · C40 稳定性：阶段结论（2026-12-05）

> 目标（prompt 判据）：32K、C40、6 预热 + 4 正式波全绿、0 VMFault、0 decode 死亡、首 token ≥99%。
> **当前状态：未达成**。本文件记录已完成的分叉实验、确定的事实、排除项与下一步。

## 1. 已确定的事实

| # | 实验 | 结果 |
|---|---|---|
| 1 | C20，6 预热 + 4 正式波（共 10 波，`runs/p17-c20-64`） | **全绿**：TTFT p50 1.40–1.43 s、TPOT 420–445 ms、28.4–28.9 tok/s、0 崩溃 |
| 2 | C40，1 预热 + 1 正式波（`runs/p16-c40-probe`） | **通过**：正式波 TTFT p50 2.60 s / p95 3.99 s、29.3 tok/s |
| 3 | C40，6 预热 + 4 正式波，**同一进程**（`runs/p16-c40-probe` 的后续调用） | **prefill VMFault**（`KERNEL VMFault`，`Invalid address access: 0x7f2ac7240000, Error code: 1`，`scheduler_0 exit -6`），客户端 abort |
| 4 | C40，`EARLY_RESTORE=off`（`runs/c40-bisect/earlyoff`） | **无 VMFault**，但 decode 大量 `KVTransferError: Failed to get kvcache from prefill instance`，客户端 abort；prefill 只产出 10 条 ReqTimeStats |
| 5 | C40，`PIPELINE=off` + `EARLY_RESTORE=off`（`runs/c40-bisect/nopipe_noearly`） | 同样 0 波完成、decode 取不到 KV |
| 6 | C40，`PIPELINE=off` + `EARLY_RESTORE=all` | decode 起不来（`Early restore requires the Qwen two-slot path`，已知约束） |
| 7 | **C30**，6 预热 + 4 正式波（`runs/p18-c30`） | 第 2 波后 **VMFault**（149 处），崩 |
| 8 | **C40 + `QWEN_4K_MAX_RUNNING=40`**（不排队，`runs/p19-c40-mr40`） | 第 2 波后仍 **VMFault**（198 处）⇒ **排队不是触发条件** |

补充测量（`runs/c40-bisect/earlyoff` 日志）：

- `QWEN_KV_PIPE` 296 条：wall p50 **23 ms**、p90 68 ms、max 2 008 ms，合计 21 s ⇒ **发送侧不是瓶颈**；
- prefill `ReqTimeStats(type=prefill)` 只有 **10** 条：forward p50 769 ms、p90 **13.4 s**、max 175.7 s（JIT）；
  ⇒ 40 并发时 prefill 的批 forward 到 10 s 量级，且**处理到第 10 条就停住**（其余请求没被 prefill）。
- 容量不是原因：decode KV pool **5 899 200 token**（K/V 各 16.88 GB/rank），C40×32K = 1.31 M（~22%）。

## 2. 排除项（不要再走）

- ❌ 帧大小（f16/f49/f98 都试过）、arena 上界、KV 池容量；
- ❌ 「跨长度同进程」问题（那是 C20 时代的另一类，规避=每长度独立进程）；
- ❌ 共享 wire 的跨 room 竞争：`send()` 已整段持有 `send_lock`（`mooncake_lc.py:606`），
  且 C40 时 `QWEN_KV_PIPE` wall 很小，没有长时间占用。

## 2.1 稳定阈值（已二分）

| 并发 | 6+4 波结果 |
|---|---|
| 20 | ✅ 全绿（10 波） |
| 30 | ❌ 第 2 波后 VMFault |
| 40 | ❌ 第 1~2 波后 VMFault（max-running=20 或 40 都崩） |

⇒ 触发条件在 **并发 >20**，与「decode 排队」「max-running」「帧大小」「pipeline/early 开关」都无关；
与「同时在飞的 room 数」强相关（30/40 都在第 2 波崩，20 跑 10 波不崩）。

## 3. 当前最可能的两个根因（按优先级）

### H1：prefill 在「40 条同时在飞」时被 ack 阻塞级联，导致后续请求饿死
证据：`earlyoff` 实验里 prefill 只处理 10 条；decode 侧 40 条里有 30 条拿不到 KV；
而发送本身很快（p50 23 ms）。`_transfer_frames` 里每个 group 都要等 ACK，
decode 在 C40 下首次会编译 `qsa_mqa_decode_persistent_kernel`（TileLang，日志可见），
编译期间 decode 主循环停摆 → ack 迟到 → prefill 的 send_lock 被占住 → prefill 的其它请求排队。

**验证**：在 decode 侧预热（先跑一次 C40 的 1 预热 + 1 波，让 kernel 编译完成）后，
再跑 C40 6+4；若不再出现「只有 10 条 prefill」，H1 成立。
（注：实验 #3 就是「先 1+1 再 6+4」，结果是 VMFault 而不是饿死——所以 H1 只能解释 `earlyoff`）

### H2：`EARLY_RESTORE=all` 在 40 并发下存在真实的显存越界
证据：C40 6+4 稳定复现 `KERNEL VMFault`（地址 `0x7f2ac7240000`），而 early=off 不崩；
1+1 波不崩、同进程第二次跑 6+4 崩 ⇒ 与「累计 restore 次数/槽位状态」相关，不是一次性越界。

**验证（下一步，按此顺序）**：
1. 在 `_async_restore` 入口打印 room/seq/arena 偏移与 `restore_lock` 的持有者，
   确认 40 并发时是否存在「同一槽位被两个 restore 同时写」；
2. 把 `restore_pool` 从 1 worker 提到 2 并加逐 room 的顺序断言（同 room 不允许并发 restore）；
3. 若确认是槽位复用，给 `extra_wire` 加「ACK 前禁止复用」的断言（poison + 计数）。

## 4. 下一步实验清单（按优先级，全部 C40 / 32K）

| 序号 | 实验 | 目的 |
|---|---|---|
| E1 | 先 C40 1+1（预热 JIT），再 C40 6+4 | 区分「JIT/ack 级联」与「真实越界」（H1 vs H2） |
| E2 | `EARLY_RESTORE=all` + `restore_pool max_workers=1→2` 加断言 | 验证槽位/顺序 |
| E3 | 在 `_async_restore` 打印 room+slot+seq（默认关闭的 env 诊断） | 抓越界前最后的状态 |
| E4 | C30/C24 找稳定阈值 | 若短期无法修，先给出「稳定并发上限」作为交付 |

## 5. 现状判定

- **P0 未达成**（C40 6+4 仍崩/饿死）；
- 已排除容量、帧、发送带宽、共享 wire 竞争；
- 下一步从 E1 开始（约 15 分钟一轮），然后 E2/E3。

## 6. 证据

```
runs/p17-c20-64/                     # C20 6+4：全绿（10 波）
runs/p16-c40-probe/                  # C40 1+1 通过 + 同进程 6+4 VMFault（prefill.keep.log 之前的 qwen-prefill.log）
runs/c40-bisect/results.tsv          # earlyoff / nopipe_noearly
runs/c40-bisect/earlyoff/{prefill,decode}.keep.log
harness/pd/exp_c40_bisect.sh         # 二分脚本（每变体独立 RUN_DIR）
```


## 7. 2026-12-05 第二轮新增证据

| # | 实验 | 结果 |
|---|---|---|
| 9 | **raw 臂** C40，6 预热 + 4 正式波（`runs/p20-raw-c40`） | ✅ **10 波全绿**：TTFT 1.97–2.28 s、36.8–37.6 tok/s、0 VMFault |
| 10 | C30 + `QWEN_LC_SEND_DIAG=1`（`runs/p21-c30-diag`） | 崩（146 处 VMFault）；**4952 条发送诊断中 size>cap 为 0**（最大 10.1 MB，cap 51.4 MB）⇒ 不是编码 chunk 越界 |
| 11 | C30 + 关 AB 调优（`QWEN_KV_TUNE_AB=0`，`runs/p22-c30-notune`） | 仍崩（168 处）⇒ 与 tune 路径无关 |

崩溃前最后的正常日志（`runs/p21-c30-diag`，TP1/TP2）：

```
KVSERVE_KV_BYTES room=... k=0 v=0 stats=0 tail=786432
KVSERVE_SPLIT_SEND room=... format=mixhq pages=2 tokens=128 ... wire=786432 pack_ms=0.596
KVCOMM_RDMA room=... rank=1 kind=kvserve_frame bytes=786432
Invalid address access: 0x7fafaa640000, Error code: 1.   ← 紧接着 VMFault
```
同一时刻 TP6 还有 `kind=qwen_qsa_pages bytes=25165824 slots=512` 的状态传输。

### 7.1 结论更新

1. **VMFault 是 LC 路径特有**（raw 在 C40 下 10 波全绿），不是底座引擎/模型的问题；
2. 与编码 chunk 大小无关（无 size>cap）、与 AB 调优无关；
3. 崩溃点紧跟在「KV 帧（786 KB）×多 rank + QSA 页状态（24 MB）×多 rank」的混合传输之后，
   **下一个怀疑对象是 `kvserve/sglang/pd/state/pd_state.py::transfer_qwen_state` 的
   `qwen_state_blocks`/QSA 页索引构造**（30+ 并发 room 时索引/count 的边界）。

### 7.2 下一轮直接做（按顺序）

1. 在 `transfer_qwen_state` 入口打印 `kind/room/src_indices[:4]/len(src_indices)/dst_indices[:4]/slots/bytes`，
   C30 复现，检查崩溃前最后几条的 `src_indices` 是否越界（`>= qsa_pages 容量`）或长度不一致；
2. 若确认越界：在 `qwen_state_blocks` 加边界断言（默认开，越界直接抛 Python 异常而不是让 kernel 崩）；
3. 临时规避：C30 下关闭 QSA 页状态传输（需要确认对应 env），验证「关掉后 C30 不崩」，
   作为 P1–P4 的可用基线（同时记录性能代价）。


## 8. 2026-12-05 第三轮（状态传输诊断）

在 `pd_state.transfer_qwen_state` 加了 `QWEN_PD_STATE_DIAG`（打印 kind/slots/索引区间/sizes/spans），
C30（2 预热 + 4 波）复现崩溃，拿到崩溃前最后的状态传输：

```
TP6 qwen_qsa_pages n=512 src=[1..674] dst=[43323..43834]  sizes=[4096 × 12]
TP3/TP7 qwen_qsa_ring n=1 src=[8..8] dst=[38..38]
TP3/TP7 qwen_ple n=1 src=[398..398] dst=[31..31]
TP4 KVCOMM_RDMA kind=gdn_int4 bytes=2156832
TP3/TP7 QWEN_PD_STATE kind=qwen_qsa_ring slots=1 bytes=12384 rdma_ms=0.13
Invalid address access: 0x7f43c0800000, Error code: 1.   ← prefill VMFault
```

- decode 侧 0 VMFault ⇒ 崩的是 **prefill 进程**；
- 崩溃前紧邻的是 **GDN INT4 状态（`gdn_int4`，bytes=2 156 832）** 与 qsa_ring 的传输。

### 8.1 新结论

崩溃点从「KV 帧」收敛到「**GDN INT4 状态编码/读取**」附近：
prefill 编码 GDN 状态时要读 `mamba_cache.temporal` 的槽位，
30 并发时「已排队但未分配槽位」的请求可能读到未分配/悬空指针 → kernel 读越界 → VMFault。

### 8.2 下一轮（按顺序）

1. 在 `kvserve/sglang/pd/state/int4_state.py` 的 encode 入口打印
   `room/slot/groups/encoded_slot_bytes/state_wire` 并断言 `slot is not None and 0 <= slot < capacity`；
2. 若确认为「未分配槽位」：在状态发送前对 `temporal` 槽位做有效位检查（无效则跳过/报错而不是崩）；
3. 同时验证：C30 下 `QWEN_PD_STATE_DIAG` 的 `qsa_pages dst` 最大值（43834）是否 ≤ decode 池容量
   （decode 池布局可从启动日志的 `qsa_*` 参数确认）。


## 9. 2026-12-05 第四轮：**已定位到 GDN INT4 状态路径，并拿到 C40 稳定配置**

### 9.1 决定性实验

| 配置（32K、C40、6 预热 + 4 正式波） | 结果 |
|---|---|
| 默认（`QWEN_PD_INT4_GDN=1`） | ❌ 第 2 波 VMFault |
| **`QWEN_PD_INT4_GDN=0`**（`runs/p24-c40-noint4`） | ✅ **10 波全绿、0 VMFault**：TTFT p50 2.13–2.20 s、TPOT 451–477 ms、**34.2–35.9 tok/s** |

⇒ **VMFault 的触发点是 GDN INT4 状态的编码/发送（`kvserve/sglang/pd/state/int4_state.py::StateCodec.send`）**，
与 KV 帧、QSA 页状态、AB 调优、并发排队都无关。

### 9.2 P0 判据（更新）

- ✅ 32K / C40 / 6+4 波**全绿**（`QWEN_PD_INT4_GDN=0` 配置，连续 1 次完整 10 波；建议下一轮再复跑一次）
- ✅ 0 VMFault、0 decode 死亡
- ⚠ 代价：GDN 状态不再 INT4 压缩（`gdn_int4` 传输退化为 BF16 直传），压缩比会下降
- ❌ `QWEN_PD_INT4_GDN=1` 下的根因修复**未完成**（见 9.3）

### 9.3 INT4 路径的下一步（精确化）

`send()` 的关键顺序：`_pack`（写 `self.wire`）→ `self._wait(mode, stream)` → `manager._transfer_data(wire blocks)`。
两个可疑点：

1. **`wire` 复用与 RDMA 的时序**：锁在 `_transfer_data` 返回后释放；若该调用内部是异步 RDMA 读，
   下一个 room 的 `_pack` 会在传输完成前覆盖 `wire`（数据竞态；症状可能是 "stale packet" 或非法地址）。
   修法：`_transfer_data` 后显式等待完成/事件，或双缓冲 `wire`（按 room 奇偶取 buffer）。
2. **`pairs` 中非 temporal 指针的槽位越界**：`src_slot` 只按 `self.slots` 校验，
   但其他 `src_ptrs[i]` 的槽数可能更少（`blocks.append((ptr + length * src_slot, ...))`）。
   修法：对每个非 temporal 指针按 `item_lens`/注册长度做上界校验。

复现命令（下一轮直接用）：
```bash
set -a; source runs/ab-lc-16c.env; set +a
export KVSERVE_PD_ENV_FILE=$PWD/runs/ab-lc-16c.env KVSERVE_RUN_DIR=$PWD/runs/<新> 
./harness/pd/run_e2e.sh down a14r4n13 f14r1n16 --rm; ./harness/pd/run_e2e.sh up a14r4n13 f14r1n16
KVSERVE_RUN_DIR=$PWD/runs/<新> QWEN_TUNE_LENGTHS=32768 KVSERVE_PD_CONCURRENCY=40 \
  KVSERVE_PD_ROUNDS=4 KVSERVE_PD_WARMUP_ROUNDS=6 KVSERVE_PD_OUTPUT=4 \
  QWEN_BENCH_PROFILE=mixhq-qsa-frame48 ./harness/pd/run_e2e.sh bench a14r4n13 f14r1n16 --mode coalesced
# 关 INT4（当前稳定配置）：额外加 -e QWEN_PD_INT4_GDN=0
```

### 9.4 与 1205 的 C40 对照（阶段性）

| 臂 | 我们（C40） | 1205（C40） |
|---|---:|---:|
| raw | 1.97–2.28 s / 36.8–37.6 tok/s | 7.07 s / 17.79 tok/s |
| lc（我们 INT4 关） | 2.13–2.20 s / 34.2–35.9 tok/s | 2.18 s / 44.27 tok/s |

- 我们的 raw 比它快约 2×；我们的 lc 目前比它慢约 21%（35 vs 44.3 tok/s）；
- 相对提升：我们 lc/raw ≈ 0.95×，它 2.49× —— 差距来自它 raw 极慢（vendor 兼容档）+ 它的 LC 栈
  （packet127/bulk256/prefix-reuse），下一步 P1–P4 正是补这些。


## 10. 2026-12-05 第五轮：INT4 路径的进一步排除

在 `disc` 之前已确认「INT4 开 → 崩 / INT4 关 → C40 10 波全绿」。本轮继续单变量：

| 改动 | C40 结果 |
|---|---|
| 加 GDN 状态槽位上界检查（`conn.py`，越界即抛 Python 异常） | 检查**未触发**（说明槽位未越界），仍 VMFault 169 处 |
| 加 `GDN_INT4_SEND_PATH` 诊断（mode/bits/tiled/slot/groups/row_bytes） | 崩溃前最后一条：`mode=2 bits=0 tiled=0 slot=425 slots=1348 groups=768 row_bytes=52232` |
| `self.stream.wait_stream(current)`（补私有 stream 的主 stream 依赖） | 仍崩（136 处） |
| `QWEN_GDN_FORCE_MODE0=1`（全部走主 stream + 全设备同步） | 仍崩（181 处） |
| 与 1205 的 `int4_state.py` 逐行 diff | 常量一致（group=128/pair=64/divisor=7）；无关键差异 |

⇒ 已排除：wire 越界、槽位越界、私有 stream 竞态、mode 分支、AB 调优、常量不一致。
`_transfer_data` 本身是 `batch_transfer_sync`（同步），wire 复用竞态也不成立。

### 10.1 下一轮的新假设（按优先级）

1. **`batch_register` 在运行中注册 wire**：`send()` 首次使用时
   `manager.engine.batch_register([wire...])`；此时集群里已有其它 RDMA 操作在飞，
   注册表变更可能与进行中的传输冲突（表现为非法地址）。验证：把 wire 的注册挪到 codec 初始化
   （服务启动时注册一次），或在首次 send 前做一次全局 barrier。
2. `mode==2` 分支的 header 写法（`fused` 时由 kernel 写 header）与 `slots=1348` 的 room 编码冲突。
3. 用 `QWEN_GDN_COMPACT`/`bits` 强制 0（已在默认路径）与 12 层/768 组的 tiled 关闭组合再测一次。

### 10.2 阶段结论

- **C40 稳定性已可用**（`QWEN_PD_INT4_GDN=0`，10 波全绿，34–36 tok/s），可作为 P1–P4 的基线；
- INT4 路径的 VMFault **根因未定位**，但已把范围缩到 `StateCodec.send` 内的「注册/传输」环节；
- 下一轮先验证假设 1（把 wire 注册提前到初始化）。


## 11. 2026-12-05 第六轮：INT4 剩余假设全部排除，P0 以「INT4 关」交付

| 改动 | C40 结果 |
|---|---|
| `StateCodec.prepare()`：初始化时分配并注册 wire/batch_wire（不再在首个请求注册） | 仍崩（157 处） |
| `QWEN_GDN_NO_COMPACT=1`：强制 `bits=0`（绕开 `_compact_pack`） | 仍崩（156 处） |

至此 INT4 路径已排除：wire 越界、槽位越界、私有 stream 竞态、mode 分支、AB 调优、
常量差异、运行中注册、compact 编码。**根因仍未定位**，但已确认是 `StateCodec.send` 内部
（`_pack` 写 wire → `batch_transfer_sync` 读 wire）这一段的并发行为。

### 11.1 P0 交付判定

- ✅ **C40 / 32K / 6 预热 + 4 正式波全绿**：`QWEN_PD_INT4_GDN=0`（`runs/p24-c40-noint4`），
  TTFT 2.13–2.20 s、TPOT 451–477 ms、34.2–35.9 tok/s、0 VMFault、0 decode 死亡；
- ⚠ GDN 状态不走 INT4 压缩（payload 略大、压缩比略降）；
- ❌ `QWEN_PD_INT4_GDN=1` 的 VMFault 未修（6 轮实验已排除 8 类假设）。

**决定：以 INT4 关的 C40 配置作为 P1–P4 的基线**，INT4 根因另立 issue（证据链见 §7–§11）。

### 11.2 下一轮（P1 packet127）

1. 读 `1205/kvserve/adapters/pd/lc-overlay/qwen_packet127.py` + `packet127-native/` 的接口，
   确认它与我们 `codec/pd` 的 QSA 页布局的对接点；
2. 先做「只读接入」：把 `packet127-native/*.so` 拷到 `kvserve/codec/pd/native/packet127/`，
   用 `ctypes` 加载并跑一个离线往返测试（同一页 BF16→INT4→BF16，逐字节比对）；
3. 通过后再改在线路径（`split_frames.py` 的 QSA 页编码）。
