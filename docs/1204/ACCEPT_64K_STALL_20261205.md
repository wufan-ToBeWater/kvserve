# ACCEPT · 64K 解码停滞定位（2026-12-05）

## 1. 现象

16 卡（TP8）LC 在 64K 下，正式波里出现 **TPOT 5.9–6.2 s** 的波（两次独立复现）：

```
f98 第一次：TTFT 3 251 / 3 231 / 2 078 ms，TPOT 593 / 393 / 6 178 ms
f98 第二次：TTFT 3 244 / 2 543 / 2 120 ms，TPOT 594 / 5 875 / 1 521 ms
f49（每长度独立进程）：TPOT 588 / 6 279 / 399 ms，p95 19 934 ms
```
同长度 raw 的 TPOT 是 392–406 ms，所以不是全局限速。

## 2. 定位：不是 arena/页数上界，是解码批饱和 + 准入排队

把停滞波拆到请求级（`runs/p11-lc-f49-fresh/l64`，round=2）：

| 分组 | 客户端 TTFT | decode 侧 transfer_duration | decode forward_duration |
|---|---|---:|---:|
| 前 15 条 | ~2.0–2.1 s | 1.5–2.0 s | **18.8 s**（4 token ⇒ 4.7 s/token） |
| 后 5 条 | **19.9 s** | **19.6 s** | 1.97 s（0.5 s/token） |

即：前 15 条先被准入，把解码循环占满（20×64K 上下文下每步 attention 极贵），
后 5 条的 KV 已经算好但 `transfer` 阶段要等 ~19.6 s（解码侧无法同时服务传输/ack），
等前一批跑完它们才被受理，此时解码又变快（0.5 s/token）。

- `num_retractions`：客户端未回传，decode 日志里 retract/preempt 相关行只有 1 条 → **不是抢占**；
- `#running-req` 一直是 20（= `max-running-requests`），说明是并发上限内满载；
- LC 发送侧本身不慢：`QWEN_KV_PIPE` 每 room wall p50 369 ms（pack 183 / rdma 28 / ack 145），不是瓶颈。

## 3. 结论与处置

- **结论**：64K 的「停滞」= 20×65536 上下文在 8 卡上的**解码批饱和**，属于容量/排队问题，
  与 LC 的 arena、页数上界、帧大小都无关（f16/f49/f98 都会出现）。
- **对测量的影响**：64K 的 TPOT/吞吐会被这个效应污染，报告里必须标出「波次」，
  并把 64K 的 TTFT 用**中位数 + 剔除 TPOT>2× 的波**来比较。
- **可选缓解**（未在本轮验证）：64K 降到并发 10；或对 64K 用 output=1（Release 的 32K 表就是 output 1，
  没有解码段，因此不会出现该效应）。

## 4. 证据

```
runs/p11-lc-f49-fresh/l64/qwen-client-coalesced.jsonl      # 逐请求 ttft/tpot
runs/p11-lc-f49-fresh/qwen-decode.log                     # ReqTimeStats(type=decode) 的 transfer/forward
runs/p08-lc-16c-f98{,b}/l64/                              # 两次独立复现
```
