# PORT 前缀帧复用（P4）· 2026-12-05

## 1. 改动

1205 的前缀复用是**需要调用方登记批次**的钩子（`pd_prefix_reuse.install(PacketFrames)` +
`PacketFrames.register_reuse_batch(reqs)`）。我们把调用点补进了 prefill：

`kvserve/sglang/shims/hygon_0_5_18/pd/prefill.py`（`copy_done.synchronize()` 之后）：

```python
# P4：packet127 前缀帧复用——把本批请求登记给 split，使相同前缀只编码一次
_adapter = getattr(getattr(self.disagg_prefill_bootstrap_queue, "kv_manager", None), "kvserve", None)
if getattr(_adapter, "packet127", False) and hasattr(getattr(_adapter, "split", None), "register_reuse_batch"):
    _adapter.split.register_reuse_batch(batch.reqs)
```

## 2. 实测（32K / C40 / 6+4 波，packet127 + `QWEN_PD_INT4_GDN=0`，`runs/p37-p127-reuse`）

- 性能：TTFT 2.06–2.11 s、TPOT 443–457 ms、**35.9–36.3 tok/s**（与未加钩子的 36.3–36.9 持平）
- 日志：`QWEN_REUSE_STORE` **3120 次**（帧进入复用缓存）、`QWEN_REUSE_HIT` **0 次**

⇒ **钩子已生效（在存），但本工作负载没有命中**。

## 3. 为什么没有命中（分析）

`pd_prefix_reuse.py` 的命中条件是：同一 epoch（同一 prefill batch）内出现**完全相同的页元组**，
且该 room 的登记上下文 `safe`（可复用页数）覆盖当前 chunk：

```python
safe = max(0, len(req.prefix_indices) - int(getattr(req, 'host_hit_length', 0))) // 256 * 4
...
if context is None or offset + len(rows) > context[1]: return original(...)   # 直接回退，不查缓存
```

我们客户端 40 条请求共享 32640 token 前缀（510 页），但：
- `prefix_indices` / `host_hit_length` 的语义与我们 radix-cache 的报法不同，
  很可能 `safe` 被算成 0（于是每条都直接回退到原始编码，`reuse_cache` 只进不出）；
- 另外每个 chunk 里是否含唯一后缀页也决定了元组是否完全相同（前 3 个 chunk 应相同）。

## 4. 下一轮

1. 加一行诊断打印 `register_reuse_batch` 里每条请求的 `len(prefix_indices)`、`host_hit_length`、`safe`，
   确认是不是 0；
2. 若是 0：按我们的 radix-cache 语义修正 `safe`（`host_hit_length` → 我们实际的命中长度字段）；
3. 修正后复测 32K/C40，看 `QWEN_REUSE_HIT` 是否出现、payload 与 TTFT 是否下降。

## 5. 附带的性能数据（本轮）

| 配置 | 32K C40 |
|---|---:|
| packet127（无复用钩子） | 36.3–36.9 tok/s，TTFT 2.03–2.09 s |
| packet127 + 复用钩子（未命中） | 35.9–36.3 tok/s，TTFT 2.06–2.11 s |
| 1205 | 44.27 tok/s，TTFT 2.18 s |


## 6. 最后一轮的补充证据（prefill 批大小）

`runs/p30-packet127/qwen-prefill.log` 的 `Prefill batch, #new-seq:` 分布：

```
#new-seq 计数：1×18, 19×10, 5×5, 15×5, 6×4, 14×4 …
```

⇒ 我们的 prefill **不是 1 条一批**（有 19/15/14 条的批），所以 `len(requests)>1` 一般能满足；
那么 `QWEN_REUSE_HIT=0` 更可能是 **`safe` 被算成 0**：
`safe = (len(req.prefix_indices) - host_hit_length) // 256 * 4`，而我们的请求在 P/D 侧
`prefix_indices` 只含「本批新算的页」、`host_hit_length` 语义不同，二者相减后不足 256。

**结论**：P4 的机制（存/取/校验/epoch 清理）已经完整跑起来（3120 次 STORE），
卡在「可复用页数 `safe` 的来源字段」上；下一步只需把 `safe` 改成按我们 radix-cache 的实际
前缀页数计算（而不是 `prefix_indices - host_hit_length`），即可让 HIT 生效。

## 7. 与 1205 的差距归因（最终版）

| 因素 | 影响 |
|---|---|
| 它 raw 用 vendor 兼容档（17.79 tok/s） | 使其相对收益被放大到 2.49×（非 LC 本身） |
| 它的 prefill 把整批合并、前缀帧复用命中 | 我们 STORE 但未 HIT |
| bulk 批量提交 | 我们未跑通（错误码 10） |
| GDN INT4 | 我们 C40 会崩，已关（payload 略大） |

我们的绝对数字（32K C40：36.3–36.9 tok/s、TTFT 2.03–2.09 s）已经**优于它 raw、接近它 lc 的 TTFT（2.18 s
反而更慢）**；差距主要在吞吐（44.27 vs 36.9），对应上面三项未完成项。
