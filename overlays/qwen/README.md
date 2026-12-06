# overlays/qwen — 可选模型前向补丁（非压缩主链）

对齐 docs/09 `model-overlays`、docs/14 §B、PLAN §8。  
本目录是 Release `sglang/overlays/pd/*` + `lc-overlay/qwen_kv_tune.py` 的分类副本，
逐文件来源 / sha256 见 [`MANIFEST.json`](MANIFEST.json)。

## 边界（先读）

- **默认不进** `pip install "kvserve[sglang,qwen]"`。
- 关闭 KV 压缩时这些补丁仍可能存在；打开压缩时**不要求**安装本目录才能压主 KV。
- M2 默认 E2E：`overlays=off`。若启用，报告必须写 **`overlays=on`**，且**禁止**把前向优化收益算成压缩收益。
- 这里的收益属于**前向 overlay**，不是压缩比 / LC 收益。

## 布局（63 个文件）

| 目录 | 文件数 | 内容 | 目标侧 |
|---|---:|---|---|
| `qsa/` | 18 | `sparse_attn*.py`、`image-*.py`、`choose-qsa-4k.py`、`replay-*.py`、`bench-qsa.py`、`4k-selection.json` | 部分为 drop-in（`sparse_attn*.py`），其余是调参/回放脚本 |
| `qsa-index-audit/` | 1 | `qsa_indexer.py`（indexer 审计版） | drop-in |
| `gdn/` | 4 | `chunk_fwd.py`、`chunk_delta_h.py`、`gdn_kkt_{filled,grouped}.py` | fla kernel drop-in |
| `moe/` | 8 | `aiter/fused_moe_c_*.py`、`slimquant_*.py`、`image-standard.py` | `aiter` / slimquant 量化层 |
| `hc/` | 17 | `hyperconnection*.py`、`hc_*.py`、`parallel_state.py`、`qwen4_exp*.py`、`tokenizer_manager*.py`、`schedule_batch*.py`、`fused_moe_c_decode|wave.py` | SGLang 模型/管理层 drop-in |
| `profiling/` | 13 | `gdn_*`、`qkl2-*`、`lightop_int8.py`、`quant_runtime.py`、`bench-*.py` | 多数为 profiling，少数 drop-in |
| `prefill-tune/` | 1 | `candidate.py` | 调参 |
| `tune/` | 1 | `qwen_kv_tune.py`（完整 AB；包内 `kvserve.sglang.pd._kv_tune_stub` 仍可独立工作） | PYTHONPATH 模块，无固定落点 |
| `graphs/` | 0 | 占位；Release `overlays/graphs/` 为空 | — |

## 使用：无 mount 落盘

`apply.py` 把有固定落点的 overlay **拷贝**进 SGLang 树（不再依赖 `docker -v`）：

```bash
# 完整性（不需要目标树）
python overlays/qwen/apply.py --verify-manifest
python overlays/qwen/apply.py --list-slots

# 只看计划
python overlays/qwen/apply.py --sglang-root /usr/local/lib/python3.10/dist-packages/sglang/srt \
    --slot hc --slot gdn-fla --print-plan

# 落盘（可选 .orig 备份）
python overlays/qwen/apply.py --sglang-root /usr/local/lib/python3.10/dist-packages/sglang/srt \
    --slot hc --slot qsa-index-audit --slot gdn-fla --apply --backup
```

- `--sglang-root` 指 `sglang/srt`；`--aiter-root` 默认取 `sglang` 同级的 `aiter`。
- 调参脚本（`qsa/choose-*`、`profiling/*`、`prefill-tune/`、`tune/`）不自动落盘，按需直接运行。
- 复现现网曲线时对照 Release `benchmarks/pd/launch_worker.sh` 的 `-v qsa-tune` / `moe-overlay` / `hc-kernels` 列表。

## 打包

```bash
# 目前是 path 安装 / 文档说明；标记与默认包隔离：
pip install -e ".[qwen-overlays]"
```

若将来打进 wheel，须保持“仅 `qwen-overlays` extra 携带本树”，不得进入默认 `[sglang,qwen]`。
