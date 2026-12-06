# clients

自 Release `benchmarks/pd/client_*.py` 等近乎整迁，已改为**无 `/capture`**、节点可配置。

## 端点环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `KVSERVE_PD_PREFILL_IP` / `KVSERVE_PD_DECODE_IP` | `127.0.0.1` | 主机 |
| `KVSERVE_PORT` / `KVSERVE_PD_PREFILL_PORT` | `40202` | Prefill HTTP |
| `KVSERVE_PD_DECODE_PORT` | prefill+1 | Decode HTTP |
| `KVSERVE_PD_BOOTSTRAP_HOST` / `KVSERVE_PD_BOOTSTRAP_PORT` | prefill IP / `40204` | bootstrap |
| `KVSERVE_PD_PREFILL_URL` / `KVSERVE_PD_DECODE_URL` | 由上拼出 | 完整 URL 优先 |

## 数据路径

| 变量 / 位置 | 说明 |
|---|---|
| `KVSERVE_PD_DATA` | 数据根（优先） |
| `harness/pd/data/` | 仓内默认（含 `hotpotqa.jsonl`） |
| `../KVServe_DCU_Release/benchmarks/data/` | 开发时回退（`long-input-ids.json.gz` 等） |

`prefix_client` 需要 `long-input-ids.json.gz` + `DATA_MANIFEST.json`；可 `export KVSERVE_PD_DATA=…/KVServe_DCU_Release/benchmarks/data`。

模型目录：`KVSERVE_MODEL_PATH` / `MODEL_PATH`（默认 `/model`）；`client_qwen` 经 `tokenizer_path()` 读取 `tokenizer.json`。

配合 `../run_pd.py` 与无 mount `launch_worker.sh` 使用。
