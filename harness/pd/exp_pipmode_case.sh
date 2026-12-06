#!/bin/bash
# 在容器内运行：$1=name $2=KVSERVE_ENABLE(0/1)
set -u
NAME=$1; EN=$2
LOG=/tmp/$NAME.log
if [ "$EN" = "1" ]; then
  export KVSERVE_ARM=lc
  export KVSERVE_PROFILE=mixhq-qsa-pipeline
  export SGLANG_KVSERVE_CONFIG=/opt/cfg.json
  export KVSERVE_PD_CODEC=packet127
  export QWEN_PD_INT4_GDN=0
  export KVSERVE_PD_CONTEXT_LENGTH=66560
else
  unset KVSERVE_ARM KVSERVE_PROFILE SGLANG_KVSERVE_CONFIG KVSERVE_PD_CODEC QWEN_PD_INT4_GDN
fi
export KVSERVE_ENABLE=$EN
# 与容器环境一致的引擎开关（缺了会让 MoE 走 lightop 的不支持尺寸）
export SGLANG_USE_LIGHTOP=1 SGLANG_USE_FUSED_TOPK_SOFTMAX=1 SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1 SGLANG_USE_AITER_AR=1 SGLANG_W4A8_TPMOE_BACKEND=aiter
export SGLANG_FORCE_AITER_MOE_C=1 SGLANG_ROCM_USE_AITER_MOE=0 SGLANG_DP_USE_GATHERV=1
export SGLANG_ENABLE_DP_GATHER_INT8=1 SGLANG_PLE_ETP_REDUCE_SCATTER=1 SGLANG_PLE_PIN_MEMORY=off
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nohup kvserve-launch --model-path /model --host 12.1.14.73 --port 40302 \
  --tp-size 8 --dp-size 1 --ep-size 8 --moe-runner-backend triton --dtype bfloat16 \
  --attention-backend fa3 --quantization slimquant_w4a8_marlin --mem-fraction-static 0.8 --context-length 66560 \
  --chunked-prefill-size 8192 --max-prefill-tokens 16384 --max-running-requests 20 \
  --page-size 64 --kv-cache-dtype fp8_e5m2 --trust-remote-code --skip-server-warmup \
  --disable-prefill-cuda-graph \
  --ple-offload-embedding --numa-node 0 3 2 1 4 7 6 5 \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port 40304 --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3 \
  > "$LOG" 2>&1 &
code=000
for i in $(seq 1 100); do
  sleep 6
  code=$(curl -s -m3 -o /dev/null -w '%{http_code}' http://12.1.14.73:40302/model_info)
  [ "$code" = 200 ] && break
  pgrep -f "kvserve-launch|sglang.launch_server" >/dev/null || { echo "process_gone"; break; }
done
echo "ready=$code after $((i*6))s"
grep -E "KVSERVE_ENTRY|KVSERVE_BOOT|KVServe LC ready|QWEN_PACKET127_READY" "$LOG" | head -6
pkill -f sglang.launch_server; pkill -f kvserve-launch
sleep 5
echo stopped
