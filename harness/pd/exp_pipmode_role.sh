#!/bin/bash
# 在 pip 模式容器内启动一个角色：$1=role(prefill|decode) $2=bind_ip $3=port
set -u
ROLE=$1; IP=$2; PORT=$3
export KVSERVE_ENABLE=1
export KVSERVE_ARM=lc
export KVSERVE_PROFILE=mixhq-qsa-pipeline
export SGLANG_KVSERVE_CONFIG=/opt/cfg.json
export KVSERVE_PD_CODEC=packet127
export QWEN_PD_INT4_GDN=0
export KVSERVE_PD_CONTEXT_LENGTH=66560
export KVSERVE_PD_BOOTSTRAP_PORT=40304
export SGLANG_USE_LIGHTOP=1
export SGLANG_USE_FUSED_TOPK_SOFTMAX=1
export SGLANG_USE_CAUSAL_CONV1D=1
export SGLANG_USE_AITER_LINEAR_ATTN=1
export SGLANG_USE_AITER_AR=1
export SGLANG_W4A8_TPMOE_BACKEND=aiter
export SGLANG_FORCE_AITER_MOE_C=1
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_DP_USE_GATHERV=1
export SGLANG_ENABLE_DP_GATHER_INT8=1
export SGLANG_PLE_ETP_REDUCE_SCATTER=1
export SGLANG_PLE_PIN_MEMORY=off
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd /tmp
exec kvserve-launch \
  --model-path /model --host "$IP" --port "$PORT" \
  --tp-size 8 --dp-size 1 --ep-size 8 --moe-runner-backend triton --dtype bfloat16 \
  --attention-backend fa3 --quantization slimquant_w4a8_marlin \
  --mem-fraction-static 0.8 --context-length 66560 \
  --chunked-prefill-size 8192 --max-prefill-tokens 16384 --max-running-requests 20 \
  --page-size 64 --kv-cache-dtype fp8_e5m2 --trust-remote-code --skip-server-warmup \
  --ple-offload-embedding --disable-prefill-cuda-graph \
  --numa-node 0 3 2 1 4 7 6 5 \
  --disaggregation-mode "$ROLE" --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port 40304 \
  --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3
