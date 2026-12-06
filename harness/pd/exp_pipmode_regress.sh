#!/usr/bin/env bash
# 场景 2/3：同一个镜像 + wheel 安装，KVSERVE_ENABLE=0 / 1 的入口行为验证。
set -uo pipefail
IMG=sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5
ROOT=/public/home/wufan3/xiangmu/KVServe_GLM-5.3-Flash
WHL=$(ls "$ROOT"/wheelhouse/kvserve-*.whl | head -1)
CFG=$ROOT/kvserve_git/harness/pd/configs/split_mixhq.json
OUT=$ROOT/kvserve_git/runs/p46-pipmode
NODE=a14r4n13
mkdir -p "$OUT"
ssh -o BatchMode=yes "$NODE" "docker rm -f pipmode >/dev/null 2>&1; docker run -d --name pipmode --network host --ipc host \
  --group-add video --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband \
  --security-opt seccomp=unconfined \
  -v /opt/hyhal:/opt/hyhal:ro -v /usr/local/hyhal:/usr/local/hyhal:ro \
  -v /public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp:/model:ro \
  -v $ROOT/wheelhouse:/whl:ro -v $CFG:/opt/cfg.json:ro \
  --entrypoint sleep $IMG infinity >/dev/null && echo container_up"
ssh -o BatchMode=yes "$NODE" "docker exec pipmode bash -lc 'python3 -m venv --system-site-packages /opt/venv >/dev/null && \
  /opt/venv/bin/pip install --no-deps --no-index /whl/$(basename "$WHL") 2>&1 | tail -2 && \
  /opt/venv/bin/python -c \"import kvserve,sys;print(\\\"kvserve\\\",kvserve.__version__,kvserve.__file__)\" && \
  ls /opt/venv/bin | grep kvserve'" 

run_case() {  # $1=name $2=enable
  local name=$1 en=$2
  echo "=== case $name (KVSERVE_ENABLE=$en)"
  ssh -o BatchMode=yes "$NODE" "docker exec -d pipmode bash -lc 'KVSERVE_ENABLE=$en KVSERVE_ARM=lc KVSERVE_PROFILE=mixhq-qsa-pipeline \
    SGLANG_KVSERVE_CONFIG=/opt/cfg.json KVSERVE_PD_CODEC=packet127 QWEN_PD_INT4_GDN=0 \
    KVSERVE_PD_CONTEXT_LENGTH=66560 PYTHONPATH=/opt/venv/lib/python3.10/site-packages \
    /opt/venv/bin/kvserve-launch --model-path /model --host 12.1.14.73 --port 40302 \
    --tp-size 8 --dp-size 1 --ep-size 8 --moe-runner-backend triton --dtype bfloat16 \
    --attention-backend fa3 --mem-fraction-static 0.8 --context-length 66560 \
    --chunked-prefill-size 8192 --max-prefill-tokens 16384 --max-running-requests 20 \
    --page-size 64 --kv-cache-dtype fp8_e5m2 --trust-remote-code --skip-server-warmup \
    --ple-offload-embedding --numa-node 0 3 2 1 4 7 6 5 \
    --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port 40304 --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3 \
    > /tmp/$name.log 2>&1'"
  local i=0 ok=0
  while [ $i -lt 150 ]; do
    sleep 6; i=$((i+1))
    code=$(ssh -o BatchMode=yes "$NODE" "docker exec pipmode bash -lc 'curl -s -m3 -o /dev/null -w %{http_code} http://12.1.14.73:40302/model_info' 2>/dev/null")
    [ "$code" = "200" ] && { ok=1; break; }
    ssh -o BatchMode=yes "$NODE" "docker exec pipmode bash -lc 'pgrep -f sglang.launch_server >/dev/null || exit 9'" >/dev/null 2>&1 || { echo "process exited"; break; }
  done
  echo "ready=$ok after $((i*6))s"
  ssh -o BatchMode=yes "$NODE" "docker exec pipmode bash -lc 'grep -E \"KVSERVE_ENTRY|KVSERVE_BOOT|KVServe LC ready|QWEN_PACKET127_READY\" /tmp/$name.log | head -6'" | tee "$OUT/$name.log"
  ssh -o BatchMode=yes "$NODE" "docker exec pipmode bash -lc 'pkill -f sglang.launch_server; pkill -f kvserve-launch' " >/dev/null 2>&1
  sleep 8
}

run_case env0 0
run_case env1 1
ssh -o BatchMode=yes "$NODE" "docker rm -f pipmode >/dev/null 2>&1; echo cleaned"
