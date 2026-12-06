#!/usr/bin/env bash
# 常驻容器 + exec 启动 P/D 服务（便于反复起停、改参数做性能测试）。
#
# 与「一条 docker run 直接起服务」的区别：
#   - 容器一次创建后长期存活（sleep infinity），设备/挂载/环境固定；
#   - 服务用 docker exec 在容器内启动，改参数只需重新 exec；
#   - 容器内可 exec 进 shell 检查 /opt/hyhal、IB 设备、/model、kvserve 挂载。
#
# 用法（P、D 各一份容器，名字带角色）：
#   ./harness/pd/container.sh create prefill
#   ./harness/pd/container.sh create decode
#   ./harness/pd/container.sh serve  prefill          # 前台
#   ./harness/pd/container.sh serve  decode --bg      # 后台 + 日志
#   ./harness/pd/container.sh wait   prefill          # 轮询 /model_info
#   ./harness/pd/container.sh logs   prefill
#   ./harness/pd/container.sh kill   prefill          # 只杀服务，容器保留
#   ./harness/pd/container.sh shell  prefill
#   ./harness/pd/container.sh client prefill smoke    # 容器内跑压测客户端
#   ./harness/pd/container.sh rm     prefill
#
# serve 时可用环境变量覆盖 create 时的取值（不必重建容器）：
#   KVSERVE_ARM=raw KVSERVE_PROFILE=fp8-qsa-raw ./harness/pd/container.sh serve prefill
#   KVSERVE_PD_HOST=10.1.14.67 ./harness/pd/container.sh serve decode --bg
#
# 默认 8 卡（Release 8x8）：P/D 都绑 0,1,2,3,4,5,6,7；tp/ep 跟卡数联动。
# 网卡默认 4 轨：--disaggregation-ib-device shca_0,shca_1,shca_2,shca_3
#   + MC_ENABLE_DEST_DEVICE_AFFINITY=1（与 PLAN.json multi_rail 一致）。
#   KVSERVE_PD_CARDS=6,7 ./harness/pd/container.sh create prefill   # 可降到 2/4 卡
#   KVSERVE_PD_IB_DEVICE=shca_0 ./harness/pd/container.sh serve prefill  # 单轨
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/harness/pd"
ENV_FILE="${KVSERVE_PD_ENV_FILE:-$HERE/qwen_pd.env}"
IMAGE="${KVSERVE_IMAGE:-}"
MODEL="${KVSERVE_MODEL_PATH_HOST:-/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp}"
RUN_DIR="${KVSERVE_RUN_DIR:-$ROOT/runs}"
CONTEXT="${KVSERVE_PD_CONTEXT_LENGTH:-24576}"
TAG="${KVSERVE_RUN_TAG:-qwen}"
PREFIX="kvserve-${TAG}"

log() { printf '[container] %s\n' "$*" >&2; }

usage() {
  awk 'NR>1 { if (/^#/) { sub(/^# ?/, ""); print } else { exit } }' "$0"
  exit 2
}

name_of() { printf '%s-%s' "$PREFIX" "$1"; }
cname() { name_of "$1"; }

need_role() {
  case "${1:-}" in
    prefill|decode) ;;
    *) log "角色必须是 prefill|decode"; exit 2 ;;
  esac
}

host_ip() {
  if [[ -n "${KVSERVE_PD_HOST:-}" ]]; then
    printf '%s' "$KVSERVE_PD_HOST"
    return
  fi
  hostname -I | awk '{print $1}'
}

port_of() { [[ "$1" == prefill ]] && printf '40202' || printf '40203'; }
# 与 client_qwen.py 默认 BOOTSTRAP_PORT=40204 对齐（SGLang 默认 8998，不显式传会握手失败）
bootstrap_port() { printf '%s' "${KVSERVE_PD_BOOTSTRAP_PORT:-40204}"; }

# --- 容器创建 ---------------------------------------------------------------
cmd_create() {
  local role="${1:-}" name
  need_role "$role"
  name="$(cname "$role")"

  if docker inspect "$name" >/dev/null 2>&1; then
    log "容器已存在：$name（先 rm 再 create 以应用新挂载）"
    return 0
  fi
  [[ -n "$IMAGE" ]] || { log "请设置 KVSERVE_IMAGE（images/ 内 tar 导入后的 tag 或 sha256）"; exit 2; }
  [[ -f "$ENV_FILE" ]] || { log "缺少 env 文件：$ENV_FILE"; exit 2; }
  mkdir -p "$RUN_DIR"

  # decode 侧 pipeline 必须关闭（Release launch_worker.sh）
  local role_env=()
  role_env+=(-e "KVSERVE_PD_ROLE=$role")
  if [[ "$role" == decode ]]; then
    role_env+=(-e "QWEN_PD_LC_PIPELINE=off" -e "KVSERVE_LC_PIPELINE=off")
  fi

  # 卡绑定沿用 Release 8x8：ROCR 选物理卡，HIP/CUDA 用逻辑号 0..N-1
  local cards="${KVSERVE_PD_CARDS:-0,1,2,3,4,5,6,7}"
  local ncards; ncards="$(awk -F, '{print NF}' <<<"$cards")"
  case "$ncards" in
    2|4|8) ;;
    *) log "P/D 支持 2/4/8 卡，当前：$cards"; exit 2 ;;
  esac
  local logical; logical="$(seq -s, 0 $((ncards - 1)))"
  local ib="${KVSERVE_PD_IB_DEVICE:-$(default_ib "$ncards")}"
  # 多轨时开 Mooncake dest-device affinity（Release 8x8 PLAN：ib_affinity=1）
  local affinity="${KVSERVE_PD_MC_DEST_AFFINITY:-}"
  if [[ -z "$affinity" ]]; then
    [[ "$ib" == *,* ]] && affinity=1 || affinity=0
  fi
  log "绑卡 $name：ROCR_VISIBLE_DEVICES=$cards HIP/CUDA=$logical ncards=$ncards"
  log "网卡 $name：IB=$ib MC_DEST_AFFINITY=$affinity"

  log "创建 $name（$role） image=$IMAGE"
  # boot/sitecustomize.py must be first: spawn() scheduler workers re-exec
  # Python and need kvserve shims before importing stock sglang (Decode PLE).
  docker create \
    --name "$name" \
    --init \
    --pull=never \
    --network host --ipc host \
    --group-add video --cap-add IPC_LOCK \
    --ulimit memlock=-1:-1 --ulimit stack=67108864 \
    --security-opt seccomp=unconfined \
    --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband \
    -v /opt/hyhal:/opt/hyhal:ro \
    -v /usr/local/hyhal:/usr/local/hyhal:ro \
    -v "$MODEL:/model:ro" \
    -v "$ROOT:/kvserve:ro" \
    -v "$RUN_DIR:/runs:rw" \
    --env-file "$ENV_FILE" \
    -e PYTHONPATH=/kvserve/harness/pd/boot:/kvserve \
    -e "ROCR_VISIBLE_DEVICES=$cards" \
    -e "HIP_VISIBLE_DEVICES=$logical" \
    -e "CUDA_VISIBLE_DEVICES=$logical" \
    -e "MC_ENABLE_DEST_DEVICE_AFFINITY=$affinity" \
    -e "KVSERVE_PD_BOOTSTRAP_PORT=$(bootstrap_port)" \
    "${role_env[@]}" \
    --entrypoint sleep \
    "$IMAGE" infinity >/dev/null

  docker start "$name" >/dev/null
  log "已启动空容器（sleep infinity），后续用 serve 起服务"
}

cmd_ensure_running() {
  local name; name="$(cname "$1")"
  docker inspect "$name" >/dev/null 2>&1 || { log "容器不存在：$name（先 create）"; exit 2; }
  if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != "true" ]]; then
    docker start "$name" >/dev/null
  fi
}

# --- sglang 参数 ------------------------------------------------------------
# tp/ep 跟可见卡数走（create 写入的 ROCR，或 serve 时 KVSERVE_PD_CARDS 覆盖）。
n_cards_of() {
  local cards="${KVSERVE_PD_CARDS:-0,1,2,3,4,5,6,7}"
  awk -F, '{print NF}' <<<"$cards"
}

default_numa() {
  local n="$1"
  case "$n" in
    2) printf '6 5' ;;          # 历史 2 卡默认（HCU6,7）
    4) printf '0 3 2 1' ;;
    8) printf '0 3 2 1 4 7 6 5' ;; # Release a14 8 卡
    *) log "无法推导 $n 卡 NUMA；请设 KVSERVE_PD_NUMA"; exit 2 ;;
  esac
}

# Release 8x8 multirail：8 卡用满 shca_0..3；2 卡单轨 shca_0。
default_ib() {
  local n="$1"
  case "$n" in
    2) printf 'shca_0' ;;
    4) printf 'shca_0,shca_1' ;;
    8) printf 'shca_0,shca_1,shca_2,shca_3' ;;
    *) log "无法推导 $n 卡 IB；请设 KVSERVE_PD_IB_DEVICE"; exit 2 ;;
  esac
}

sglang_args() {
  local role="$1" ip port ncards ib boot
  ip="${KVSERVE_PD_HOST:-$(host_ip)}"
  port="$(port_of "$role")"
  ncards="$(n_cards_of)"
  ib="${KVSERVE_PD_IB_DEVICE:-$(default_ib "$ncards")}"
  boot="$(bootstrap_port)"

  local common=(
    -m harness.pd.entry_sglang
    --model-path /model
    --host "$ip" --port "$port"
    --trust-remote-code
    --tp-size "$ncards" --dp-size 1 --ep-size "$ncards"
    --moe-runner-backend triton
    --dtype bfloat16
    --attention-backend fa3
    --quantization slimquant_w4a8_marlin
    --mem-fraction-static "${QWEN_BENCH_MEM_FRACTION:-0.80}"
    --context-length "$CONTEXT"
    --chunked-prefill-size "${QWEN_BENCH_CHUNK:-8192}"
    --max-prefill-tokens "${QWEN_BENCH_MAX_PREFILL:-16384}"
    --enable-request-time-stats-logging
    --max-running-requests "${QWEN_4K_MAX_RUNNING:-20}"
    --page-size 64
    --kv-cache-dtype fp8_e5m2
    --skip-server-warmup
    --ple-offload-embedding
    --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port "$boot"
    --disaggregation-ib-device "$ib"
    --disaggregation-mode "$role"
  )

  # graph：decode 默认打开 breakable CUDA graph（与 Release_1205 对齐；实测 TPOT -8%、吞吐 +5%，
  # TTFT 不回退）。早期版本开 graph 曾在 Capturing batches 时撞 ngram/ple_state_pool assert，
  # 如遇到可用 KVSERVE_DECODE_GRAPH_ARGS="--disable-cuda-graph" 回退。
  # prefill 侧保持关闭（我们与 Release 的 prefill graph 均未启用）。
  local graph=()
  if [[ "$role" == prefill ]]; then
    # shellcheck disable=SC2206
    graph=(${KVSERVE_PREFILL_GRAPH_ARGS:---disable-cuda-graph})
  else
    # shellcheck disable=SC2206
    graph=(${KVSERVE_DECODE_GRAPH_ARGS:---cuda-graph-backend-decode breakable --cuda-graph-max-bs-decode 20 --cuda-graph-bs-decode 1 2 4 8 12 16 20})
  fi

  local numa=()
  # shellcheck disable=SC2206
  numa=(--numa-node ${KVSERVE_PD_NUMA:-$(default_numa "$ncards")})

  printf '%s\n' "${common[@]}" "${graph[@]}" "${numa[@]}"
}

# --- 起/停服务 --------------------------------------------------------------
cmd_serve() {
  local role="${1:-}" bg="${2:-}" name logf
  need_role "$role"
  name="$(cname "$role")"
  cmd_ensure_running "$role"
  [[ -n "${KVSERVE_PD_HOST:-}" ]] || log "未设 KVSERVE_PD_HOST，用 hostname -I 首地址：$(host_ip)"
  mkdir -p "$RUN_DIR"
  logf="$RUN_DIR/${TAG}-${role}.log"

  local -a args
  mapfile -t args < <(sglang_args "$role")

  # serve 时覆盖 create 写入 env 的取值，避免为换 arm/profile 重建容器
  local -a override=()
  [[ -n "${KVSERVE_ARM:-}" ]] && override+=(-e "KVSERVE_ARM=$KVSERVE_ARM")
  [[ -n "${KVSERVE_PROFILE:-}" ]] && override+=(-e "KVSERVE_PROFILE=$KVSERVE_PROFILE")
  [[ -n "${SGLANG_KVSERVE_CONFIG:-}" ]] && override+=(-e "SGLANG_KVSERVE_CONFIG=$SGLANG_KVSERVE_CONFIG")
  # Mooncake / TransferEngine 绑定业务面 IP（ib0），避免落到 10.x 管理网
  local hip="${KVSERVE_PD_HOST:-$(host_ip)}"
  override+=(-e "SGLANG_HOST_IP=$hip")
  override+=(-e "KVSERVE_PD_BOOTSTRAP_PORT=$(bootstrap_port)")
  # Always refresh PYTHONPATH so已有容器也能拿到 boot/sitecustomize（Decode PLE）
  override+=(-e "PYTHONPATH=/kvserve/harness/pd/boot:/kvserve")
  # Optional: align Prefill/Decode LC pipeline (peer profile must match).
  [[ -n "${QWEN_PD_LC_PIPELINE:-}" ]] && override+=(-e "QWEN_PD_LC_PIPELINE=$QWEN_PD_LC_PIPELINE")
  [[ -n "${KVSERVE_LC_PIPELINE:-}" ]] && override+=(-e "KVSERVE_LC_PIPELINE=$KVSERVE_LC_PIPELINE")
  [[ -n "${QWEN_BENCH_PIPELINE:-}" ]] && override+=(-e "QWEN_BENCH_PIPELINE=$QWEN_BENCH_PIPELINE")
  # KVCOMM_RDMA/byte accounting trace (Release launch_worker.sh: prefill only).
  [[ -n "${QWEN_KV_COMM_TRACE:-}" ]] && override+=(-e "QWEN_KV_COMM_TRACE=$QWEN_KV_COMM_TRACE")
  # 实验开关统一透传：逐个白名单太容易漏（QWEN_GDN_SPLIT_RDMA 就这么静默失效过）。
  # 只转发已导出的标量 KVSERVE_/QWEN_/SGLANG_ 变量；runtime_env 里的默认值随后追加，
  # docker 后出现的 -e 覆盖先前同名项。
  local passthrough
  while IFS= read -r passthrough; do
    case "$passthrough" in
      KVSERVE_*|QWEN_*|SGLANG_*)
        [[ "$passthrough" == "KVSERVE_PD_ENV_FILE" ]] && continue
        override+=(-e "$passthrough=${!passthrough}")
        ;;
    esac
  done < <(compgen -e)
  # Release 运行时调优环境（benchmarks/pd/launch_worker.sh 固定带这组）。
  # 缺失时 w4a8 MoE 落到 lightop 原生 kernel 的尺寸白名单之外，首个 forward 直接：
  #   AssertionError: lightop unsupport this size E:64, N:640, K:2560
  # 逐项 `${KEY:-default}`：runs/*.env 里显式设了就以那边为准。
  local -a runtime_env=(
    SGLANG_USE_LIGHTOP=1
    SGLANG_USE_FUSED_TOPK_SOFTMAX=1
    SGLANG_USE_CAUSAL_CONV1D=1
    SGLANG_USE_AITER_LINEAR_ATTN=1
    SGLANG_USE_AITER_AR=1
    W8A8_SUPPORT_METHODS=3
    SGLANG_W4A8_TPMOE_BACKEND=aiter
    SGLANG_FORCE_AITER_MOE_C=1
    SGLANG_ROCM_USE_AITER_MOE=0
    SGLANG_DP_USE_GATHERV=1
    SGLANG_ENABLE_DP_GATHER_INT8=1
    SGLANG_PLE_ETP_REDUCE_SCATTER=1
    OMP_NUM_THREADS=4
    HF_HUB_OFFLINE=1
    TRANSFORMERS_OFFLINE=1
    # 崩溃诊断默认开：py-spy --native attach ROCm 进程会卡死被 attach 的 scheduler
    # （状态 T）并一直占着 53GB+ VRAM，下一次启动必然 OOM。这里关掉。
    SGLANG_PYSPY_DUMP_BEFORE_CRASH=0
    SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0
  )
  local kv key
  for kv in "${runtime_env[@]}"; do
    key="${kv%%=*}"
    override+=(-e "$key=${!key:-${kv#*=}}")
  done
  if ((${#override[@]})); then
    log "覆盖：${override[*]}"
  fi

  # 先杀掉旧进程，避免残留 + 新进程抢端口/搅日志。
  # 卡死的 SGLang 会安装 SIGTERM handler，必须 TERM → KILL 升级；
  # 模式用 [e]/[s] 首字母类，避免 pkill 匹配到本条 bash 自身。
  docker exec "$name" bash -c \
    "pkill -f '[e]ntry_sglang|[s]glang\.launch_server|[s]glang::scheduler' 2>/dev/null || true
     sleep 2
     pkill -9 -f '[e]ntry_sglang|[s]glang\.launch_server|[s]glang::scheduler' 2>/dev/null || true" || true
  sleep 1

  log "启动 $role：python3 ${args[*]}"
  log "日志：$logf"

  if [[ "$bg" == "--bg" ]]; then
    # docker exec -d：客户端断开后服务仍在；日志重定向到容器内 /runs
    # 用非 login shell，避免 /etc/profile 覆盖 PYTHONPATH
    docker exec -d "${override[@]+"${override[@]}"}" "$name" bash -c \
      "exec python3 $(printf '%q ' "${args[@]}") >'/runs/${TAG}-${role}.log' 2>&1"
    log "后台启动已提交；健康等待：$0 wait $role"
  else
    docker exec "${override[@]+"${override[@]}"}" "$name" python3 "${args[@]}" 2>&1 | tee "$logf"
  fi
}

cmd_wait() {
  local role="${1:-}" name ip port timeout="${2:-900}"
  need_role "$role"
  name="$(cname "$role")"
  cmd_ensure_running "$role"
  ip="${KVSERVE_PD_HOST:-$(host_ip)}"
  port="$(port_of "$role")"
  log "等待 http://$ip:$port/model_info（最多 ${timeout}s；进程退出则立即失败）"
  docker exec "$name" python3 -c '
import subprocess, sys, time, urllib.request
url, deadline = sys.argv[1], time.time() + float(sys.argv[2])
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
last = None
seen_proc = False
started = time.time()
# [e]/[s] 首字母类：避免 pgrep 匹配到本 python -c 自身的命令行。
pattern = r"[e]ntry_sglang|[s]glang\.launch_server"
while time.time() < deadline:
    try:
        with opener.open(url, timeout=5):
            print("ready:", url)
        sys.exit(0)
    except Exception as exc:
        last = exc
    alive = subprocess.run(
        ["pgrep", "-f", pattern],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0
    if alive:
        seen_proc = True
    elif seen_proc or time.time() - started > 45:
        # 曾见过进程、或启动 45s 后仍无进程 → 服务已崩，别空等到 timeout
        print(
            "server process gone; abort wait:", url, "last error:", last,
            file=sys.stderr,
        )
        sys.exit(1)
    time.sleep(5)
print("not ready:", url, "last error:", last, file=sys.stderr)
sys.exit(1)
' "http://$ip:$port/model_info" "$timeout"
}

cmd_kill() {
  local role="${1:-}" name
  need_role "$role"
  name="$(cname "$role")"
  # TERM → KILL：hung 的 SGLang 会吞掉 SIGTERM（同 cmd_serve 的预清理）。
  docker exec "$name" bash -c \
    "pkill -f '[e]ntry_sglang|[s]glang\.launch_server|[s]glang::scheduler' 2>/dev/null || true
     sleep 2
     pkill -9 -f '[e]ntry_sglang|[s]glang\.launch_server|[s]glang::scheduler' 2>/dev/null || true" || true
  log "已请求停止 $role 内服务（容器保留）"
}

# --- 辅助 -------------------------------------------------------------------
cmd_shell() {
  local role="${1:-}" name
  need_role "$role"
  name="$(cname "$role")"
  cmd_ensure_running "$role"
  exec docker exec -it "$name" bash
}

cmd_logs() {
  local role="${1:-}"
  need_role "$role"
  tail -n "${2:-200}" "$RUN_DIR/${TAG}-${role}.log"
}

# 客户端脚本分派：client_qwen 吃位置参数（smoke/ab/pipeline/qsa-long），
# coalesced / prefix 是 Release 口径的独立脚本，只吃环境变量。
client_script() {
  case "${1:-}" in
    coalesced) printf '%s' /kvserve/harness/pd/clients/coalesced_client.py ;;
    prefix)    printf '%s' /kvserve/harness/pd/clients/prefix_client.py ;;
    *)         printf '%s' /kvserve/harness/pd/clients/client_qwen.py ;;
  esac
}

cmd_client() {
  local role="${1:-}" mode="${2:-smoke}" name out script
  need_role "$role"
  name="$(cname "$role")"
  cmd_ensure_running "$role"
  shift 2 || true
  mkdir -p "$RUN_DIR"
  out="$RUN_DIR/${TAG}-client-$mode.jsonl"
  script="$(client_script "$mode")"
  log "客户端 mode=$mode -> $out（script=$script）"
  local -a extra=()
  local v
  # ab 与 Release 口径客户端的全部标量开关；不在此列的不会进容器
  for v in KVSERVE_ROOM_BASE KVSERVE_ROOM_ALIGN KVSERVE_AB_LENGTH \
           KVSERVE_AB_CONCURRENCY KVSERVE_AB_OUTPUT KVSERVE_AB_ROUNDS \
           QWEN_PD_CALIBRATE QWEN_TUNE_LENGTHS QWEN_BENCH_PROFILE \
           KVSERVE_PD_ROUNDS KVSERVE_PD_WARMUP_ROUNDS KVSERVE_PD_OUTPUT \
           KVSERVE_PD_CONCURRENCY KVSERVE_PREFIX_TOKENS KVSERVE_PREFIX_DATA \
           KVSERVE_MODEL_PATH; do
    [[ -n "${!v:-}" ]] && extra+=(-e "$v=${!v}")
  done
  local -a argv=()
  case "$mode" in
    coalesced|prefix) ;;            # 这两个客户端没有位置参数
    *) argv=("$mode") ;;
  esac
  docker exec "${extra[@]+"${extra[@]}"}" \
    -e KVSERVE_PD_PREFILL_IP="${KVSERVE_PD_PREFILL_IP:-$(host_ip)}" \
    -e KVSERVE_PD_DECODE_IP="${KVSERVE_PD_DECODE_IP:-$(host_ip)}" \
    -e KVSERVE_PD_BOOTSTRAP_HOST="${KVSERVE_PD_BOOTSTRAP_HOST:-${KVSERVE_PD_PREFILL_IP:-$(host_ip)}}" \
    -e KVSERVE_PD_BOOTSTRAP_PORT="$(bootstrap_port)" \
    -e KVSERVE_MODEL_PATH=/model \
    "$name" python3 -u "$script" "${argv[@]+"${argv[@]}"}" "$@" 2>&1 | tee "$out"
}

cmd_status() {
  for role in prefill decode; do
    local name; name="$(cname "$role")"
    if docker inspect "$name" >/dev/null 2>&1; then
      printf '%-8s %-24s %s\n' "$role" "$name" \
        "$(docker inspect -f '{{.State.Status}}' "$name")"
    else
      printf '%-8s %-24s %s\n' "$role" "$name" "(absent)"
    fi
  done
}

cmd_rm() {
  local role="${1:-}" name
  need_role "$role"
  name="$(cname "$role")"
  docker rm -f "$name" >/dev/null 2>&1 || true
  log "已删除 $name"
}

case "${1:-}" in
  create) shift; cmd_create "$@" ;;
  serve)  shift; cmd_serve "$@" ;;
  wait)   shift; cmd_wait "$@" ;;
  kill)   shift; cmd_kill "$@" ;;
  shell)  shift; cmd_shell "$@" ;;
  logs)   shift; cmd_logs "$@" ;;
  client) shift; cmd_client "$@" ;;
  rm)     shift; cmd_rm "$@" ;;
  status) shift; cmd_status "$@" ;;
  *) usage ;;
esac
