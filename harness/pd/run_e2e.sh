#!/usr/bin/env bash
# 登录节点一条命令编排 1P1D：ssh 并行起 P/D → 并行 wait → client →（可选）collect。
# 单机积木仍是 container.sh；本脚本只做跨节点串线（墙钟 ≈ max(Tp, Td)）。
#
# 用法：
#   export KVSERVE_IMAGE=sha256:461f8146292d3ca327f0b44350cbe2f29650783d2fa4b1d9179b21fc8a190ec5
#   ./harness/pd/run_e2e.sh all a12r1n11 a12r1n10              # 起服务 + smoke
#   ./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 --mode full  # 正式压测
#   ./harness/pd/run_e2e.sh up    a12r1n11 a12r1n10            # 只起 P/D 并 wait
#   ./harness/pd/run_e2e.sh bench a12r1n11 a12r1n10 --mode full # 服务已起，只跑 client
#   ./harness/pd/run_e2e.sh down  a12r1n11 a12r1n10            # kill 服务（保留容器）
#   ./harness/pd/run_e2e.sh down  a12r1n11 a12r1n10 --rm       # kill + 删容器
#   ./harness/pd/run_e2e.sh status a12r1n11 a12r1n10
#
# 业务 IP（--host / 客户端）默认从各节点 ib0 解析（12.x）；也可显式给：
#   ./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 \
#     --prefill-ip 12.1.12.11 --decode-ip 12.1.12.10
#
# 换 arm 重跑（不重建容器）：
#   KVSERVE_ARM=raw KVSERVE_PROFILE=fp8-qsa-raw \
#     ./harness/pd/run_e2e.sh all a12r1n11 a12r1n10 --mode full
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONTAINER="$ROOT/harness/pd/container.sh"
SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15)

log() { printf '[e2e] %s\n' "$*" >&2; }
die() { log "ERROR: $*"; exit 2; }

usage() {
  awk 'NR>1 { if (/^#/) { sub(/^# ?/, ""); print } else { exit } }' "$0"
  exit 2
}

need_image() {
  [[ -n "${KVSERVE_IMAGE:-}" ]] || die "请设置 KVSERVE_IMAGE（两边节点已导入的 tag / sha256）"
}

# 从计算节点解析 ib0 地址；没有 ib0 时退回 hostname -I 第一个非 10./173. 的地址。
resolve_ib_ip() {
  local host="$1"
  ssh "${SSH_OPTS[@]}" "$host" 'bash -s' <<'EOF'
set -euo pipefail
if ip -br addr show ib0 >/dev/null 2>&1; then
  ip -4 -br addr show ib0 | awk '{print $3}' | cut -d/ -f1
  exit 0
fi
# fallback: prefer 12.x then first non-mgmt
hostname -I | tr ' ' '\n' | awk '
  $0 ~ /^12\./ { print; found=1; exit }
  END { if (!found) exit 1 }
' || hostname -I | awk '{print $1}'
EOF
}

remote() {
  # remote <ssh-host> [KEY=VAL ...] -- <container.sh args...>
  local host="$1"; shift
  local -a env_kv=()
  while [[ $# -gt 0 && "$1" != "--" ]]; do
    env_kv+=("$1"); shift
  done
  [[ "${1:-}" == "--" ]] || die "remote: missing --"
  shift
  local -a cmd=("$@")
  local extras="" e
  for e in "${env_kv[@]+"${env_kv[@]}"}"; do
    extras+=" $(printf '%q' "$e")"
  done
  # 透传本机已导出的 KVSERVE_/QWEN_/SGLANG_ 开关（实验开关很多，逐个列举容易漏；
  # 之前 QWEN_GDN_DEBUG 就因为没列进来而静默失效）。只取标量导出的变量。
  local forwarded="" name
  while IFS= read -r name; do
    case "$name" in
      KVSERVE_*|QWEN_*|SGLANG_*)
        [[ "$name" == "KVSERVE_PD_ENV_FILE" ]] && continue
        forwarded+=" $(printf '%s=%q' "$name" "${!name}")"
        ;;
    esac
  done < <(compgen -e)
  # 共享盘上的脚本；把必要环境塞进远程 bash。
  # shellcheck disable=SC2029
  ssh "${SSH_OPTS[@]}" "$host" \
    "export KVSERVE_IMAGE=$(printf '%q' "${KVSERVE_IMAGE}") \
            KVSERVE_RUN_TAG=$(printf '%q' "${KVSERVE_RUN_TAG:-qwen}") \
            KVSERVE_RUN_DIR=$(printf '%q' "${KVSERVE_RUN_DIR:-}") \
            KVSERVE_PD_CONTEXT_LENGTH=$(printf '%q' "${KVSERVE_PD_CONTEXT_LENGTH:-24576}") \
            KVSERVE_MODEL_PATH_HOST=$(printf '%q' "${KVSERVE_MODEL_PATH_HOST:-/public/share/rogon_admin/models/Qwen3.8-Flash-Next-w4a8-slimquant-ngram-int8-mtp}") \
            KVSERVE_ARM=$(printf '%q' "${KVSERVE_ARM:-}") \
            KVSERVE_PROFILE=$(printf '%q' "${KVSERVE_PROFILE:-}") \
            SGLANG_KVSERVE_CONFIG=$(printf '%q' "${SGLANG_KVSERVE_CONFIG:-}") \
            KVSERVE_PD_ENV_FILE=$(printf '%q' "${KVSERVE_PD_ENV_FILE:-}") \
            QWEN_KV_COMM_TRACE=$(printf '%q' "${QWEN_KV_COMM_TRACE:-}") \
            KVSERVE_PD_CARDS=$(printf '%q' "${KVSERVE_PD_CARDS:-}") \
            KVSERVE_PD_IB_DEVICE=$(printf '%q' "${KVSERVE_PD_IB_DEVICE:-}") \
            KVSERVE_PD_NUMA=$(printf '%q' "${KVSERVE_PD_NUMA:-}") \
            KVSERVE_PD_BOOTSTRAP_PORT=$(printf '%q' "${KVSERVE_PD_BOOTSTRAP_PORT:-40204}") \
            QWEN_PD_LC_PIPELINE=$(printf '%q' "${QWEN_PD_LC_PIPELINE:-}") \
            KVSERVE_LC_PIPELINE=$(printf '%q' "${KVSERVE_LC_PIPELINE:-}") \
            QWEN_BENCH_PIPELINE=$(printf '%q' "${QWEN_BENCH_PIPELINE:-}") \
            KVSERVE_ROOM_ALIGN=$(printf '%q' "${KVSERVE_ROOM_ALIGN:-}") \
            KVSERVE_ROOM_BASE=$(printf '%q' "${KVSERVE_ROOM_BASE:-}") \
            KVSERVE_AB_LENGTH=$(printf '%q' "${KVSERVE_AB_LENGTH:-}") \
            KVSERVE_AB_CONCURRENCY=$(printf '%q' "${KVSERVE_AB_CONCURRENCY:-}") \
            KVSERVE_AB_OUTPUT=$(printf '%q' "${KVSERVE_AB_OUTPUT:-}") \
            KVSERVE_AB_ROUNDS=$(printf '%q' "${KVSERVE_AB_ROUNDS:-}") \
            $forwarded \
            $extras \
     && cd $(printf '%q' "$ROOT") \
     && ./harness/pd/container.sh $(printf '%q ' "${cmd[@]}")"
}

ensure_ips() {
  if [[ -z "${KVSERVE_PD_PREFILL_IP:-}" ]]; then
    log "解析 Prefill ib0 @ $PREFILL_HOST ..."
    KVSERVE_PD_PREFILL_IP="$(resolve_ib_ip "$PREFILL_HOST")"
  fi
  if [[ -z "${KVSERVE_PD_DECODE_IP:-}" ]]; then
    log "解析 Decode ib0 @ $DECODE_HOST ..."
    KVSERVE_PD_DECODE_IP="$(resolve_ib_ip "$DECODE_HOST")"
  fi
  [[ -n "$KVSERVE_PD_PREFILL_IP" ]] || die "无法解析 Prefill IP"
  [[ -n "$KVSERVE_PD_DECODE_IP" ]] || die "无法解析 Decode IP"
  log "Prefill $PREFILL_HOST → $KVSERVE_PD_PREFILL_IP"
  log "Decode  $DECODE_HOST → $KVSERVE_PD_DECODE_IP"
}

cmd_up() {
  need_image
  ensure_ips

  # P/D 并行：两边同时 create+serve，再并行 wait（墙钟 ≈ max(Tp, Td)）
  local p_launch_log d_launch_log p_wait_log d_wait_log
  local p_launch_pid d_launch_pid p_wait_pid d_wait_pid
  local p_rc=0 d_rc=0
  p_launch_log="$(mktemp)"
  d_launch_log="$(mktemp)"
  p_wait_log="$(mktemp)"
  d_wait_log="$(mktemp)"

  log "=== Prefill + Decode: create + serve --bg（并行）==="
  (
    remote "$PREFILL_HOST" "KVSERVE_PD_HOST=$KVSERVE_PD_PREFILL_IP" -- create prefill
    remote "$PREFILL_HOST" "KVSERVE_PD_HOST=$KVSERVE_PD_PREFILL_IP" -- serve prefill --bg
  ) >"$p_launch_log" 2>&1 &
  p_launch_pid=$!

  (
    remote "$DECODE_HOST" "KVSERVE_PD_HOST=$KVSERVE_PD_DECODE_IP" -- create decode
    remote "$DECODE_HOST" "KVSERVE_PD_HOST=$KVSERVE_PD_DECODE_IP" -- serve decode --bg
  ) >"$d_launch_log" 2>&1 &
  d_launch_pid=$!

  wait "$p_launch_pid" || p_rc=$?
  wait "$d_launch_pid" || d_rc=$?
  cat "$p_launch_log" >&2 || true
  cat "$d_launch_log" >&2 || true
  rm -f "$p_launch_log" "$d_launch_log"
  if [[ $p_rc -ne 0 || $d_rc -ne 0 ]]; then
    die "launch failed: prefill_rc=$p_rc decode_rc=$d_rc"
  fi

  log "=== wait Prefill + Decode（并行，最多 ${WAIT_TIMEOUT}s）==="
  p_rc=0
  d_rc=0
  (
    remote "$PREFILL_HOST" "KVSERVE_PD_HOST=$KVSERVE_PD_PREFILL_IP" \
      -- wait prefill "${WAIT_TIMEOUT}"
  ) >"$p_wait_log" 2>&1 &
  p_wait_pid=$!

  (
    remote "$DECODE_HOST" "KVSERVE_PD_HOST=$KVSERVE_PD_DECODE_IP" \
      -- wait decode "${WAIT_TIMEOUT}"
  ) >"$d_wait_log" 2>&1 &
  d_wait_pid=$!

  wait "$p_wait_pid" || p_rc=$?
  wait "$d_wait_pid" || d_rc=$?
  cat "$p_wait_log" >&2 || true
  cat "$d_wait_log" >&2 || true
  rm -f "$p_wait_log" "$d_wait_log"
  if [[ $p_rc -ne 0 || $d_rc -ne 0 ]]; then
    die "wait failed: prefill_rc=$p_rc decode_rc=$d_rc（查 runs/qwen-*.log）"
  fi

  log "P/D ready"
}

cmd_bench() {
  ensure_ips
  need_image
  log "=== client mode=$MODE on Prefill node ==="
  remote "$PREFILL_HOST" \
    "KVSERVE_PD_PREFILL_IP=$KVSERVE_PD_PREFILL_IP" \
    "KVSERVE_PD_DECODE_IP=$KVSERVE_PD_DECODE_IP" \
    -- client prefill "$MODE"

  if [[ "$COLLECT" == 1 ]]; then
    log "=== collect / qualify ==="
    (
      cd "$ROOT"
      export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
      python3 -m harness.common.collect --work-dir "${KVSERVE_RUN_DIR:-$ROOT/runs}"
      python3 -m harness.common.qualify --work-dir "${KVSERVE_RUN_DIR:-$ROOT/runs}" \
        --arm "${KVSERVE_ARM:-lc}"
    )
  fi
}

cmd_down() {
  need_image
  log "=== kill Prefill ==="
  remote "$PREFILL_HOST" -- kill prefill || true
  log "=== kill Decode ==="
  remote "$DECODE_HOST" -- kill decode || true
  if [[ "$DO_RM" == 1 ]]; then
    log "=== rm containers ==="
    remote "$PREFILL_HOST" -- rm prefill || true
    remote "$DECODE_HOST" -- rm decode || true
  fi
}

cmd_status() {
  log "=== Prefill status @ $PREFILL_HOST ==="
  remote "$PREFILL_HOST" -- status || true
  log "=== Decode status @ $DECODE_HOST ==="
  remote "$DECODE_HOST" -- status || true
}

# --- argv -------------------------------------------------------------------
CMD="${1:-}"
[[ -n "$CMD" ]] || usage
shift || true

PREFILL_HOST="${KVSERVE_PD_PREFILL_HOST:-}"
DECODE_HOST="${KVSERVE_PD_DECODE_HOST:-}"
MODE=smoke
WAIT_TIMEOUT=900
COLLECT=1
DO_RM=0

# positional hosts: run_e2e.sh <cmd> [prefill_host] [decode_host] [--flags]
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --wait) WAIT_TIMEOUT="$2"; shift 2 ;;
    --no-collect) COLLECT=0; shift ;;
    --rm) DO_RM=1; shift ;;
    --prefill-ip) KVSERVE_PD_PREFILL_IP="$2"; shift 2 ;;
    --decode-ip) KVSERVE_PD_DECODE_IP="$2"; shift 2 ;;
    -h|--help) usage ;;
    -*)
      die "unknown flag: $1"
      ;;
    *)
      if [[ -z "$PREFILL_HOST" ]]; then
        PREFILL_HOST="$1"
      elif [[ -z "$DECODE_HOST" ]]; then
        DECODE_HOST="$1"
      else
        die "unexpected arg: $1"
      fi
      shift
      ;;
  esac
done

case "$CMD" in
  up|all|bench|down|status)
    [[ -n "$PREFILL_HOST" ]] || die "缺少 Prefill 主机（位置参数或 KVSERVE_PD_PREFILL_HOST）"
    [[ -n "$DECODE_HOST" ]] || die "缺少 Decode 主机（位置参数或 KVSERVE_PD_DECODE_HOST）"
    ;;
  *) usage ;;
esac

[[ -x "$CONTAINER" || -f "$CONTAINER" ]] || die "missing $CONTAINER"
chmod +x "$CONTAINER" 2>/dev/null || true

case "$CMD" in
  up)     cmd_up ;;
  bench)  cmd_bench ;;
  down)   cmd_down ;;
  status) cmd_status ;;
  all)    cmd_up; cmd_bench ;;
esac

log "done ($CMD)"
