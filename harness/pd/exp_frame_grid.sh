#!/usr/bin/env bash
# 帧边界网格：frame × length → pass / VMFault / fail。
# 每个 cell 只跑 1 预热 + 1 波（判可用性），服务崩了会自动重启再跑下一格。
# 用法：./harness/pd/exp_frame_grid.sh a14r4n13 f14r1n16
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT" || exit 9
P="${1:-a14r4n13}"; D="${2:-f14r1n16}"
FRAMES="${FRAMES:-16,49,98,128}"
LENGTHS="${LENGTHS:-32768,49152,65536}"
OUT="${OUT:-$ROOT/runs/p09-grid}"
mkdir -p "$OUT"
TSV="$OUT/grid.tsv"; : > "$TSV"; printf 'frame\tlength\tresult\tnote\n' >> "$TSV"

log() { printf '[grid] %s %s\n' "$(date +%T)" "$*" >&2; }
record() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$TSV"; }

sched_ready() {
  ssh -o BatchMode=yes "$P" 'docker exec kvserve-qwen-prefill bash -lc "ps -eo cmd | grep -c \"[s]glang::scheduler\""' 2>/dev/null | tail -1 | grep -qx 8
}

ensure_up() {
  sched_ready && return 0
  log "服务不在，重启（P=$P D=$D）"
  ./harness/pd/run_e2e.sh down "$P" "$D" --rm >>"$1/updown.log" 2>&1
  ./harness/pd/run_e2e.sh up "$P" "$D" >>"$1/updown.log" 2>&1
  sched_ready
}

for F in ${FRAMES//,/ }; do
  set -a; source runs/ab-lc-16c.env; set +a
  export KVSERVE_PD_ENV_FILE="$ROOT/runs/ab-lc-16c.env" KVSERVE_RUN_DIR="$OUT/f$F"
  export QWEN_BENCH_FRAME_MIB="$F"
  mkdir -p "$OUT/f$F"
  log "=== frame=$F ==="
  # 每换 frame 必须重建（frame 在 MooncakeLC 初始化时读取）
  ./harness/pd/run_e2e.sh down "$P" "$D" --rm >>"$OUT/f$F/updown.log" 2>&1
  if ! ./harness/pd/run_e2e.sh up "$P" "$D" >>"$OUT/f$F/updown.log" 2>&1; then
    for L in ${LENGTHS//,/ }; do record "$F" "$L" "UP_FAIL" "见 $OUT/f$F/updown.log"; done
    continue
  fi
  for L in ${LENGTHS//,/ }; do
    dir="$OUT/f$F/l$L"; mkdir -p "$dir"
    log "cell frame=$F len=$L"
    ensure_up "$OUT/f$F" || { record "$F" "$L" "UP_FAIL" "重启失败"; continue; }
    before=$(grep -c "VMFault" "$OUT/f$F/qwen-prefill.log" 2>/dev/null || true)
    KVSERVE_RUN_DIR="$dir" QWEN_TUNE_LENGTHS="$L" KVSERVE_PD_ROUNDS=1 \
      KVSERVE_PD_WARMUP_ROUNDS=1 KVSERVE_PD_OUTPUT=4 QWEN_BENCH_PROFILE=mixhq-qsa-frame48 \
      ./harness/pd/run_e2e.sh bench "$P" "$D" --mode coalesced >>"$dir/bench.log" 2>&1
    after=$(grep -c "VMFault" "$OUT/f$F/qwen-prefill.log" 2>/dev/null || true)
    ok=$(grep -c '"event": "summary".*"warmup": false' "$dir/qwen-client-coalesced.jsonl" 2>/dev/null || true)
    if [[ "${after:-0}" -gt "${before:-0}" ]]; then
      record "$F" "$L" "VMFault" "prefill"
    elif [[ "${ok:-0}" -ge 1 ]]; then
      record "$F" "$L" "pass" ""
    else
      record "$F" "$L" "fail" "无正式 summary"
    fi
  done
done
log "完成，结果：$TSV"
cat "$TSV" >&2
