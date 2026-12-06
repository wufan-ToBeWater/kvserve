#!/usr/bin/env bash
# C40 稳定性二分：每个变体独立 RUN_DIR（容器 mount 跟着变，日志不互相截断）。
# 用法：./harness/pd/exp_c40_bisect.sh a14r4n13 f14r1n16 <name> [VAR=VAL ...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT" || exit 9
P="$1"; D="$2"; NAME="$3"; shift 3
export KVSERVE_RUN_DIR="$ROOT/runs/c40-bisect/$NAME"
mkdir -p "$KVSERVE_RUN_DIR"
set -a; source runs/ab-lc-16c.env; set +a
for kv in "$@"; do export "$kv"; done
./harness/pd/run_e2e.sh down "$P" "$D" --rm > "$KVSERVE_RUN_DIR/updown.log" 2>&1
if ! ./harness/pd/run_e2e.sh up "$P" "$D" >> "$KVSERVE_RUN_DIR/updown.log" 2>&1; then
  echo "$NAME UP_FAIL"; exit 1
fi
KVSERVE_RUN_DIR="$KVSERVE_RUN_DIR" QWEN_TUNE_LENGTHS=32768 KVSERVE_PD_CONCURRENCY=40 \
  KVSERVE_PD_ROUNDS=4 KVSERVE_PD_WARMUP_ROUNDS=2 KVSERVE_PD_OUTPUT=4 \
  QWEN_BENCH_PROFILE=mixhq-qsa-frame48 ./harness/pd/run_e2e.sh bench "$P" "$D" --mode coalesced \
  > "$KVSERVE_RUN_DIR/bench.log" 2>&1
cp -f "$KVSERVE_RUN_DIR/qwen-prefill.log" "$KVSERVE_RUN_DIR/prefill.keep.log" 2>/dev/null
cp -f "$KVSERVE_RUN_DIR/qwen-decode.log" "$KVSERVE_RUN_DIR/decode.keep.log" 2>/dev/null
faults=$(grep -c "VMFault" "$KVSERVE_RUN_DIR/prefill.keep.log" 2>/dev/null || true)
summ=$(grep -c '"event": "summary"' "$KVSERVE_RUN_DIR/qwen-client-coalesced.jsonl" 2>/dev/null || true)
formal=$(grep -c '"summary".*"warmup": false' "$KVSERVE_RUN_DIR/qwen-client-coalesced.jsonl" 2>/dev/null || true)
res="PASS"; [[ "${faults:-0}" -gt 0 ]] && res="VMFault"; [[ "${formal:-0}" -lt 4 ]] && res="${res}_only${formal}waves"
printf '%s\tfaults=%s\tsummaries=%s\tformal=%s\t%s\n' "$NAME" "${faults:-0}" "${summ:-0}" "${formal:-0}" "$res" | tee -a "$ROOT/runs/c40-bisect/results.tsv"
