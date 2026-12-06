#!/usr/bin/env bash
# No-mount P/D worker launcher (docs/14). Replaces FILE_MAP / -v lc-overlay matrix.
# Usage:
#   ./harness/pd/launch_worker.sh --print-env
#   ./harness/pd/launch_worker.sh --arm lc -- python -c 'import sglang; ...'
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
exec python3 "$ROOT/harness/pd/launch.py" "$@"
