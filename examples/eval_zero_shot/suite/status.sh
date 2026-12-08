#!/usr/bin/env bash
# Progress of one model's jobs (started by run_suite.sh / eval_model.sh):  bash examples/eval_zero_shot/suite/status.sh <EVAL_TAG>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && source "$REPO_ROOT/.env"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO_ROOT}"
TAG="${1:?usage: status.sh <EVAL_TAG>}"; RUN_DIR="$VIEWAGENT_ROOT/exps/eval/$TAG"; LOG_DIR="$RUN_DIR/_logs"
for log in "$LOG_DIR"/*.log; do
    j="$(basename "$log" .log)"; pid=$(awk -v j="$j" '$1==j{p=$2} END{print p}' "$LOG_DIR/pids" 2>/dev/null)
    [ -n "$pid" ] || continue   # sglang.log and other non-job logs
    state="done"; kill -0 "${pid:-0}" 2>/dev/null && state="running"
    echo "$j [$state]: finished $(grep -c "Job finish" "$log") / $(grep -o "pending jobs: [0-9]*" "$log" | head -1 | cut -d' ' -f3)  empty=$(grep -c "empty_generation" "$log")  errors=$(grep -c "Job error" "$log")"
done
"${PY:-python}" -m view_agent.eval.summarize "$RUN_DIR"
