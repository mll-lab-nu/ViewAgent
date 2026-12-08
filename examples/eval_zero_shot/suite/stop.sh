#!/usr/bin/env bash
# Stop every job of one model tag (not the suite itself or the SGLang server):  bash examples/eval_zero_shot/suite/stop.sh <tag>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && source "$REPO_ROOT/.env"
TAG="${1:?usage: stop.sh <EVAL_TAG>}"; PIDS="${VIEWAGENT_ROOT:-$REPO_ROOT}/exps/eval/$TAG/_logs/pids"
[ -f "$PIDS" ] || { echo "no pid file at $PIDS"; exit 0; }
awk '{print $2}' "$PIDS" | xargs -r kill 2>/dev/null || true
echo "stopped $(wc -l < "$PIDS") job(s) of $TAG; rerun the suite to resume"
