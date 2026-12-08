#!/usr/bin/env bash
# Evaluate the models of a suite yaml on its tasks (both scenarios; see configs/*.yaml).
#
#   bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/api_models.yaml            # foreground
#   bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/local_models.yaml --detach # background, log printed
#   bash examples/eval_zero_shot/suite/run_suite.sh CONFIG --plan                                    # show what would run
#   bash examples/eval_zero_shot/suite/run_suite.sh CONFIG --limit 20 --models google/gemini-3.8-flash --tasks ai2thor_ivp
#
# Everything else is python -m view_agent.eval.suite (view_agent/eval/suite.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && source "$REPO_ROOT/.env"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO_ROOT}"

CONFIG="${1:?usage: run_suite.sh <suite.yaml> [--detach] [suite options]}"; shift
DETACH=0; ARGS=()
for a in "$@"; do case "$a" in --detach) DETACH=1 ;; *) ARGS+=("$a") ;; esac; done

if [ "$DETACH" = 1 ]; then
    LOG="$VIEWAGENT_ROOT/exps/eval/_suites/$(basename "$CONFIG" .yaml).$(date +%Y%m%d_%H%M%S).log"
    mkdir -p "$(dirname "$LOG")"
    setsid nohup python -m view_agent.eval.suite "$CONFIG" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
    echo "suite running in background (pid $!); log: $LOG"
else
    exec python -m view_agent.eval.suite "$CONFIG" "${ARGS[@]}"
fi
