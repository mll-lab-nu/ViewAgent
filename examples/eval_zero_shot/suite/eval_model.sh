#!/usr/bin/env bash
# One API model on the nine tasks (or a subset): the api_models suite with the model list replaced.
#
#   bash examples/eval_zero_shot/suite/eval_model.sh google/gemini-3.8-flash                 # all nine tasks
#   bash examples/eval_zero_shot/suite/eval_model.sh openai/gpt-5.4 scannet ai2thor_ivp      # subset
#   bash examples/eval_zero_shot/suite/eval_model.sh <model> --overrides "default_chat_config.extra_body=null"
#
# Blocks until done (run it under tmux/nohup or add --detach); status.sh / stop.sh take the
# tag (model id with / and : -> _). Render services are started as api_models.yaml says.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:?usage: eval_model.sh <model> [corpus|task ...] [--detach]}"; shift
TASKS=(); FLAGS=()
for a in "$@"; do   # tasks come first; from the first --flag on, everything goes to the suite
    if [ ${#FLAGS[@]} -eq 0 ] && [[ "$a" != --* ]]; then TASKS+=("$a"); else FLAGS+=("$a"); fi
done
ARGS=(--models "$MODEL")
[ ${#TASKS[@]} -gt 0 ] && ARGS+=(--tasks "${TASKS[@]}")
exec bash "$HERE/run_suite.sh" "$HERE/configs/api_models.yaml" "${ARGS[@]}" "${FLAGS[@]}"
