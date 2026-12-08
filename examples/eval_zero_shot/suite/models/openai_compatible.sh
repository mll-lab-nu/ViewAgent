#!/usr/bin/env bash
# Any OpenAI-compatible endpoint you run yourself -- an SGLang or vLLM server already up --
# through VAGEN main's single backend (OpenRouter's request format, which both servers speak):
#
#   OPENAI_BASE_URL=http://127.0.0.1:8000/v1 bash examples/eval_zero_shot/suite/models/openai_compatible.sh <served model name> [tasks...] [--detach]
#
#   e.g. vllm serve models/VGD-Qwen2.5-VL-7B-ScanNet --served-model-name vgd-scannet --port 8000 --max-model-len 32768
#        python -m sglang.launch_server --model-path ... --served-model-name vgd-scannet --port 8000 --context-length 32768
#
# Drops the OpenRouter-only request fields (reasoning, usage) that such servers reject, and caps
# a reply at MAX_TOKENS (default 8192) so prompt + reply fit the server's context window (the API
# default, 32768, equals it and every request would be refused). For checkpoints that still need
# serving, use configs/local_models.yaml (it starts SGLang).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:?usage: OPENAI_BASE_URL=... openai_compatible.sh <model> [tasks...] [--detach]}"; shift
: "${OPENAI_BASE_URL:?set OPENAI_BASE_URL to the server, e.g. http://127.0.0.1:8000/v1}"
TASKS=(); FLAGS=()
for a in "$@"; do
    if [ ${#FLAGS[@]} -eq 0 ] && [[ "$a" != --* ]]; then TASKS+=("$a"); else FLAGS+=("$a"); fi
done
ARGS=(--models "$MODEL")
[ ${#TASKS[@]} -gt 0 ] && ARGS+=(--tasks "${TASKS[@]}")
exec bash "$HERE/../run_suite.sh" "$HERE/../configs/api_models.yaml" "${ARGS[@]}" \
    --overrides "backends.openrouter.base_url=$OPENAI_BASE_URL" \
                "backends.openrouter.api_key=${OPENAI_API_KEY:-EMPTY}" \
                "default_chat_config.extra_body=null" \
                "default_chat_config.max_tokens=${MAX_TOKENS:-8192}" \
    "${FLAGS[@]}"
