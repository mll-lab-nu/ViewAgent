#!/usr/bin/env bash
# Gemini 3.8 Flash via OpenRouter on all nine tasks -- the run reported in the README.
#   bash examples/eval_zero_shot/suite/models/gemini_3_8_flash.sh [--detach] [--limit N]
# Settings that matter: 256px images, max_tokens 8192 (view_agent/eval/configs/suite/_base.yaml) and
# reasoning.effort low (default "medium" spends up to 8k thinking tokens a turn; a
# reasoning.max_tokens budget is not honoured on OpenRouter) -- see configs/api_models.yaml.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/../run_suite.sh" "$HERE/../configs/api_models.yaml" --models google/gemini-3.8-flash \
    --overrides default_chat_config.extra_body.reasoning.effort=low "$@"
