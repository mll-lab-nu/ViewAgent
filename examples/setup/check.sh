#!/usr/bin/env bash
# Checks before any training or evaluation run:
#   1. the training / evaluation stack (requirements/README.md): python -m view_agent.utils.stack_check
#   2. with RENDER=1: the ScanNet render service named in client_url.txt re-renders 12 stored views pixel-for-pixel
#      (check_render_service.sh; /health alone only proves the process answers)
#   bash examples/setup/check.sh            STACK_CHECK_STRICT=1 ... makes a stack mismatch an error
#   RENDER=1 bash examples/setup/check.sh
# VAGEN_PY: the python of the training stack (default python3).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
[ -f .env ] && { set -a; . ./.env; set +a; }
PS_ARGS=(); [ "${STACK_CHECK_STRICT:-0}" = 1 ] && PS_ARGS=(--strict)
PYTHONPATH="$REPO:$REPO/VAGEN/verl:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}" "${VAGEN_PY:-python3}" -m view_agent.utils.stack_check "${PS_ARGS[@]}"
if [ "${RENDER:-0}" = 1 ]; then VIEWAGENT_PY=${VAGEN_PY:-python3} bash "$REPO/examples/setup/check_render_service.sh"; fi
