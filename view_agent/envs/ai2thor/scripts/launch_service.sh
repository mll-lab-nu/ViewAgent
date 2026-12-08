#!/usr/bin/env bash
# Start (and supervise) the AI2-THOR render service.
#
#   bash launch_service.sh [MAX_WORKERS] [GPU_IDS] [OMP_CAP] [PORT] [RESTART_INTERVAL]
#   bash launch_service.sh 48 0,1,2,3 1 8765 86400
#
# Only IVP needs this service; P2V and V2P read pre-rendered images from the jsonl.
# Each worker owns one AI2-THOR CloudRendering controller pinned to a GPU (the handler
# passes gpu_device=N explicitly; do NOT mask CUDA_VISIBLE_DEVICES here, that would
# renumber Unity's GPUs and desync them from GPU_IDS).
#
# Interpreter: PY_BIN (default python) from an env with `ai2thor` installed (install_env.sh).
# Then:  echo "http://<host>:8765" > $VIEWAGENT_ROOT/client_url_ai2thor.txt
set -euo pipefail
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../_common/service/launch_service.sh"

MAX_WORKERS=${1:-24}
GPU_IDS=${2:-0}
OMP_CAP=${3:-4}
export PORT=${4:-8765}
RESTART_INTERVAL=${5:-86400}
export UNIFIED_RENDER_TIMEOUT=${UNIFIED_RENDER_TIMEOUT:-60.0}

export PY_BIN=${PY_BIN:-python}
export SERVICE_MODULE=view_agent.envs.ai2thor._common.service.service
SERVICE_ARGS=(--max_workers="$MAX_WORKERS" --port="$PORT" --gpu_ids="$GPU_IDS"
              --platform=CloudRendering --agentMode=default --width=512 --height=512 --fieldOfView=90.0)
export SERVICE_ARGS
set_thread_env "$MAX_WORKERS" "$OMP_CAP"
supervise "$RESTART_INTERVAL"
