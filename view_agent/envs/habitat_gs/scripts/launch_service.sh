#!/usr/bin/env bash
# Start (and supervise) the Habitat-GS render service.
#
#   bash launch_service.sh [MAX_WORKERS] [GPU_IDS] [OMP_CAP] [PORT] [RESTART_INTERVAL]
#   bash launch_service.sh 136 0,1,2,3,4,5,6,7 1 8812 86400
#
# The corpus has 129 scenes and the pool is sticky by scene, so more than ~17 workers
# per GPU buys nothing. Footprint is 0.8-2.3 GiB per worker (tracks gaussian-cloud size).
#
# Data: HABITAT_GS_ROOT (default $VIEWAGENT_ROOT/data/gs_scenes).
# Interpreter: PY_BIN (default ~/miniconda3/envs/habitat-gs/bin/python; habitat-gs cannot
#       share an interpreter with habitat-sim 0.3.3, see install_env.sh).
#
# Then:  echo "http://<host>:8812" > $VIEWAGENT_ROOT/client_url_habitat_gs.txt
set -euo pipefail
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../_common/service/launch_service.sh"

MAX_WORKERS=${1:-136}
GPU_IDS=${2:-0,1,2,3,4,5,6,7}
OMP_CAP=${3:-1}
export PORT=${4:-8812}
RESTART_INTERVAL=${5:-86400}

export HABITAT_SIM_LOG=${HABITAT_SIM_LOG:-quiet}
export MAGNUM_LOG=${MAGNUM_LOG:-quiet}
export PY_BIN=${PY_BIN:-${HOME:-/root}/miniconda3/envs/habitat-gs/bin/python}
export SERVICE_MODULE=view_agent.envs.habitat_gs._common.service.service
SERVICE_ARGS=(--gs_root="${HABITAT_GS_ROOT:-${VIEWAGENT_ROOT}/data/gs_scenes}"
              --max_workers="$MAX_WORKERS" --port="$PORT" --gpu_ids="$GPU_IDS" --forced_render_size=None)
export SERVICE_ARGS
set_thread_env "$MAX_WORKERS" "$OMP_CAP"
supervise "$RESTART_INTERVAL"
