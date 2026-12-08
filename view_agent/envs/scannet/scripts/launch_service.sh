#!/usr/bin/env bash
# Start (and supervise) the ScanNet render service (Habitat-Sim mesh renderer).
#
#   bash launch_service.sh [MAX_WORKERS] [GPU_IDS] [OMP_CAP] [PORT] [RESTART_INTERVAL]
#   bash launch_service.sh 192 0,1,2,3 1 8767 86400
#
#   MAX_WORKERS       worker processes; each caches ONE scene on its GPU, so
#                     scenes_per_gpu = MAX_WORKERS / len(GPU_IDS). ~48/GPU on a 96 GB card
#                     with 256 cores; ~32/GPU on a 24-48 GB card with 32 cores.
#   GPU_IDS           comma-separated physical GPU ids to spread workers over
#   OMP_CAP           max BLAS/OMP threads per worker (1 is right for many workers)
#   PORT              default 8767
#   RESTART_INTERVAL  seconds between planned restarts (default 3h)
#
# MAX_WORKERS_PER_SCENE  workers one scene may occupy (default 1). A worker is a
#                        process holding one loaded scene, so at 1 a scene renders
#                        serially. Raise it when scenes are few and workers many --
#                        a 29-scene test split on 29 workers renders ~4x faster at 4.
# WARM_SCENES            file with one scene id per line (or a comma list): loaded at
#                        startup in the background, one worker each, so training never
#                        pays a cold load (progress: GET /health -> "warm"). Make
#                        MAX_WORKERS >= the number of scenes, or they evict each other.
# WARM_SIZE              render size to build warmed scenes for (default 256)
# RENDER_LOADS_PER_GPU   concurrent scene loads per GPU across all workers (default 1;
#                        a load is ~2 s of GPU-heavy setup).
# GPU_IDS must list only GPUs that survive multi-process GL rendering: on one of our hosts
# GPUs 4,5,6 threw NVRM Xid 109 (CTX SWITCH TIMEOUT) once two processes rendered on them,
# and their workers hung or returned corrupted frames; test each GPU with two concurrent renderers first.
# Rendering is GPU-bound (vertex-bound: a 12M-face mesh costs ~16 ms per frame at any
# resolution <= 256 on an H200), so more workers per GPU add no throughput; size
# MAX_WORKERS by the number of scenes that must stay resident.
# Data: SCANNET_ROOT (default $VIEWAGENT_ROOT/data/viewagent_scannet/scans).
# Interpreter: HABITAT_PY, the `habitat` conda env from install_env.sh
#       (default ~/miniconda3/envs/habitat/bin/python).
#
# Then tell the envs where it is:  echo "http://<host>:8767" > $VIEWAGENT_ROOT/client_url.txt
set -euo pipefail
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Training runs hundreds of envs against one service: admit them all and let requests
# queue on their scene's worker instead of bouncing 503s after 2 s (the shared
# defaults are 256 / 2.0). Caller's values win.
export UNIFIED_MAX_INFLIGHT=${UNIFIED_MAX_INFLIGHT:-2048}
export UNIFIED_ADMIT_TIMEOUT=${UNIFIED_ADMIT_TIMEOUT:-60}
source "$HERE/../../_common/service/launch_service.sh"

MAX_WORKERS=${1:-32}
GPU_IDS=${2:-0}
OMP_CAP=${3:-1}
export PORT=${4:-8767}
RESTART_INTERVAL=${5:-10800}

SCANNET_ROOT=${SCANNET_ROOT:-${VIEWAGENT_ROOT}/data/viewagent_scannet/scans}
HABITAT_PY=${HABITAT_PY:-${HOME:-/root}/miniconda3/envs/habitat/bin/python}
if [ ! -x "$HABITAT_PY" ]; then
    # Fail loudly: a default interpreter without habitat_sim would bind the port, look
    # healthy, and return HTTP 200 with zero images (habitat_sim is imported lazily).
    echo "FATAL: no habitat interpreter at $HABITAT_PY (run install_env.sh, or set HABITAT_PY)" >&2
    exit 1
fi
export PY_BIN="$HABITAT_PY"
export HABITAT_SIM_LOG=${HABITAT_SIM_LOG:-quiet}
export MAGNUM_LOG=${MAGNUM_LOG:-quiet}
export SERVICE_MODULE=view_agent.envs.scannet._common.service.service
SERVICE_ARGS=(--scannet_root="$SCANNET_ROOT" --backend="${SCANNET_BACKEND:-habitat}"
              --max_workers="$MAX_WORKERS" --port="$PORT" --gpu_ids="$GPU_IDS" --forced_render_size=None
              --max_workers_per_scene="${MAX_WORKERS_PER_SCENE:-1}")
if [ -n "${WARM_SCENES:-}" ]; then
    SERVICE_ARGS+=(--warm_scenes="$WARM_SCENES" --warm_size="${WARM_SIZE:-256}")
fi
export SERVICE_ARGS
set_thread_env "$MAX_WORKERS" "$OMP_CAP"
supervise "$RESTART_INTERVAL"
