#!/usr/bin/env bash
# Start the ScanNet render service on 3DGS reconstructions (gsplat) instead of the mesh.
#
#   bash launch_service_gsplat.sh [MAX_WORKERS] [GPU_IDS] [OMP_CAP] [PORT] [RESTART_INTERVAL]
#   bash launch_service_gsplat.sh 8 0 1 8768 86400
#
# Same protocol, scenes and camera convention as launch_service.sh; only the renderer
# differs, so it answers the IVP env exactly as the mesh service does. Each worker holds
# one scene's gaussians (~250 MB) plus a CUDA context (~0.5 GB), so size MAX_WORKERS by
# GPU memory rather than by scene count -- workers reload a scene when they switch.
#
# Data: SCANNET_GS_ROOT (default $VIEWAGENT_ROOT/data/scannet_3dgs_mcmc), the SceneSplat-7K
# ScanNet checkpoints (<scene>/ckpts/point_cloud_30000.ply).
# Camera / background (opt-in, read by the workers): SCANNET_GS_CAMERA_MODEL=habitat draws the
# camera the mesh service draws for the same K (default pinhole: K as given);
# SCANNET_GS_BACKGROUND=r,g,b in [0, 1] behind the gaussians (default black, gsplat's default and
# the background of the paper's released 3DGS test images; 1,1,1 is the mesh's white empty space).
# Interpreter: GSPLAT_PY, an env with torch + gsplat (view_agent/envs/habitat_gs/scripts/install_env.sh builds one);
# habitat-sim 0.3.3 cannot share an interpreter with it.
#
# Then point the envs at it:  echo "http://<host>:8768" > $VIEWAGENT_ROOT/client_url_scannet_gs.txt
set -euo pipefail
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../_common/service/launch_service.sh"

MAX_WORKERS=${1:-8}
GPU_IDS=${2:-0}
OMP_CAP=${3:-1}
export PORT=${4:-8768}
RESTART_INTERVAL=${5:-10800}

SCANNET_GS_ROOT=${SCANNET_GS_ROOT:-${VIEWAGENT_ROOT}/data/scannet_3dgs_mcmc}
GSPLAT_PY=${GSPLAT_PY:-${VIEWAGENT_ROOT}/../conda_envs/habitat-gs/bin/python}
if [ ! -x "$GSPLAT_PY" ]; then
    # Fail loudly: an interpreter without gsplat would bind the port, look healthy, and
    # only fail once a scene is requested (the renderer is imported lazily).
    echo "FATAL: no gsplat interpreter at $GSPLAT_PY (set GSPLAT_PY)" >&2
    exit 1
fi
export PY_BIN="$GSPLAT_PY"
export SERVICE_MODULE=view_agent.envs.scannet._common.service.service
SERVICE_ARGS=(--scannet_root="$SCANNET_GS_ROOT" --backend=gsplat
              --max_workers="$MAX_WORKERS" --port="$PORT" --gpu_ids="$GPU_IDS" --forced_render_size=None)
export SERVICE_ARGS
set_thread_env "$MAX_WORKERS" "$OMP_CAP"
supervise "$RESTART_INTERVAL"
