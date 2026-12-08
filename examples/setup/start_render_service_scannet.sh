#!/usr/bin/env bash
# ScanNet render service for the whole 8 x 80 GB box: one instance, 80 habitat workers (10 per GPU, one scene
# each, ~10 GB per card), admission sized for 512 concurrent RL episodes. Restart only between runs.
#   bash examples/setup/start_render_service_scannet.sh         # (re)start; prints the balancer health (run from the repo root)
#   bash start_render_service_scannet.sh stop
set -euo pipefail
[ -d VAGEN ] && [ -d view_agent ] || { echo "run from the repo root" >&2; exit 1; }
R=$PWD; [ -f .env ] && { set -a; . ./.env; set +a; }
export VIEWAGENT_ROOT=$R SCANNET_ROOT=${SCANNET_ROOT:-$R/data/viewagent_scannet/scans}
: "${HABITAT_PY:?set HABITAT_PY in .env to the habitat env interpreter (scripts/install_service.sh scannet creates it)}"
export UNIFIED_MAX_INFLIGHT=${UNIFIED_MAX_INFLIGHT:-2048} UNIFIED_ADMIT_TIMEOUT=${UNIFIED_ADMIT_TIMEOUT:-60} UNIFIED_RENDER_TIMEOUT=${UNIFIED_RENDER_TIMEOUT:-180}
PY=${VIEWAGENT_PY:-python}
$PY -m view_agent.eval.services stop --corpora scannet 2>&1 | tail -1 || true
[ "${1:-}" = stop ] && exit 0
sleep 3
$PY -m view_agent.eval.services start --gpus "${GPUS:-0,1,2,3,4,5,6,7}" --corpora scannet --workers "scannet=${WORKERS:-80}" \
    --replicas scannet=1 --no-reuse --proxy-ports scannet=10100 2>&1 | tail -3
curl -s -m 10 http://127.0.0.1:10100/health; echo
