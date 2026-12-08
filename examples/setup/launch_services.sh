#!/usr/bin/env bash
# Bring up the render services IVP needs and write the client_url*.txt files.
#
#   bash examples/setup/launch_services.sh 0,1,2,3,4,5,6,7 [scannet ai2thor habitat_gs]
#   REPLICAS=local bash examples/setup/launch_services.sh 0,1,2,3,4,5,6,7      # preset api (default) | local | scannet=3,...
#   python -m view_agent.eval.services plan --gpus 0,1,2,3,4,5,6,7 --replicas api   # placement only
#
# Per instance one worker per distinct test scene (ScanNet 29, AI2-THOR 18, Habitat-GS 16);
# REPLICAS instances per service, spread over the GPUs, URLs joined with ';' in client_url*.txt.
# Interpreters from .env (HABITAT_PY, AI2THOR_PY, HABITAT_GS_PY). run_suite.sh does this by
# itself; use this when the services live on a different box than the eval.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && source "$REPO_ROOT/.env"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO_ROOT}"
GPUS="${1:-0}"; shift || true
exec python -m view_agent.eval.services start --gpus "$GPUS" --replicas "${REPLICAS:-api}" ${WORKERS:+--workers "$WORKERS"} --corpora "$@"
