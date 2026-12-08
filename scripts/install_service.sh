#!/usr/bin/env bash
# Install ViewAgent on a render-service host (no training stack).
#
#   bash scripts/install_service.sh scannet      # habitat-sim (the default backend)
#   bash scripts/install_service.sh ai2thor
#   bash scripts/install_service.sh habitat_gs   # builds habitat-gs; see its install_env.sh
#
# Thin dispatcher: each corpus owns its environment recipe under
# view_agent/envs/<corpus>/scripts/install_env.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-${REPO_ROOT}}"
CORPUS="${1:?usage: install_service.sh <scannet|ai2thor|habitat_gs> [args...]}"
shift
[ -d "${REPO_ROOT}/view_agent/envs/${CORPUS}" ] || { echo "unknown corpus: ${CORPUS}" >&2; exit 2; }
if [ ! -f "${REPO_ROOT}/.env" ]; then
    sed "s#^export VIEWAGENT_ROOT=.*#export VIEWAGENT_ROOT=${VIEWAGENT_ROOT}#" "${REPO_ROOT}/.env.example" > "${REPO_ROOT}/.env"
    echo "wrote ${REPO_ROOT}/.env from .env.example -- fill in the API keys there"
fi
exec bash "${REPO_ROOT}/view_agent/envs/${CORPUS}/scripts/install_env.sh" "$@"
