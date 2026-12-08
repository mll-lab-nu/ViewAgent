#!/usr/bin/env bash
# Download everything one corpus needs (task data + service data).
#
#   bash scripts/download_all.sh scannet | ai2thor | habitat_gs
#
# Per-corpus scripts live under view_agent/envs/<corpus>/scripts/download_data.sh and take
# `client`, `service` or `all`; run them directly for a subset (e.g. only the task jsonl,
# which is all P2V / V2P need).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-${REPO_ROOT}}"
CORPUS="${1:?usage: download_all.sh <scannet|ai2thor|habitat_gs>}"
[ -d "${REPO_ROOT}/view_agent/envs/${CORPUS}" ] || { echo "unknown corpus: ${CORPUS}" >&2; exit 2; }
exec bash "${REPO_ROOT}/view_agent/envs/${CORPUS}/scripts/download_data.sh" all
