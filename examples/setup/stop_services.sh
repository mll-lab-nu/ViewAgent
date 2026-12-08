#!/usr/bin/env bash
# Stop the render services (supervisor + all workers):  bash examples/setup/stop_services.sh [corpus...]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && source "$REPO_ROOT/.env"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO_ROOT}"
exec python -m view_agent.eval.services stop --corpora "$@"
