#!/usr/bin/env bash
# Python environment for the AI2-THOR render service.
#
# Installs `view_agent[service,ai2thor]` into the CURRENT Python. AI2-THOR's CloudRendering
# build needs Vulkan on the host:
#   apt-get install -y libvulkan1 vulkan-tools
# and an NVIDIA driver with Vulkan support. Scene assets are fetched on first use; run
# `download_data.sh service` once to warm them up.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
PY="${PY:-python}"

"$PY" -m pip install -e "$REPO_ROOT[service,ai2thor]"

"$PY" - <<'PY'
import importlib, sys
for m in ["view_agent.envs", "ai2thor", "fastapi", "uvicorn", "httpx", "fire", "cv2"]:
    try:
        mod = importlib.import_module(m); print(f"  OK   {m:<18} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  FAIL {m:<18} {type(e).__name__}: {e}"); sys.exit(1)
PY
