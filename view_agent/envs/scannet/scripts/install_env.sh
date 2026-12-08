#!/usr/bin/env bash
# Python environment for the ScanNet render service: a `habitat` conda env with
# Habitat-Sim (headless) plus this package's service extras.
#
#   bash install_env.sh                 # creates conda env `habitat` (HABITAT_ENV to rename)
#
# Habitat-Sim is installed from conda-forge/aihabitat for Python 3.9, so it lives in its
# own env rather than the training one; launch_service.sh runs the service with it.
# Headless EGL rendering needs the NVIDIA graphics libraries in the container; if
# `eglInitialize failed` shows up, see README.md "Troubleshooting".
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
HABITAT_ENV="${HABITAT_ENV:-habitat}"

if ! conda env list | awk '{print $1}' | grep -qx "$HABITAT_ENV"; then
    conda create -y -n "$HABITAT_ENV" python=3.9
    conda install -y -n "$HABITAT_ENV" habitat-sim headless -c conda-forge -c aihabitat
fi
# habitat-sim 0.3.3 is compiled against numpy 1.x and pins pillow 10.4.0; pip would
# otherwise "upgrade" both while resolving our extras and break `import habitat_sim`.
conda run -n "$HABITAT_ENV" python -m pip install -e "$REPO_ROOT[service]" "numpy==1.26.4" "pillow==10.4.0" "opencv-python-headless<4.11"

conda run -n "$HABITAT_ENV" python - <<'PY'
import importlib, sys
for m in ["view_agent.envs", "habitat_sim", "fastapi", "uvicorn", "httpx", "fire"]:
    try:
        mod = importlib.import_module(m); print(f"  OK   {m:<18} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  FAIL {m:<18} {type(e).__name__}: {e}"); sys.exit(1)
PY
echo "habitat interpreter: $(conda run -n "$HABITAT_ENV" python -c 'import sys; print(sys.executable)')"
echo "export HABITAT_PY=<that path> before launch_service.sh if it is not ~/miniconda3/envs/habitat/bin/python"
