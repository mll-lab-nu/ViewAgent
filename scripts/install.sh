#!/usr/bin/env bash
# Install ViewAgent for evaluation / training into the CURRENT conda env.
#
#   conda create -n viewagent python=3.12 -y && conda activate viewagent
#   bash scripts/install.sh
#
# What this does, all inside the active env (no PYTHONPATH anywhere):
#   1. initialises the VAGEN submodule and installs it editable (the RL / evaluation
#      backend; the envs inherit its environment contract);
#   2. installs view_agent editable with the eval and dev extras;
#   3. initialises the LLaMA-Factory submodule for the SFT stages, which run it from source (launch_sft.py puts
#      LLaMA-Factory/src on PYTHONPATH; --no-sft skips it);
#   4. writes .env from .env.example (once) with VIEWAGENT_ROOT filled in.
# It does NOT install VAGEN's training stack (verl, sglang, torch): run VAGEN's own
# scripts/install.sh in this same env when you train. A render-service host wants
# scripts/install_service.sh instead.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-${REPO_ROOT}}"
PY="${PY:-python}"

if git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "${REPO_ROOT}" submodule update --init -- VAGEN
fi
[ -f "${REPO_ROOT}/VAGEN/vagen/envs/__init__.py" ] || { echo "VAGEN submodule missing: git submodule update --init VAGEN" >&2; exit 1; }

if [ ! -f "${REPO_ROOT}/.env" ]; then
    sed "s#^export VIEWAGENT_ROOT=.*#export VIEWAGENT_ROOT=${VIEWAGENT_ROOT}#" "${REPO_ROOT}/.env.example" > "${REPO_ROOT}/.env"
    echo "wrote ${REPO_ROOT}/.env from .env.example -- fill in the API keys there"
fi

# VAGEN's install_requires is light (gym, uvicorn, fire); the engines are extras.
"$PY" -m pip install -e "${REPO_ROOT}/VAGEN"
"$PY" -m pip install -e "${REPO_ROOT}[eval,dev]"
# LLaMA-Factory (submodule) for the SFT stages of the training examples (examples/scannet_*, ai2thor_main_method,
# habitat_gs_main_method); skipped with --no-sft. The pinned checkout has no setup.py: launch_sft.py runs it from source
# (its dependencies come with the training stack, requirements/); an older checkout with a setup.py is installed editable.
if [[ " $* " != *" --no-sft "* ]]; then
    git -C "${REPO_ROOT}" submodule update --init -- LLaMA-Factory 2>/dev/null || true
    [ -f "${REPO_ROOT}/LLaMA-Factory/setup.py" ] && "$PY" -m pip install -e "${REPO_ROOT}/LLaMA-Factory[torch,metrics]" deepspeed
fi
# What VAGEN's env / evaluation packages import that the above does not pull in.
"$PY" -m pip install -q pyyaml pydantic openai

echo
echo "Sanity check:"
"$PY" - <<'PY'
import importlib, sys
for m in ["vagen.envs", "view_agent.envs", "view_agent.envs.scannet.scannet_ivp.env"]:
    try:
        importlib.import_module(m); print(f"  OK   {m}")
    except Exception as e:
        print(f"  FAIL {m}: {type(e).__name__}: {e}"); sys.exit(1)
from view_agent.envs import all_env_paths
print(f"  {len(all_env_paths())} environments registered")
PY
echo "Done. Fill in the keys in ${REPO_ROOT}/.env; scripts source it automatically."
