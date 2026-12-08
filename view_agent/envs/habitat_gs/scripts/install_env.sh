#!/usr/bin/env bash
# Python environment for the Habitat-GS render service.
#
# Habitat-GS is a fork of Habitat-Sim with a Gaussian-Splatting render backbone
# (https://github.com/zju3dv/habitat-gs). It is vendored as the git submodule
# view_agent/envs/habitat_gs/vendor/habitat-gs, has to be built from source, and cannot
# share an interpreter with habitat-sim 0.3.3, so it gets its own conda env into which it
# is installed editable (`pip install -e .`), together with view_agent[service].
# The same env also gets torch 2.11.0 (CUDA 12.8) and gsplat 1.5.3, the renderer of the
# released Habitat-GS views (render service backend `habitat_gs_splat`, and the dataset's
# render/render_images.py); the paper's views were rendered with exactly these versions.
#
#   bash install_env.sh                    # env name: habitat-gs (HABITAT_GS_ENV overrides)
#
# The env serves as both HABITAT_GS_PY and GSPLAT_PY (.env.example).
#
# Build prerequisites (Ubuntu):
#   apt-get install -y --no-install-recommends libjpeg-dev libglm-dev libgl1-mesa-glx \
#       libegl1-mesa-dev mesa-utils xorg-dev freeglut3-dev
# Without root, glm comes from conda instead (handled below) and the rest is usually already
# on a machine that runs habitat-sim. nvcc is NOT optional: the gaussian rasterizer is CUDA,
# and CMake fails with "Failed to detect a default CUDA architecture" if nvcc is off PATH.
#
# WARNING: a build that succeeds can still render every gaussian frame black on some hosts --
# the scene loads, the CUDA rasterizer initialises, cudaGraphicsGLRegisterImage succeeds, and
# nothing is written to the texture, with no error anywhere. Render one frame and check it is
# not black before trusting a run; the `habitat_gs_splat` service backend rasterizes the same
# corpus with gsplat (agrees with this renderer to corr 0.994-0.998) when it is.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
ENV_NAME="${HABITAT_GS_ENV:-habitat-gs}"
SRC="$HERE/../vendor/habitat-gs"

# The submodule (and habitat-gs's own deps submodules) may not be checked out yet.
if [ ! -f "$SRC/setup.py" ]; then
    git -C "$REPO_ROOT" submodule update --init "view_agent/envs/habitat_gs/vendor/habitat-gs"
fi
git -C "$SRC" submodule update --init --recursive

# glm lives on conda-forge, not on the default channels.
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" -c conda-forge python=3.12 cmake=3.31 glm
fi
ENV_PREFIX="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.prefix)')"
# nvcc has to be on PATH for the CUDA language check, and it does not look inside the conda
# env on its own, so hand it glm's headers explicitly.
if ! command -v nvcc >/dev/null 2>&1; then
    CUDA_BIN="$(ls -d /usr/local/cuda*/bin 2>/dev/null | sort -r | head -1 || true)"
    [ -n "$CUDA_BIN" ] || { echo "FATAL: nvcc not found; set PATH to a CUDA toolkit" >&2; exit 1; }
    export PATH="$CUDA_BIN:$PATH" CUDACXX="$CUDA_BIN/nvcc" CUDA_HOME="${CUDA_BIN%/bin}"
fi
export CUDAFLAGS="${CUDAFLAGS:-} -I$ENV_PREFIX/include"
export CXXFLAGS="${CXXFLAGS:-} -I$ENV_PREFIX/include"
# chumpy (an avatar dependency) does not build on Python 3.12 and the render service does
# not need it; the build backend (scikit-build-core) is not in requirements.txt.
grep -iv "chumpy" "$SRC/requirements.txt" > /tmp/habitat_gs_requirements.txt
conda run -n "$ENV_NAME" python -m pip install -r /tmp/habitat_gs_requirements.txt \
    scikit-build-core pybind11 ninja setuptools wheel
# Headless build, CUDA on: the service renders on explicit GPUs with no display attached.
# Editable, so the env points at the vendored tree; the build dir lands under vendor/.
( cd "$SRC" && HABITAT_BUILD_GUI_VIEWERS=OFF HABITAT_WITH_CUDA=ON \
    CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}" \
    conda run -n "$ENV_NAME" python -m pip install -e . --no-build-isolation )
conda run -n "$ENV_NAME" python -m pip install -e "$REPO_ROOT[service]"
# gsplat compiles its CUDA kernels against the installed torch (hence --no-build-isolation);
# the toolkit on PATH must be CUDA 12.8 or newer for torch's cu128 build.
conda run -n "$ENV_NAME" python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
conda run -n "$ENV_NAME" python -m pip install --no-build-isolation gsplat==1.5.3

conda run -n "$ENV_NAME" python - <<'PY'
import importlib, sys
for m in ["view_agent.envs", "habitat_sim", "torch", "gsplat", "fastapi", "uvicorn", "httpx", "fire"]:
    try:
        mod = importlib.import_module(m); print(f"  OK   {m:<18} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  FAIL {m:<18} {type(e).__name__}: {e}"); sys.exit(1)
PY
echo "habitat_gs interpreter: $(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
echo "put it in .env:  export HABITAT_GS_PY=<that path> GSPLAT_PY=<that path>"
