#!/usr/bin/env bash
# RL training stack (verl + SGLang + VAGEN's trainer) into the ACTIVE conda env, after scripts/install.sh. Idempotent:
# every step checks first and skips what is already there, so rerunning after a failure resumes.
#
#   conda activate viewagent && bash scripts/install.sh --no-sft && bash scripts/install_train_stack.sh
#
# What it adds on top of VAGEN/scripts/install.sh, each one a failure hit on a real box (docs/TRAINING_SETUP.md):
#   1. a CUDA 13.0 toolkit when the box has no nvcc (causal-conv1d builds from source; sglang's deep_gemm needs CUDA_HOME
#      at runtime) -- from conda into CUDA_PREFIX, with the include / lib64 layout torch's extension builder expects;
#   2. the packages the pinned locks miss (codetiming, cachetools 7.2.0, trl 0.9.6 --no-deps, pytest-asyncio for the tests);
#   3. flash-attn 2 as a LOCAL package: without it transformers fetches kernels-community/flash-attn2 from the Hub on every
#      model load, and that fetch's publisher-trust check fails offline (HF_HUB_OFFLINE=1) and with 429 when the HF token is
#      rate-limited (several workers load at once). No wheel exists past torch 2.9 -> FLASH_ATTN_WHEEL or a source build;
#   4. CUDA_HOME and LD_LIBRARY_PATH (torch's own nvidia/cu13/lib, for sglang's scheduler subprocess) appended to .env;
#   5. an import check that prints RLCHECK ok.
# Knobs: CUDA_PREFIX (default <repo parent>/cuda13), FLASH_ATTN=auto|skip, FLASH_ATTN_WHEEL=<path to a saved wheel>,
#        FA_ARCHS (default: the GPUs' compute capability, e.g. 90 for H100), MAX_JOBS (default: nproc / 2, <= 64).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=$(command -v python); SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
"$PY" -c "import sys; assert sys.version_info[:2] == (3, 12)" || { echo "activate the viewagent env (Python 3.12) first" >&2; exit 1; }
export TMPDIR=${TMPDIR:-$REPO_ROOT/../.tmp}; mkdir -p "$TMPDIR"          # /tmp is small or full on some boxes

say "1/5 CUDA toolkit (nvcc)"
if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then :
elif command -v nvcc >/dev/null; then CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
else
    CUDA_HOME=${CUDA_PREFIX:-$(cd "$REPO_ROOT/.." && pwd)/cuda13}
    [ -x "$CUDA_HOME/bin/nvcc" ] || conda create -y -q -p "$CUDA_HOME" -c nvidia/label/cuda-13.0.2 cuda-toolkit >/dev/null
    [ -e "$CUDA_HOME/lib64" ] || ln -s targets/x86_64-linux/lib "$CUDA_HOME/lib64"     # conda keeps libs under targets/
fi
export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
[ -d "$CUDA_HOME/targets/x86_64-linux/include" ] && export CPATH=$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH} \
    LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
echo "CUDA_HOME=$CUDA_HOME ($(nvcc --version | tail -1))"

say "2/5 VAGEN training stack (verl + SGLang, pinned locks)"
export MAX_JOBS=${MAX_JOBS:-$(( $(nproc) / 2 > 64 ? 64 : $(nproc) / 2 ))}
"$PY" -c "import sglang, verl, causal_conv1d" 2>/dev/null || (cd "$REPO_ROOT/VAGEN" && PYTHON_BIN="$PY" bash scripts/install.sh)

say "3/5 packages the locks miss"
"$PY" -m pip install -q codetiming "cachetools==7.2.0" "huggingface_hub[cli]>=1.33,<2" hf_transfer wandb ninja pytest-asyncio py-spy
"$PY" -m pip install -q "trl==0.9.6" --no-deps               # its numpy<2 pin conflicts with verl; the runtime works

say "4/5 flash-attn 2 (local, no Hub fetch at model load)"
if [ "${FLASH_ATTN:-auto}" != skip ] && ! "$PY" -c "import flash_attn" 2>/dev/null; then
    if [ -n "${FLASH_ATTN_WHEEL:-}" ]; then "$PY" -m pip install -q --no-deps "$FLASH_ATTN_WHEEL"
    else
        FA_ARCHS=${FA_ARCHS:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}
        case "$FA_ARCHS" in
            80|86|89|90) echo "building flash-attn 2.8.3 for sm$FA_ARCHS with MAX_JOBS=$MAX_JOBS (~30 min)"
                FLASH_ATTN_CUDA_ARCHS=$FA_ARCHS TORCH_CUDA_ARCH_LIST="${FA_ARCHS:0:1}.${FA_ARCHS:1}" \
                    "$PY" -m pip install -q --no-build-isolation flash-attn==2.8.3
                echo "save the wheel for the next box: pip wheel --no-deps --no-build-isolation flash-attn==2.8.3 -w <dir> (same torch/CUDA/arch)";;
            *) echo "sm$FA_ARCHS: no flash-attn 2 build here (Blackwell needs a newer flash-attn); models fall back to the Hub" \
                    "kernel -> keep network on and the HF token un-throttled, or set attn_implementation=sdpa";;
        esac
    fi
fi

say "5/5 .env (CUDA_HOME, LD_LIBRARY_PATH) + import check"
ENVF="$REPO_ROOT/.env"; touch "$ENVF"
grep -q '^export CUDA_HOME=' "$ENVF" || echo "export CUDA_HOME=$CUDA_HOME     # sglang deep_gemm at runtime" >> "$ENVF"
CU=$SITE/nvidia/cu13/lib
[ -d "$CU" ] && { grep -q '^export LD_LIBRARY_PATH=' "$ENVF" || \
    echo "export LD_LIBRARY_PATH=$CU\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}     # libcudart.so.13 for sglang's scheduler" >> "$ENVF"; }
LD_LIBRARY_PATH=$CU${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "$PY" - <<'PY'
import importlib.util, ray, sglang, torch, transformers, verl, vagen, view_agent  # noqa: F401
fa = "flash_attn " + __import__("flash_attn").__version__ if importlib.util.find_spec("flash_attn") else "NO flash_attn (Hub kernel fallback)"
print("RLCHECK ok ray", ray.__version__, "sglang", sglang.__version__, "torch", torch.__version__, "transformers",
      transformers.__version__, "|", fa, "| gpus", torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PY
echo "next: bash examples/setup/check.sh, then a short end-to-end test before any real run -- SMOKE=1 bash examples/scannet_main_method/run.sh"
