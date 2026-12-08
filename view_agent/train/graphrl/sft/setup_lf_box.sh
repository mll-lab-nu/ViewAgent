#!/usr/bin/env bash
# One-shot setup of a fresh Ubuntu 24.04 GPU box (DL base AMI, CUDA 13.x driver) for the
# LLaMA-Factory SFT runs: uv, a venv with torch cu130 + LLaMA-Factory[deepspeed], the
# Qwen3-VL-8B-Instruct weights. Idempotent; log to ~/setup_lf.log.
#
#   bash setup_lf_box.sh            # expects ~/LlamaFactory (rsynced) and $HF_TOKEN
set -uo pipefail
cd ~
log() { echo "[$(date +%H:%M:%S)] $*"; }

if ! command -v uv >/dev/null; then
    log "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
fi
export PATH="$HOME/.local/bin:$PATH"

if [ ! -x ~/venvs/lf/bin/python ]; then
    log "creating venv"; uv venv ~/venvs/lf --python 3.12 >/dev/null
fi
PY=~/venvs/lf/bin/python
log "installing torch cu130"
uv pip install --python $PY torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -1
log "installing LLaMA-Factory (+deepspeed, bitsandbytes, hf)"
uv pip install --python $PY -e "$HOME/LlamaFactory[torch,metrics,deepspeed]" huggingface_hub hf_transfer qwen-vl-utils 2>&1 | tail -2
$PY -c "import torch, transformers, deepspeed, llamafactory; print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available(), '| transformers', transformers.__version__, '| deepspeed', deepspeed.__version__)"

if [ ! -f ~/models/Qwen3-VL-8B-Instruct/model-00004-of-00004.safetensors ]; then
    log "downloading Qwen3-VL-8B-Instruct"
    HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=~/hf_home $PY -c "
from huggingface_hub import snapshot_download
p=snapshot_download('Qwen/Qwen3-VL-8B-Instruct', local_dir='$HOME/models/Qwen3-VL-8B-Instruct'); print('model at', p)"
fi
du -sh ~/models/Qwen3-VL-8B-Instruct
log "SETUP_DONE"
