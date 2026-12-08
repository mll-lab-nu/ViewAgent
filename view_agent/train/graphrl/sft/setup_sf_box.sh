#!/usr/bin/env bash
# One-shot setup of an SF Compute 8x H100 instance (Ubuntu 24.04 + CUDA 13.2 image, root)
# for the two LLaMA-Factory SFT runs: uv, venv with torch cu130 + LLaMA-Factory + deepspeed,
# Qwen3-VL-8B-Instruct weights, data unpack. Expects ~/LlamaFactory (rsynced), $HF_TOKEN,
# ~/sft_images.tar and ~/sft_data/. Log: ~/setup_sf.log.
set -uo pipefail
cd ~
log() { echo "[$(date +%H:%M:%S)] $*"; }
export DEBIAN_FRONTEND=noninteractive
command -v curl >/dev/null || apt-get install -y -qq curl >/dev/null 2>&1
if ! command -v uv >/dev/null; then log "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; fi
export PATH="$HOME/.local/bin:$PATH"
[ -x ~/venvs/lf/bin/python ] || { log "creating venv"; uv venv ~/venvs/lf --python 3.12 >/dev/null; }
PY=~/venvs/lf/bin/python
log "installing torch cu130"
uv pip install --python $PY torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -1
log "installing LLaMA-Factory + deepspeed"
uv pip install --python $PY -e "$HOME/LlamaFactory[torch,metrics]" deepspeed ninja huggingface_hub qwen-vl-utils 2>&1 | tail -1
$PY -c "import torch, transformers, deepspeed, llamafactory; print('torch', torch.__version__, torch.version.cuda, torch.cuda.device_count(), 'gpus | transformers', transformers.__version__, '| deepspeed', deepspeed.__version__)"
if [ ! -f ~/models/Qwen3-VL-8B-Instruct/model-00004-of-00004.safetensors ]; then
    log "downloading Qwen3-VL-8B-Instruct"
    HF_HOME=~/hf_home $PY -c "
from huggingface_hub import snapshot_download
p=snapshot_download('Qwen/Qwen3-VL-8B-Instruct', local_dir='$HOME/models/Qwen3-VL-8B-Instruct', max_workers=16); print('model at', p)"
fi
du -sh ~/models/Qwen3-VL-8B-Instruct
R=${VIEWAGENT_ROOT:-$HOME/ViewAgent}   # the repository checkout on this box
if [ -f ~/sft_images.tar ] && [ ! -d "$R/exps/collect" ]; then
    log "unpacking images"; mkdir -p "$R" && tar -xf ~/sft_images.tar -C "$R" && find "$R/exps" -name "*.png" | wc -l
fi
nvcc --version 2>/dev/null | tail -1; echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
log "SETUP_DONE"
