#!/usr/bin/env bash
# Start models of the experiments in examples/, into models/ below the repo root (the default of VGD_BASE_MODEL).
#   bash examples/setup/download_models.sh             # Qwen/Qwen2.5-VL-7B-Instruct -> models/Qwen2.5-VL-7B-Instruct
#   bash examples/setup/download_models.sh released    # + the released ViewAgent checkpoints (scripts/download_checkpoints.sh)
# MODEL_REVISION pins a Hugging Face revision of the base model (default: the current main). The open-weight models of
# the zero-shot table are fetched at pinned revisions by examples/eval_zero_shot/run_openweight.sh.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
[ -f .env ] && { set -a; . ./.env; set +a; }
command -v hf >/dev/null || { echo "the hf CLI is missing (pip install -U huggingface_hub)" >&2; exit 1; }
hf download Qwen/Qwen2.5-VL-7B-Instruct ${MODEL_REVISION:+--revision "$MODEL_REVISION"} \
  --local-dir "$REPO/models/Qwen2.5-VL-7B-Instruct"
echo "VGD_BASE_MODEL=$REPO/models/Qwen2.5-VL-7B-Instruct"
if [ "${1:-}" = released ]; then VIEWAGENT_ROOT=$REPO bash scripts/download_checkpoints.sh; fi
