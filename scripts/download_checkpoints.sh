#!/usr/bin/env bash
# Download the released ViewAgent checkpoints (https://huggingface.co/collections/MLL-Lab/viewagent-models)
# into $VIEWAGENT_ROOT/model/<name>/. Evaluate one with examples/eval_checkpoint/run.sh.
#
#   bash scripts/download_checkpoints.sh              # all four (about 33 GB each, fp32)
#   bash scripts/download_checkpoints.sh VGD-Qwen2.5-VL-7B-ScanNet
set -euo pipefail
: "${VIEWAGENT_ROOT:?set up VIEWAGENT_ROOT first (default: your repo dir), e.g. export VIEWAGENT_ROOT=/path/to/ViewAgent}"

ALL=(VGD-Qwen2.5-VL-7B-ScanNet VGD-InternVL3-8B-ScanNet VGD-Qwen2.5-VL-7B-AI2-THOR VGD-Qwen2.5-VL-7B-Habitat-GS)
for name in "${@:-${ALL[@]}}"; do
    hf download "MLL-Lab/$name" --local-dir "$VIEWAGENT_ROOT/model/$name"
done
