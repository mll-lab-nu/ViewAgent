#!/usr/bin/env bash
# ScanNet main method (paper Table 3 "Our Method"): View Graph Distillation, 3 x (PPO 60 steps -> view graph ->
# distillation SFT 3 epochs) -> final PPO (best dev-100 step, plateau stop after 200 steps without a new best).
# One node x 8 GPUs (scannet_main_method_local.yaml); scannet_main_method.yaml is the same recipe on 2 nodes (needs a Ray cluster).
#
#   bash examples/scannet_main_method/run.sh                 # start, detached; rerun the same command to resume
#   bash examples/scannet_main_method/run.sh --dry-run       # resolved config + stage commands, nothing runs
#   bash examples/scannet_main_method/run.sh --status | --stop
#   SMOKE=1 bash examples/scannet_main_method/run.sh         # minimum-size end-to-end check (<name>_smoke)
#   bash examples/scannet_main_method/run.sh rl.gpu_memory_utilization=0.35   # any config override (80 GB GPUs)
# Then: bash examples/eval_checkpoint/run.sh exps/vgd/scannet_main_method_local       # test split of FINAL.json's model
# Launcher, environment and options: view_agent/train/graphrl/vgd/launch/local.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CONFIG=${CONFIG:-view_agent/train/graphrl/vgd/configs/scannet_main_method_local.yaml}
exec bash view_agent/train/graphrl/vgd/launch/local.sh "$@"
