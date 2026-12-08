#!/usr/bin/env bash
# Main method on Habitat-GS (beyond the paper: the paper only evaluates Habitat-GS zero-shot, Table 32). The ScanNet
# recipe unchanged -- 3 x (PPO 60 -> view graph -> SFT 3 epochs) -> final PPO with the plateau stop -- with the
# Habitat-GS environment (per-scene translation step, success within 1 step and 30 deg, graph merge at 0.5 x step).
# One node x 8 GPUs (habitat_gs_main_method_local.yaml); habitat_gs_main_method.yaml = 2 nodes.
#
#   bash examples/habitat_gs_main_method/run.sh [--dry-run|--status|--stop] [key.path=value ...]
# Needs the Habitat-GS corpus (examples/build_data_habitat_gs; HABITAT_GS_CORPUS, default data/habitat_gs) and gsplat
# render service(s) at VGD_CLIENT_URL (default http://127.0.0.1:8814; several:
# separate them with ';' and set RENDER_ROUTE_POLICY=scene_hash).
# Then: bash examples/eval_checkpoint/run.sh exps/vgd/habitat_gs_main_method_local --corpus habitat_gs
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CONFIG=${CONFIG:-view_agent/train/graphrl/vgd/configs/habitat_gs_main_method_local.yaml}
exec bash view_agent/train/graphrl/vgd/launch/local.sh "$@"
