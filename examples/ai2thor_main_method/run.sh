#!/usr/bin/env bash
# Main method on AI2-THOR (paper Table 31 / the AI2-THOR row of Table 4), one node x 8 GPUs:
#   paper     3 x (PPO 60 steps -> view graph -> SFT 3 epochs), NO final RL: the paper's App. F.1 setting
#             (ai2thor_main_method_local.yaml; ai2thor_main_method.yaml = 2 nodes). The final model is round 2's SFT.
#   final_rl  continue the SAME run with the final RL stage of the ScanNet main method (best dev-100 step, plateau stop
#             after 200 steps): schedule.final_rl=true; the finished rounds are skipped. Beyond the paper.
#
#   bash examples/ai2thor_main_method/run.sh paper     [--dry-run|--status|--stop] [key.path=value ...]
#   bash examples/ai2thor_main_method/run.sh final_rl  (after `paper` has finished)
#   bash examples/ai2thor_main_method/run.sh --dry-run  # both stages' dry runs
# Needs the AI2-THOR corpus (examples/build_data_ai2thor; AI2THOR_CORPUS, default data/ai2thor) and an
# AI2-THOR render service holding the train + dev scenes at VGD_CLIENT_URL (default http://127.0.0.1:8823).
# Then: bash examples/eval_checkpoint/run.sh exps/vgd/ai2thor_main_method_local --corpus ai2thor
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [ "${1:-}" = --dry-run ]; then
  shift; for w in paper final_rl; do echo "== $w"; bash examples/ai2thor_main_method/run.sh "$w" --dry-run "$@"; done; exit 0
fi
WHAT=${1:?usage: run.sh paper|final_rl [args]}; shift
export CONFIG=${CONFIG:-view_agent/train/graphrl/vgd/configs/ai2thor_main_method_local.yaml}
case "$WHAT" in
  paper) exec bash view_agent/train/graphrl/vgd/launch/local.sh "$@" ;;
  final_rl) exec bash view_agent/train/graphrl/vgd/launch/local.sh schedule.final_rl=true "$@" ;;
  *) echo "unknown stage: $WHAT (paper | final_rl)" >&2; exit 2 ;;
esac
