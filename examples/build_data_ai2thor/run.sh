#!/usr/bin/env bash
# The AI2-THOR corpus (paper App. F.1 rebuilt in the default setting): 120 iTHOR FloorPlans, scene-disjoint
# 84 / 18 / 18 (scene_split.json, seed 20261114), 14 pairs per scene -> train 1,176 / dev 252 / test 252 per task,
# ScanNet's camera (the default action space) in a right-handed Z-up world, App. A.3 recipe, canonical P2V / V2P options.
#
#   bash examples/build_data_ai2thor/run.sh [--dry-run] pairs|reoptions|validate|all
#     --dry-run  print the commands of the step (default: all steps) and check that their code exists; runs nothing
#     pairs      pairs, plans, perturbation distractors and rows (--profile paper_ai2thor) -> AI2THOR_CORPUS
#     reoptions  canonical, exchangeable P2V / V2P distractors in place (files replaced by rename)
#     validate   schema / replay / plan length / canonical options / splits / re-render (tolerant: Unity is not
#                bit-exact across processes), then the text-only option-bias battery (gate 30%)
# Env: AI2THOR_PY (python with ai2thor 5.0 + the repo's deps; view_agent/envs/ai2thor/scripts/install_env.sh),
#      AI2THOR_RENDER_BACKEND (lavapipe: Mesa's CPU Vulkan, no GPU graphics context | vulkan: an NVIDIA GPU),
#      AI2THOR_LVP_ICD (lavapipe's ICD json), AI2THOR_CORPUS (default data/ai2thor), WORKERS (24).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$REPO/examples/build_data_ai2thor
cd "$REPO"
. "$REPO/scripts/dry_run.sh"; dry_run_init "$@"; set -- ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
[ -f .env ] && { set -a; . ./.env; set +a; }
export VIEWAGENT_ROOT=$REPO PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
export AI2THOR_RENDER_BACKEND=${AI2THOR_RENDER_BACKEND:-lavapipe} LP_NUM_THREADS=${LP_NUM_THREADS:-2}
PY=${AI2THOR_PY:-python3}
OUT=${AI2THOR_CORPUS:-$REPO/data/ai2thor}; SPLIT=$HERE/scene_split.json
GEN=(-m view_agent.envs._common.data_processing.generate_view_pairs --corpus ai2thor_zup --profile paper_ai2thor
     --scene_split "$SPLIT" --out_root "$OUT" --workers "${WORKERS:-24}")
step() {
  case "$1" in
    pairs) x "$PY" "${GEN[@]}" ;;
    reoptions) x "$PY" "${GEN[@]}" --stage reoptions ;;
    validate)
      x "$PY" -m view_agent.envs.ai2thor._common.data_processing.validate_corpus_zup --root "$OUT" --scene_split "$SPLIT" \
        --canonical_options --render_sample "${RENDER_SAMPLE:--1}" --out "$OUT/validation.json"
      x "$PY" -m view_agent.envs._common.data_processing.option_bias_check --corpus "ours=$OUT" --splits train,dev,test \
        --max_rate 0.30 --out "$OUT/option_bias.json" || echo "[option_bias] gate exceeded" ;;
    *) echo "unknown step: $1" >&2; exit 2 ;;
  esac
}
[ "$DRY_RUN" = 1 ] && [ $# -eq 0 ] && set -- all
S=${1:?usage: run.sh [--dry-run] pairs|reoptions|validate|all}
if [ "$S" = all ]; then for s in pairs reoptions validate; do echo "== $s"; step "$s"; done; else step "$S"; fi
dry_run_end
