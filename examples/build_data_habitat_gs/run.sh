#!/usr/bin/env bash
# The Habitat-GS corpus (paper App. F.2 recipe in the default setting): 129 3DGS scenes (64 InteriorGS interiors + the
# Habitat-GS authors' scene01-scene65; sources: README.md, scenes.tsv), per-scene translation step
# clamp(navmesh diagonal / 46, 0.25, 8) m, random 3-10 action ground truth, a VLM recognisability judge per view;
# splits.json: train 100 / dev 12 / test 17 scenes -> 3,580 / 409 / 235 pairs per task (test: the first 24 generation
# slots of each scene).
#
#   bash examples/build_data_habitat_gs/run.sh [--dry-run] scenes|judge_ivp|judge_distractors|repair|judge_repair|select|validate|dev100
#     --dry-run          print the commands of the step (default: every step, in order) and check that their code
#                        exists; runs nothing
#     scenes             64 sample slots per scene: navmesh, step, top-down, views (gsplat, CUDA only)
#     judge_ivp          VLM judge of every initial + target view (OpenAI-compatible endpoint; stops at MAX_USD)
#     judge_distractors  ... of the distractors of every sample whose initial + target passed
#     repair             replacement candidates for the filtered distractors (gsplat)
#     judge_repair       ... judged lazily, in rounds
#     select             verdicts + splits.json -> <task>_<split>.jsonl, dataset_manifest.json
#     validate           schema / step rule / replay / do-nothing / options / splits, then the V2P text-only battery
#     dev100             the fixed 100-pair IVP dev subset of the VGD runs (make_dev100.py; the committed copy is
#                        view_agent/train/graphrl/vgd/configs/habitat_gs_dev100.json)
# Env: SPLAT_PY (python of the gsplat render env: view_agent/envs/habitat_gs/scripts/install_env.sh), PY (repo env),
#      HABITAT_GS_ROOT (the scenes, default data/gs_scenes: view_agent/envs/habitat_gs/scripts/download_data.sh service;
#      InteriorGS terms first, see README.md),
#      HABITAT_GS_CORPUS (output, default data/habitat_gs), JUDGE_MODEL (default gpt-5.1, our build's judge), MAX_USD (40),
#      OPENAI_BASE_URL + OPENAI_API_KEY (the judge endpoint; the key is read by paper_judge.py and never printed).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HERE=$REPO/examples/build_data_habitat_gs
cd "$REPO"
. "$REPO/scripts/dry_run.sh"; dry_run_init "$@"; set -- ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
[ -f .env ] && { set -a; . ./.env; set +a; }
export VIEWAGENT_ROOT=$REPO PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
export HABITAT_GS_ROOT=${HABITAT_GS_ROOT:-$REPO/data/gs_scenes}
PY=${PY:-python3}; SPY=${SPLAT_PY:-$PY}
C=${HABITAT_GS_CORPUS:-$REPO/data/habitat_gs}; JM=${JUDGE_MODEL:-gpt-5.1}
M=view_agent.envs.habitat_gs._common.data_processing
judge() { x "$PY" -m $M.paper_judge --out_root "$C" --model "$JM" --reasoning_effort none --views "$1" \
            --workers "${JUDGE_WORKERS:-24}" --max_usd "${MAX_USD:-40}"; }
step() {
  case "$1" in
    scenes)
      if [ "$DRY_RUN" = 1 ]; then SC='<scene list>'; else SC=$(mktemp); fi
      xo "$SC" "$PY" -c 'import json,sys; s=json.load(open(sys.argv[1])); print("\n".join(s["test"]+s["dev"]+s["train"]))' \
        "$HERE/splits.json"
      x "$SPY" -m $M.paper_corpus scenes --out_root "$C" --scenes "$SC" --samples_per_scene 64 ;;
    judge_ivp) judge ivp ;;
    judge_distractors) judge distractors ;;
    repair) x "$SPY" -m $M.paper_corpus repair --out_root "$C" --judge_model "$JM" ;;
    judge_repair) judge repair ;;
    select)
      x "$PY" -m $M.paper_corpus select --out_root "$C" --splits "$HERE/splits.json" --judge_models "$JM" \
        --views '{"train": "repair", "dev": "repair", "test": "repair"}' --per_scene_slots '{"test": 24}' ;;
    validate)
      x "$SPY" -m $M.validate_paper_corpus --root "$C" --splits train,dev,test --render_check "${RENDER_CHECK:-200}" \
        --out "$C/validation.json"
      x "$PY" -m view_agent.envs._common.data_processing.option_bias_check --corpus "ours=$C" --splits train,dev,test \
        --max_rate 0.30 --out "$C/option_bias.json" || echo "[option_bias] gate exceeded" ;;
    dev100) x "$PY" "$HERE/make_dev100.py" "$C/interactive_view_planning_dev.jsonl" "$C/habitat_gs_dev100.json" ;;
    *) echo "unknown step: $1" >&2; exit 2 ;;
  esac
}
if [ "$DRY_RUN" = 1 ] && [ $# -eq 0 ]; then
  for s in scenes judge_ivp judge_distractors repair judge_repair select validate dev100; do echo "== $s"; step "$s"; done
else
  step "${1:?usage: run.sh [--dry-run] scenes|judge_ivp|judge_distractors|repair|judge_repair|select|validate|dev100}"
fi
dry_run_end
