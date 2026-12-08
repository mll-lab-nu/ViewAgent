#!/usr/bin/env bash
# Evaluate one checkpoint on the test (or dev) split of a corpus and write the paper-format table: P2V / V2P / IVP success,
# Short / Long / All, IVP No-Submit (paper_table.md / .json), with the manifest of the stack and the sampling used.
#
#   bash examples/eval_checkpoint/run.sh <hf model dir | VGD experiment dir> [options]
#     a VGD experiment dir (exps/vgd/<name>) is evaluated at the model its FINAL.json names
#   options:
#     --corpus scannet|ai2thor|habitat_gs|mindcube   (default scannet)
#     --split  test|dev     dev: ScanNet P2V / V2P on all 378 dev rows + IVP on the fixed dev-100 subset
#                           (paper Table 5); AI2-THOR dev rows; test only for habitat_gs and mindcube
#     --tag TAG             result name (default <model or experiment>_<corpus>_<split>)
#     --limit N             smoke: the first N seeds of every task (N >= number of GPUs)
#   --dry-run as the first argument prints the resolved settings and commands and checks that their code exists; runs
#   nothing (no model, data or GPU needed; default model MODEL_PATH or models/Qwen2.5-VL-7B-Instruct)
#
# Corpora (defaults below the repo root; override with the variables):
#   scannet     SCANNET_CORPUS      data/scannet (examples/build_data_scannet); IVP renders RENDER_URL
#   ai2thor     AI2THOR_CORPUS      data/ai2thor (examples/build_data_ai2thor); IVP renders AI2THOR_RENDER_URL
#   habitat_gs  HABITAT_GS_CORPUS   data/habitat_gs (examples/build_data_habitat_gs); IVP renders HABITAT_GS_RENDER_URL
#   mindcube    MINDCUBE_ROOT       data/mindcube (the public MindCube data.zip, extracted; examples/downstream_grpo)
# Everything else is eval_data_parallel.sh's (same directory): EVAL_GPUS (0-7, one SGLang server each), PY (python with
# view_agent + SGLang: the pinned env), OUT (default exps/eval/<tag>), STACK_CHECK_STRICT=1, ... (see its header).
# Every request is greedy (temperature 0, top_p 1) with repetition_penalty 1.0.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO"
. "$REPO/scripts/dry_run.sh"; dry_run_init "$@"; set -- ${DRY_ARGS[@]+"${DRY_ARGS[@]}"}
[ -f .env ] && { set -a; . ./.env; set +a; }
[ "$DRY_RUN" = 1 ] && [ $# -eq 0 ] && set -- "${MODEL_PATH:-$REPO/models/Qwen2.5-VL-7B-Instruct}"
SRC=${1:?usage: run.sh <hf model dir | experiment dir> [--corpus C] [--split test|dev] [--tag T] [--limit N]}; shift
CORPUS=scannet; SPLIT=test; TAG=""; LIM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --corpus) CORPUS=$2; shift 2 ;;
    --split) SPLIT=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --limit) LIM=$2; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
PYQ=${PY:-$(command -v python3)}
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
if [ -f "$SRC/FINAL.json" ]; then        # a finished VGD experiment: the model its FINAL.json names
  MODEL=$("$PYQ" -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$SRC/FINAL.json")
  NAME=$(basename "$(readlink -m "$SRC")")
else
  MODEL=$SRC; NAME=$(basename "$(readlink -m "$SRC")")
fi
if [ ! -f "$MODEL/config.json" ]; then
  [ "$DRY_RUN" = 1 ] || { echo "no HF model at $MODEL (config.json missing)" >&2; exit 2; }
  echo "[dry-run] no HF model at $MODEL yet (not needed for a dry run)"
fi
CFG=view_agent/eval/configs
case "$CORPUS:$SPLIT" in
  scannet:test)
    export CONFIG=$CFG/scannet_test.yaml
    export EVAL_CORPUS=${SCANNET_CORPUS:-$REPO/data/scannet} ;;
  scannet:dev)
    # the dev-eval root: links to the P2V / V2P dev files and the scene directories, the IVP dev-100 rows
    SRC_ROOT=${SCANNET_CORPUS:-$REPO/data/scannet}
    DEV_ROOT=${DEV_ROOT:-$REPO/exps/eval/_scannet_dev_eval_root}
    [ -s "$DEV_ROOT/interactive_view_planning_dev100.jsonl" ] || \
      x "$PYQ" "$HERE/dev_subset_corpus.py" --corpus "$SRC_ROOT" --out "$DEV_ROOT"
    export CONFIG=$CFG/scannet_dev.yaml EVAL_CORPUS=$DEV_ROOT ;;
  ai2thor:test|ai2thor:dev)
    export CONFIG=$CFG/ai2thor_$SPLIT.yaml
    export EVAL_CORPUS=${AI2THOR_CORPUS:-$REPO/data/ai2thor} ;;
  habitat_gs:test)
    export CONFIG=$CFG/habitat_gs_test.yaml PAPER_TABLE_MODULE=view_agent.eval.paper_table_habitat_gs
    export EVAL_CORPUS=${HABITAT_GS_CORPUS:-$REPO/data/habitat_gs} ;;
  mindcube:test)
    export CONFIG=$CFG/mindcube_test.yaml PAPER_TABLE_MODULE=view_agent.eval.paper_table_mindcube
    export EVAL_CORPUS=${MINDCUBE_ROOT:-$REPO/data/mindcube} ;;
  *) echo "unsupported --corpus $CORPUS --split $SPLIT" >&2; exit 2 ;;
esac
export MODEL_PATH=$MODEL EVAL_TAG=${TAG:-${NAME}_${CORPUS}_${SPLIT}}
export OUT=${OUT:-$REPO/exps/eval/$EVAL_TAG${LIM:+_limit$LIM}}
[ -n "$LIM" ] && export LIMIT=$LIM
echo "[eval] model=$MODEL corpus=$CORPUS split=$SPLIT config=$CONFIG data=$EVAL_CORPUS out=$OUT"
RC=0; x bash "$HERE/eval_data_parallel.sh" || RC=$?
if [ "$CORPUS" = ai2thor ] && { [ -d "$OUT/rollouts" ] || [ "$DRY_RUN" = 1 ]; }; then
  # the paper's AI2-THOR split (Table 31): Short = ground truth of at most 2 actions
  if xo "$OUT/paper_table_gtlen.md" "$PYQ" -m view_agent.eval.paper_table "$OUT/rollouts" --short_by gt_len \
       --json "$OUT/paper_table_gtlen.json"; then
    [ "$DRY_RUN" = 1 ] || echo "[eval] Table 31 split: $OUT/paper_table_gtlen.md"
  fi
fi
dry_run_end
exit $RC
