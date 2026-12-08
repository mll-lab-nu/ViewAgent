#!/usr/bin/env bash
# Downstream initialization (paper Table 7 / Table 26): GRPO on single-turn tasks from two start models, 1 node x 8 GPUs.
#   task p2v_v2p   P2V + V2P jointly on the ScanNet train split minus 17 held-out scenes (2 x 3,119 rows; the held-out
#                  2 x 300 rows validate) -- view_agent/train/downstream/configs/p2v_v2p.yaml
#   task mindcube  MindCube (the public data.zip; held-out validation slice in view_agent/train/downstream/splits/)
#   start          base = the untrained Qwen2.5-VL-7B-Instruct; ours = the main method's final model (bf16, to_bf16.py)
# GRPO n = 8, actor lr 1e-6, no KL, train batch 64 prompts, mini-batch 32, 401 steps at most; validation every 20 steps
# on the held-out slice, best step kept (final_rl/best_hf), stop after 200 steps without a new best. One VGD controller
# stage (rounds: 0, final RL only).
#
#   bash examples/downstream_grpo/run.sh p2v_v2p base <start model dir> [--dry-run|--status|--stop] [key.path=value ...]
#   bash examples/downstream_grpo/run.sh mindcube ours models/scannet_main_method_local_best_hf_bf16
#   SMOKE=1 ...   2 GRPO steps of 8 prompts, validation and a checkpoint every step (run name ..._smoke)
#   bash examples/downstream_grpo/run.sh --dry-run [task start model] [key.path=value ...]
#                 resolved config and stage commands without a model or corpus (defaults: p2v_v2p base VGD_BASE_MODEL)
# Corpora: SCANNET_CORPUS (default data/scannet) for p2v_v2p, MINDCUBE_ROOT (default data/mindcube) for mindcube;
# their files must match the split's sha256 (env_yamls.py checks). Run name ds_<task>_<start> under VGD_EXP_ROOT
# (default exps/vgd). Then eval.sh (same directory) for the pre / post evaluations, make_table7.py for the table.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO"
[ -f .env ] && { set -a; . ./.env; set +a; }
if [ "${1:-}" = --dry-run ]; then       # --dry-run first: the positionals are optional
  shift; A1=${1:-p2v_v2p}; A2=${2:-base}; A3=${3:-${VGD_BASE_MODEL:-$REPO/models/Qwen2.5-VL-7B-Instruct}}
  shift $(( $# < 3 ? $# : 3 )); set -- "$A1" "$A2" "$A3" "$@" --dry-run
fi
DRY=0; case " $* " in *" --dry-run "*) DRY=1 ;; esac
TASK=${1:?usage: run.sh p2v_v2p|mindcube base|ours <start model dir> [args]}; START=${2:?start: base|ours}
MODEL=${3:?start model dir (an HF directory)}; shift 3
case "$TASK" in
  p2v_v2p) CORPUS=${SCANNET_CORPUS:-$REPO/data/scannet} ;;
  mindcube) CORPUS=${MINDCUBE_ROOT:-$REPO/data/mindcube} ;;
  *) echo "task must be p2v_v2p or mindcube" >&2; exit 2 ;;
esac
case "$START" in base|ours) ;; *) echo "start must be base or ours" >&2; exit 2 ;; esac
if [ ! -s "$MODEL/config.json" ]; then
  [ "$DRY" = 1 ] || { echo "no HF model at $MODEL" >&2; exit 2; }
  echo "[dry-run] no HF model at $MODEL yet (not needed for a dry run)"
fi
NAME=ds_${TASK}_${START}; EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then
  NAME=${NAME}_smoke
  EXTRA=(final_rl.steps=2 final_rl.train_batch=8 final_rl.mini_batch=8 final_rl.save_freq=1 final_rl.test_freq=1)
fi
unset SMOKE      # the VGD rounds' smoke settings of local.sh do not apply to a final-RL-only stage
EXP=$(readlink -m "${VGD_EXP_ROOT:-exps/vgd}/$NAME")
PY=${VGD_PY:-${VAGEN_PY:-python3}}
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$EXP/configs/downstream"
# the env yamls: train rows + the held-out validation slice of the train split (view_agent/train/downstream/splits/)
if [ "$DRY" = 1 ]; then   # the env yamls need the corpus: print the command and the paths it writes
  echo "  \$ $PY -m view_agent.train.downstream.env_yamls --task $TASK --corpus $(readlink -m "$CORPUS") --out-dir $EXP/configs/downstream"
  DS_TRAIN_YAML=$EXP/configs/downstream/train_$TASK.yaml DS_VAL_YAML=$EXP/configs/downstream/val_$TASK.yaml
else
  OUT=$("$PY" -m view_agent.train.downstream.env_yamls --task "$TASK" --corpus "$(readlink -f "$CORPUS")" \
          --out-dir "$EXP/configs/downstream") || { echo "env yamls failed" >&2; exit 2; }
  DS_TRAIN_YAML=$("$PY" -c 'import json, sys; print(json.loads(sys.argv[1])["train"])' "$OUT")
  DS_VAL_YAML=$("$PY" -c 'import json, sys; print(json.loads(sys.argv[1])["val"])' "$OUT")
fi
export DS_TRAIN_YAML DS_VAL_YAML VGD_BASE_MODEL=$(readlink -m "$MODEL") EXP_NAME=$NAME NNODES=1
export CONFIG=view_agent/train/downstream/configs/$TASK.yaml
exec bash view_agent/train/graphrl/vgd/launch/local.sh "${EXTRA[@]}" "$@"
