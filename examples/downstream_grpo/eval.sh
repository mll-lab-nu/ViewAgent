#!/usr/bin/env bash
# Table 7 evaluations of one checkpoint (before or after downstream GRPO), through examples/eval_checkpoint/run.sh,
# plus the reply-format split the table reports (format_split.py):
#   p2v_v2p   ScanNet dev split: P2V / V2P all 378 rows each (+ IVP on the dev-100 subset: does the run keep IVP?)
#   mindcube  MindCube-Tiny, 1,050 questions (accuracy by setting; MindCube's answer rule)
#
#   bash examples/downstream_grpo/eval.sh <label> <hf model dir | run dir> p2v_v2p|mindcube [--limit N]
# Labels make_table7.py reads: pre_base, pre_ours (the start models), post_<start>_best (<run>/final_rl/best_hf, the
# best held-out step), post_<start>_last (<run>/final_rl/verl_checkpoints/global_step_<last>/actor/huggingface).
# Output: exps/eval/table7/<kind>/<label>/ (EVAL7_ROOT overrides exps/eval/table7).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO"
LABEL=${1:?usage: eval.sh <label> <model dir> p2v_v2p|mindcube [--limit N]}; MODEL=${2:?model dir}; KIND=${3:?p2v_v2p|mindcube}
shift 3
case "$KIND" in
  p2v_v2p)  ARGS=(--corpus scannet --split dev); TAGS="tag_scannet_dev_p2v tag_scannet_dev_v2p" ;;
  mindcube) ARGS=(--corpus mindcube --split test); TAGS="tag_mindcube_test" ;;
  *) echo "kind must be p2v_v2p or mindcube" >&2; exit 2 ;;
esac
export OUT=${EVAL7_ROOT:-$REPO/exps/eval/table7}/$KIND/$LABEL
RC=0; bash "$REPO/examples/eval_checkpoint/run.sh" "$MODEL" "${ARGS[@]}" --tag "t7_${KIND}_$LABEL" "$@" || RC=$?
PY=${PY:-$(command -v python3)}
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
# shellcheck disable=SC2086
"$PY" "$HERE/format_split.py" "$OUT/rollouts" $TAGS --json "$OUT/format_split.json" || true
exit $RC
