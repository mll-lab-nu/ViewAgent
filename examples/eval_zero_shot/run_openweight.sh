#!/usr/bin/env bash
# Zero-shot evaluation of one open-weight VLM (a profile of openweight_models.yaml) on the ScanNet test split
# (paper Table 2), on ONE host of 8 GPUs, through the checkpoint evaluator (examples/eval_checkpoint/eval_data_parallel.sh):
#   1. download the pinned Hugging Face revision (openweight/download.py) to MODELS_DIR/<key> (default models/ow/<key>);
#   2. the profile's server and request settings (openweight/model_profile.py: tensor parallel size, context, attention backend,
#      evaluators per server, thinking budget, request overrides);
#   3. evaluate: 8 / tp SGLang servers, greedy decoding, repetition_penalty 1.0 -> paper_table.md;
#   4. per-call statistics (openweight/response_stats.py), the request settings used (openweight/effective_config.py) and, for a profile
#      with answer_refine (GLM-4.6V), the paper's post-hoc P2V / V2P answer rule next to the strict table
#      (openweight/box_refine.py -> paper_table_refined.md).
#
#   bash examples/eval_zero_shot/run_openweight.sh qwen25vl72b [--limit N]
#   PY=<python> python examples/eval_zero_shot/openweight/model_profile.py --list        # the profiles
# Profiles with hosts > 1 need one SGLang server across hosts: start it yourself and pass SERVER_URLS=<base url>/v1.
# Profiles with env=serve need the newer SGLang their architecture requires: PY=<that env's python>.
# EVAL_CORPUS / RENDER_URL / EVAL_GPUS / OUT as eval_data_parallel.sh (default output exps/eval/ow_<key>).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO"
[ -f .env ] && { set -a; . ./.env; set +a; }
KEY=${1:?usage: run_openweight.sh <profile key> [--limit N]}; shift
LIM=""
while [ $# -gt 0 ]; do case "$1" in --limit) LIM=$2; shift 2 ;; *) echo "unknown option: $1" >&2; exit 2 ;; esac; done
export PY=${PY:-$(command -v python3)}
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
eval "$("$PY" "$HERE/openweight/model_profile.py" "$KEY" --basic)"
if [ "${OW_NNODES:-1}" -gt 1 ] && [ -z "${SERVER_URLS:-}" ]; then
  echo "$KEY needs $OW_NNODES hosts (tp $OW_TP): start one SGLang server across them and pass SERVER_URLS" >&2; exit 2
fi
MD=${MODELS_DIR:-$REPO/models/ow}/$KEY
"$PY" "$HERE/openweight/download.py" "$OW_HF_ID" "$OW_REVISION" "$MD"
eval "$("$PY" "$HERE/openweight/model_profile.py" "$KEY" --model-dir "$MD")"
export SERVED_MODEL SERVER_TP EVALS_PER_SERVER CONTEXT_LENGTH MEM_FRACTION SGLANG_ATTN SGLANG_EXTRA EVAL_OVERRIDES
for kv in ${OW_SERVER_ENV:-}; do export "${kv?}"; done      # the profile's server environment
export MODEL_PATH=$MD EVAL_TAG=ow_$KEY
export OUT=${OUT:-$REPO/exps/eval/ow_$KEY${LIM:+_limit$LIM}}
[ -n "$LIM" ] && export LIMIT=$LIM
RC=0; bash "$REPO/examples/eval_checkpoint/eval_data_parallel.sh" || RC=$?
"$PY" "$HERE/openweight/response_stats.py" "$OUT/rollouts" --json "$OUT/response_stats.json" || true
if [ -n "${OW_ANSWER_REFINE:-}" ] && [ -d "$OUT/rollouts" ]; then   # next to the strict table, never instead of it
  rm -rf "$OUT/rollouts_refined"
  "$PY" "$HERE/openweight/box_refine.py" "$OUT/rollouts" "$OUT/rollouts_refined" --json "$OUT/refine_stats.json" && \
  "$PY" -m view_agent.eval.paper_table "$OUT/rollouts_refined" --json "$OUT/paper_table_refined.json" \
    > "$OUT/paper_table_refined.md" && echo "refined ($OW_ANSWER_REFINE): $OUT/paper_table_refined.md"
fi
"$PY" "$HERE/openweight/effective_config.py" > "$OUT/effective_request_config.json" || true
exit $RC
