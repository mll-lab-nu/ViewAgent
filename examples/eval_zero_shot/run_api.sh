#!/usr/bin/env bash
# Zero-shot evaluation of an API model on a test split (the frontier rows of paper Table 2, Table 31 and Table 32)
# under the frontier protocol of view_agent/eval/configs/<corpus>_api_test.yaml: the base-eval prompts and
# scoring (10 IVP turns including the answer, <= 4 actions per turn, inclusive 0.5 m / 30 deg; Habitat-GS: 1 step /
# 30 deg), reasoning effort medium, up to 32,768 completion tokens per call, every test row of P2V / V2P / IVP.
#
#   OPENROUTER_API_KEY=... bash examples/eval_zero_shot/run_api.sh scannet <model id of the endpoint>
#   OPENAI_BASE_URL=https://<endpoint>/v1 OPENAI_API_KEY=... bash examples/eval_zero_shot/run_api.sh ai2thor <model id>
#   ... [--limit N] [--tag TAG]      --limit: the first N rows of every task (smoke)
# Corpora and render services as examples/eval_checkpoint/run.sh: SCANNET_CORPUS + RENDER_URL (scannet),
# AI2THOR_CORPUS + AI2THOR_RENDER_URL (ai2thor), HABITAT_GS_CORPUS + HABITAT_GS_RENDER_URL (habitat_gs).
# SAMPLING=greedy (default) sends temperature 0 / top_p 1 (our Gemini 3.1 Pro rows); SAMPLING=provider sends none
# (models that reject sampling parameters while reasoning, e.g. GPT-5.1 -- our GPT-5.1 rows).
# The key reaches the client only (api_eval.py). Output: exps/eval/frontier/<tag>/ (VAGEN dumps) + paper_table.md.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO"
[ -f .env ] && { set -a; . ./.env; set +a; }
CORPUS=${1:?usage: run_api.sh scannet|ai2thor|habitat_gs <model id> [--limit N] [--tag TAG]}
MODEL=${2:?model id}; shift 2
LIM=""; TAG=""
while [ $# -gt 0 ]; do
  case "$1" in --limit) LIM=$2; shift 2 ;; --tag) TAG=$2; shift 2 ;; *) echo "unknown option: $1" >&2; exit 2 ;; esac
done
PY=${PY:-$(command -v python3)}
export VIEWAGENT_ROOT=$REPO PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
export RENDER_TLS_NO_VERIFY=${RENDER_TLS_NO_VERIFY:-1}
CFG=view_agent/eval/configs
case "$CORPUS" in
  scannet)    CONFIG=$CFG/scannet_api_test.yaml; ROOT=${SCANNET_CORPUS:-$REPO/data/scannet}
              TABLE=(-m view_agent.eval.paper_table) ;;
  ai2thor)    CONFIG=$CFG/ai2thor_api_test.yaml; ROOT=${AI2THOR_CORPUS:-$REPO/data/ai2thor}
              TABLE=(-m view_agent.eval.paper_table --short_by gt_len) ;;
  habitat_gs) CONFIG=$CFG/habitat_gs_api_test.yaml; ROOT=${HABITAT_GS_CORPUS:-$REPO/data/habitat_gs}
              TABLE=(-m view_agent.eval.paper_table_habitat_gs) ;;
  *) echo "unknown corpus: $CORPUS (scannet | ai2thor | habitat_gs)" >&2; exit 2 ;;
esac
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}
export FRONTIER_MODEL=$MODEL EVAL_TAG=${TAG:-$(tr '/:' '__' <<<"$MODEL")_${CORPUS}${LIM:+_limit$LIM}}
export FRONTIER_DUMP_DIR=${FRONTIER_DUMP_DIR:-$REPO/exps/eval/frontier}
OVR=("corpus=$ROOT")
# every env visits each of its rows once: n_envs = seeds = the row count (or --limit); env order P2V, V2P, IVP
i=0
for f in path_to_view_test.jsonl view_to_path_test.jsonl interactive_view_planning_test.jsonl; do
  n=$(grep -c . "$ROOT/$f") || { echo "missing $ROOT/$f" >&2; exit 2; }
  [ -n "$LIM" ] && [ "$LIM" -lt "$n" ] && n=$LIM
  OVR+=("envs.$i.n_envs=$n" "envs.$i.seed=[1,$n,1]"); i=$((i + 1))
done
case "${SAMPLING:-greedy}" in
  greedy) OVR+=(default_chat_config.temperature=0.0 default_chat_config.top_p=1.0) ;;
  provider) ;;
  *) echo "SAMPLING must be greedy or provider" >&2; exit 2 ;;
esac
DUMP=$FRONTIER_DUMP_DIR/$EVAL_TAG
echo "[api] $MODEL on $CORPUS ($ROOT) via $OPENAI_BASE_URL -> $DUMP"
RC=0; "$PY" "$HERE/api_eval.py" --config "$CONFIG" "${OVR[@]}" || RC=$?
if [ -d "$DUMP" ]; then
  "$PY" "${TABLE[@]}" "$DUMP" --json "$DUMP/paper_table.json" > "$DUMP/paper_table.md" && cat "$DUMP/paper_table.md"
fi
exit $RC
