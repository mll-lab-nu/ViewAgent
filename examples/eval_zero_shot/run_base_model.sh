#!/usr/bin/env bash
# The base model Qwen2.5-VL-7B-Instruct (or any checkpoint) on the P2V / V2P / IVP test split of the ScanNet corpus,
# paper protocol, greedy decoding. Serves the model with SGLang on ONE GPU, evaluates, stops it.
#
#   GPU=7 LIMIT=5 bash examples/eval_zero_shot/run_base_model.sh                  # smoke: 5 rows per task
#   GPU=7 bash examples/eval_zero_shot/run_base_model.sh                            # full test split
#   EVAL_CORPUS=/path/to/viewsuite15k-habitat LIMIT=5 ...                            # another corpus with the same files
#   CONFIG=view_agent/eval/configs/scannet_ivp_nosnap.yaml ...                       # No-Snap (IVP only)
#
# Env: MODEL_PATH, SERVED_MODEL, EVAL_TAG, GPU, PORT, LIMIT, EVAL_CORPUS (default SCANNET_CORPUS, else data/scannet),
# RENDER_URL, PY (python with view_agent deps + sglang; default python3), KEEP_SERVER=1 to leave SGLang up.
# Results: $VIEWAGENT_ROOT/exps/eval/$EVAL_TAG/<config name>/tag_*/ ; table: python -m view_agent.eval.paper_table <dir>
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO}"
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"   # the worktree, not an editable install elsewhere
export RENDER_TLS_NO_VERIFY="${RENDER_TLS_NO_VERIFY:-1}"           # the render service's self-signed cert
PY="${PY:-$(command -v python3)}"
export PATH="$(dirname "$PY"):$PATH"                               # sglang's JIT kernels need the env's ninja
MODEL_PATH="${MODEL_PATH:-$VIEWAGENT_ROOT/models/Qwen2.5-VL-7B-Instruct}"
export SERVED_MODEL="${SERVED_MODEL:-qwen2.5-vl-7b-instruct}"
export EVAL_TAG="${EVAL_TAG:-$SERVED_MODEL}"
export EVAL_CORPUS="${EVAL_CORPUS:-${SCANNET_CORPUS:-$VIEWAGENT_ROOT/data/scannet}}"
GPU="${GPU:-7}"; PORT="${PORT:-8311}"; LIMIT="${LIMIT:-}"
CONFIG="${CONFIG:-view_agent/eval/configs/scannet_test.yaml}"
export OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
LOG="$VIEWAGENT_ROOT/exps/serve/sglang_${PORT}.log"
cd "$REPO"

# n_envs / seed per env entry from the jsonl line counts (or LIMIT random rows).
OVERRIDES=()
i=0
for jsonl in $("$PY" - "$CONFIG" <<'PYEOF'
import sys, yaml, os
cfg = yaml.safe_load(open(sys.argv[1]))
root = os.environ["EVAL_CORPUS"]
for e in cfg["envs"]:
    print(e["config"]["jsonl_path"].replace("${corpus}", root))
PYEOF
); do
    n=$(wc -l < "$jsonl")
    k="${LIMIT:-$n}"; [ "$k" -gt "$n" ] && k="$n"
    # The served API alias is not a Hugging Face id. Resolve sizing assets locally;
    # otherwise each episode blocks on failed remote processor/tokenizer lookups.
    OVERRIDES+=("envs.$i.n_envs=$k" "envs.$i.seed=[1,$n,1]" "envs.$i.tokenizer=$MODEL_PATH")
    i=$((i + 1))
done
[ -n "$LIMIT" ] && export EVAL_TAG="${EVAL_TAG}_limit${LIMIT}"

# Options BEFORE the positional: serve.py's trailing REMAINDER swallows anything after it.
"$PY" -m view_agent.eval.serve --name "$SERVED_MODEL" --gpus "$GPU" --dp 1 --port "$PORT" \
    --mem-fraction-static "${MEM_FRACTION:-0.7}" --context-length 32768 --python "$PY" --log "$LOG" "$MODEL_PATH"
cleanup() { [ "${KEEP_SERVER:-0}" = 1 ] || "$PY" -m view_agent.eval.serve --port "$PORT" --log "$LOG" stop; }
trap cleanup EXIT

"$PY" -m view_agent.eval --config "$CONFIG" "corpus=$EVAL_CORPUS" "${OVERRIDES[@]}"
for d in "$VIEWAGENT_ROOT"/exps/eval/"$EVAL_TAG"/*/; do      # every dump dir of this tag (one per config)
    compgen -G "$d/tag_*/summary.json" >/dev/null || continue
    echo "== $d"; "$PY" -m view_agent.eval.paper_table "$d"
done
