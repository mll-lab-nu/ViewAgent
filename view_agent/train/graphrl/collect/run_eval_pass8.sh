#!/usr/bin/env bash
# pass@8 on the ScanNet eval split (560 rows x 8) for one model, on a box that already has
# the render service up (client_url.txt) and the sharded eval configs
# (view_agent/train/graphrl/collect/configs/eval_scannet_pass8_shard{0,1}of2.yaml).
#
#   MODEL_PATH=/root/models/Qwen3-VL-8B-Instruct NAME=base GPUS=0,1 PORT=8311 bash run_eval_pass8.sh
#
# Serves the model with SGLang (dp = #GPUs) on PORT, then runs SHARDS (default 2; 8 for a
# 7-GPU server) client shards against it, PER_SHARD_JOBS (48) concurrent episodes each.
# Dump: exps/collect/eval_pass8_<NAME>/scannet/tag_scannet_ivp_train/. Logs in exps/collect/_logs.
# MEM_FRACTION 0.7 (not 0.85): the 80-worker render service holds ~10 GB on every card, and SGLang
# sizes its static pool against the whole card.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
cd "$REPO_ROOT"; export VIEWAGENT_ROOT="$REPO_ROOT"
: "${MODEL_PATH:?}"; : "${NAME:?}"; GPUS="${GPUS:-0,1}"; PORT="${PORT:-8311}"
PY="${PY_BIN:-${VIEWAGENT_PY:-python}}"; export SGLANG_PY="${SGLANG_PY:-python}"   # .env VIEWAGENT_PY / SGLANG_PY when they are not the active env
export PATH="$(dirname "$(command -v "$SGLANG_PY")"):$PATH"   # ninja for SGLang JIT
SERVED="eval-$NAME"; TAG="eval_pass8_$NAME"; LOGDIR="$REPO_ROOT/exps/collect/_logs"; mkdir -p "$LOGDIR"
DP=$(( $(tr ',' '\n' <<<"$GPUS" | wc -l) ))
export NCCL_NVLS_ENABLE=0
export PATH="$(dirname "$SGLANG_PY"):$PATH"   # flashinfer JIT needs ninja from the sglang venv
if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "$SERVED already serving on :$PORT, reusing"
else
    $PY -m view_agent.eval.serve --name "$SERVED" --gpus "$GPUS" --dp "$DP" --port "$PORT" \
        --mem-fraction-static "${MEM_FRACTION:-0.7}" --context-length 32768 --log "$LOGDIR/sglang_$TAG.log" \
        "$MODEL_PATH" ${SGLANG_EXTRA:-}
fi
SHARDS="${SHARDS:-2}"
for i in $(seq 0 $((SHARDS - 1))); do
    SC=view_agent/train/graphrl/collect/configs/${CONFIG_STEM:-eval_scannet_pass8}_shard${i}of${SHARDS}.yaml   # CONFIG_STEM=eval_scannet_pass8_grail: GRAIL format
    setsid nohup $PY -m view_agent.eval --config "$SC" "eval_tag=$TAG" \
        "backends.openrouter.base_url=http://127.0.0.1:$PORT/v1" "backends.openrouter.model=$SERVED" \
        "run.max_concurrent_jobs=${PER_SHARD_JOBS:-48}" "backends.openrouter.max_concurrency=${PER_SHARD_JOBS:-48}" \
        > "$LOGDIR/${TAG}_shard$i.log" 2>&1 < /dev/null &
    echo "$NAME shard $i (pid $!)"
    sleep 2
done
