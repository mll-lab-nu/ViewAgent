#!/usr/bin/env bash
# Collect the D0 trajectory pool on a render-service box: serve the initial policy with
# SGLang, then run the VAGEN evaluation runner over the pass@N config.
#
#   bash view_agent/train/graphrl/collect/run_d0.sh smoke     # 2 rows x 8 episodes, foreground
#   bash view_agent/train/graphrl/collect/run_d0.sh full      # everything, detached; log printed
#   bash view_agent/train/graphrl/collect/run_d0.sh stop      # stop the SGLang server
#
# Environment (usually from .env): VIEWAGENT_ROOT, SGLANG_PY (interpreter with sglang),
# MODEL_PATH (HF id or dir), COLLECT_GPUS, MEM_FRACTION, SGLANG_EXTRA (sm120 needs
# "--attention-backend triton --sampling-backend pytorch" when the toolkit is < 12.9).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && { set -a; . "$REPO_ROOT/.env"; set +a; }
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO_ROOT}"
cd "$VIEWAGENT_ROOT"

MODE="${1:?usage: run_d0.sh smoke|full|stop}"
CONFIG="${CONFIG:-view_agent/train/graphrl/collect/configs/d0_scannet_half_pass8.yaml}"
TAG="${TAG:-d0_scannet_half_pass8}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
SERVED_NAME="${SERVED_NAME:-qwen3-vl-8b-instruct}"
PORT="${PORT:-8311}"
COLLECT_GPUS="${COLLECT_GPUS:-0,1,2,3}"
MEM_FRACTION="${MEM_FRACTION:-0.30}"
SGLANG_EXTRA="${SGLANG_EXTRA:---attention-backend triton --sampling-backend pytorch}"
PY="${PY_BIN:-python}"
LOGDIR="$VIEWAGENT_ROOT/exps/collect/_logs"; mkdir -p "$LOGDIR"

if [ "$MODE" = stop ]; then
    exec $PY -m view_agent.eval.serve stop --port "$PORT"
fi

# 1. server (reused if already up)
DP=$(( $(tr ',' '\n' <<<"$COLLECT_GPUS" | wc -l) ))
# serve.py's positional model path must come LAST: everything after it is passed to
# sglang.launch_server verbatim (argparse.REMAINDER).
$PY -m view_agent.eval.serve --name "$SERVED_NAME" --gpus "$COLLECT_GPUS" --dp "$DP" \
    --port "$PORT" --mem-fraction-static "$MEM_FRACTION" --context-length 32768 \
    --log "$LOGDIR/sglang_$TAG.log" "$MODEL_PATH" $SGLANG_EXTRA

# 2. episodes
if [ "$MODE" = smoke ]; then
    exec $PY -m view_agent.eval --config "$CONFIG" "eval_tag=${TAG}_smoke" envs.0.n_envs=16 \
        run.max_concurrent_jobs=16
fi
# SHARDS>1: one client process per shard config (built with build_config --shards N), all
# writing into the same dump dir; the single-process client is CPU-bound past a few
# thousand episodes. PER_SHARD_JOBS bounds each client's in-flight episodes.
SHARDS="${SHARDS:-1}"; STAMP=$(date +%Y%m%d_%H%M%S)
if [ "$SHARDS" -gt 1 ]; then
    for i in $(seq 0 $((SHARDS-1))); do
        SC="${CONFIG%.yaml}_shard${i}of${SHARDS}.yaml"
        LOG="$LOGDIR/collect_${TAG}_shard${i}.$STAMP.log"
        setsid nohup $PY -m view_agent.eval --config "$SC" "eval_tag=$TAG" \
            "run.max_concurrent_jobs=${PER_SHARD_JOBS:-20}" "backends.openrouter.max_concurrency=${PER_SHARD_JOBS:-20}" \
            ${EXTRA_OVERRIDES:-} > "$LOG" 2>&1 < /dev/null &
        echo "shard $i running (pid $!); log: $LOG"
        sleep 2
    done
    exit 0
fi
LOG="$LOGDIR/collect_$TAG.$STAMP.log"
setsid nohup $PY -m view_agent.eval --config "$CONFIG" "eval_tag=$TAG" ${EXTRA_OVERRIDES:-} > "$LOG" 2>&1 < /dev/null &
echo "collection running in background (pid $!); log: $LOG"
