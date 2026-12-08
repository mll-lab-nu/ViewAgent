#!/usr/bin/env bash
# pass@8 on the ScanNet eval split for ONE model using the whole box: render service on the
# last GPU, SGLang dp=7 on the other seven, 8 client shards. ~15 min for a 7-10 turn policy.
#
#   NAME=graph_b602020_filtered MODEL_PATH=~/runs/graph_b602020_filtered bash eval_one_model.sh
#
# Writes exps/collect/eval_pass8_<NAME>/ (re-graded strict by the current env code) and
# prints pass@1 / pass@8 by band at the end; stops the model server, leaves the render
# service up for the next model (services.py start reuses it).
set -uo pipefail
[ -d VAGEN ] && [ -d view_agent ] || { echo "run from the repo root" >&2; exit 1; }
R=$PWD
[ -f $R/.env ] && { set -a; . $R/.env; set +a; }
export VIEWAGENT_ROOT=$R PY_BIN=${VIEWAGENT_PY:-python} SGLANG_PY=${SGLANG_PY:-python}
export SCANNET_ROOT=${SCANNET_ROOT:-$R/data/viewagent_scannet/scans}   # HABITAT_PY from .env (habitat env interpreter)
: "${NAME:?}"; : "${MODEL_PATH:?}"; GPUS="${GPUS:-0,1,2,3,4,5,6,7}"; RENDER_GPU="${RENDER_GPU:-7}"; PORT="${PORT:-8311}"
# GPUS: the render service spans all 8 GPUs (~10 GB each), so SGLang serves on all 8 at MEM_FRACTION 0.7
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
log "render service on GPU $RENDER_GPU"
if [ -n "${EXTERNAL_RENDER:-}" ]; then     # opt-in: the render service runs elsewhere (e.g. another cluster node); client_url.txt points at it
  log "external render service: $(cat client_url.txt)"; curl -s -m 10 "$(cut -d';' -f1 client_url.txt)/health" | head -c 120; echo
else
curl -sf -m 5 http://127.0.0.1:10100/health >/dev/null && [ -s client_url.txt ] && log "render service already up" || \
    $PY_BIN -m view_agent.eval.services start --gpus $RENDER_GPU --corpora scannet --workers scannet=22 --replicas scannet=4 --no-reuse --proxy-ports scannet=10100 2>&1 | tail -2
curl -s -m 10 http://127.0.0.1:10100/health | head -c 120; echo
fi
log "serving $NAME on GPUs $GPUS + 8 client shards"
NAME=$NAME MODEL_PATH=$MODEL_PATH GPUS=$GPUS PORT=$PORT SHARDS=8 PER_SHARD_JOBS=${PER_SHARD_JOBS:-48} bash view_agent/train/graphrl/collect/run_eval_pass8.sh
sleep 60
D=exps/collect/eval_pass8_$NAME/scannet/tag_scannet_ivp_train
while pgrep -f "view_agent.eva[l] " >/dev/null; do echo "  $(date -u +%H:%M:%S) $NAME: $(find $D -name metrics.json 2>/dev/null | wc -l)/4480"; sleep 120; done
$PY_BIN -m view_agent.eval.serve stop --port $PORT 2>&1 | tail -1
# serve stop leaves SGLang's scheduler workers (and their GPU memory) behind; kill by interpreter path
SGL_A=sglang.launch_serve; SGL_B=r
for p in $(pgrep -f "$SGL_A$SGL_B"); do kill -9 $p 2>/dev/null; done
sleep 5; log "GPU after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
log "summary (strict)"
$PY_BIN view_agent/train/graphrl/eval/pass_at_k.py $NAME
export VIEWAGENT_PATH_REMAP=""
$PY_BIN -m view_agent.train.graphrl.sft_gen._common.pool_from_eval --dump exps/collect/eval_pass8_$NAME/scannet --jsonl data/viewagent15k_scannet/interactive_view_planning_eval.jsonl --policy-version eval_$NAME --out exps/pools/eval_pass8_$NAME.jsonl 2>&1 | tail -1
$PY_BIN view_agent/train/graphrl/eval/diag_eval.py exps/pools/eval_pass8_$NAME.jsonl 2>&1 | grep -v Warning
$PY_BIN view_agent/train/graphrl/eval/diag_reach.py exps/pools/eval_pass8_$NAME.jsonl 2>&1 | grep -v Warning
log "EVAL_DONE $NAME"
