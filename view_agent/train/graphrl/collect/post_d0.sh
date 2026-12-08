#!/usr/bin/env bash
# After a D0 collection: pool -> graph headroom -> both demo sets (K each) -> spot-check tables.
# The regret sample (single-process planner, slow) runs as a separate background job.
#
#   bash view_agent/train/graphrl/collect/post_d0.sh [TAG] [K] [WORKERS] [REGRET_PROMPTS]
#
# Outputs: exps/pools/<TAG>.jsonl, exps/pools/<TAG>_headroom.json(l),
#          exps/pools/<TAG>_headroom_regret<N>.json, exps/sft/<TAG>_{baseline,graph}_k<K>/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
[ -f "$REPO_ROOT/.env" ] && { set -a; . "$REPO_ROOT/.env"; set +a; }
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO_ROOT}"
cd "$VIEWAGENT_ROOT"
TAG="${1:-d0_scannet_half_pass8}"; K="${2:-1024}"; WORKERS="${3:-32}"; REGRET_PROMPTS="${4:-30}"
PY="${PY_BIN:-python}"
JSONL=data/viewagent15k_scannet/interactive_view_planning_train.jsonl
POOL=exps/pools/$TAG.jsonl
LOGDIR=exps/collect/_logs; mkdir -p "$LOGDIR" exps/pools exps/sft
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ ! -s "$POOL" ]; then
    log "pool <- exps/collect/$TAG/scannet"
    $PY -m view_agent.train.graphrl.sft_gen._common.pool_from_eval --dump exps/collect/$TAG/scannet --jsonl $JSONL --policy-version d0 --out $POOL
else
    log "pool exists: $POOL"
fi

log "regret sample ($REGRET_PROMPTS prompts) in the background"
setsid nohup $PY -m view_agent.train.graphrl.sft_gen.graph.headroom --pool $POOL --regret --regret-prompts "$REGRET_PROMPTS" \
    > exps/pools/${TAG}_headroom_regret${REGRET_PROMPTS}.json 2> "$LOGDIR/headroom_regret.err" < /dev/null &

log "headroom (graph stats on every prompt)"
$PY -m view_agent.train.graphrl.sft_gen.graph.headroom --pool $POOL --out exps/pools/${TAG}_headroom.jsonl > exps/pools/${TAG}_headroom.json
$PY - <<EOF
import json; d=json.load(open("exps/pools/${TAG}_headroom.json")); d.pop("max_saving_hist", None); print(json.dumps(d))
EOF

for M in baseline graph; do
    OUT=exps/sft/${TAG}_${M}_k${K}
    log "builder $M -> $OUT"
    $PY -m view_agent.train.graphrl.sft_gen.graph.build --pool $POOL --jsonl $JSONL --method $M --k $K --workers $WORKERS --out $OUT | tail -40
    $PY -m view_agent.train.graphrl.eval.spotcheck --sft $OUT --n 50
done
log "done"
