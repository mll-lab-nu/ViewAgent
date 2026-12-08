#!/usr/bin/env bash
# After both SFT runs finish on the 8-GPU box: start
# the ScanNet render service on GPUs 6,7, serve base / her_final / her_final_filtered on
# GPU pairs, run pass@8 on the eval split for each, then summarise pass@1 / pass@8 / reach.
#
#   setsid nohup bash view_agent/train/graphrl/collect/eval_after_sft.sh > ~/eval_after_sft.log 2>&1 &
set -uo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd); cd $R; export VIEWAGENT_ROOT=$R
export PATH="$HOME/.local/bin:$PATH" HABITAT_PY=~/miniforge3/envs/habitat/bin/python SCANNET_ROOT=$R/data/viewagent_scannet/scans
export PY_BIN=~/venvs/viewagent/bin/python SGLANG_PY=~/venvs/sglang/bin/python
[ -f $R/.env ] && { set -a; . $R/.env; set +a; }
export PY_BIN=~/venvs/viewagent/bin/python HABITAT_PY=~/miniforge3/envs/habitat/bin/python VIEWAGENT_ROOT=$R   # .env values may be for other boxes
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

log "waiting for training to finish"
while pgrep -f "llamafactory/launcher.p[y]" >/dev/null; do sleep 30; done
for n in her_final her_final_filtered; do
    echo "$n: $(grep -aoE "train_runtime[^,}]*" ~/runs/$n/train.log | tail -1) $(grep -aE '\{.loss' ~/runs/$n/train.log | tail -1 | grep -oE 'loss.: [0-9.]+')"
    ls ~/runs/$n/*.safetensors >/dev/null 2>&1 || log "WARNING: no final weights in ~/runs/$n"
done

# final checkpoints are pulled to the local /data volume by pull_ckpts.sh (no HF upload)

log "render service on GPUs 6,7"
curl -sf -m 5 http://127.0.0.1:10100/health >/dev/null && [ -s client_url.txt ] && log "render service already up" || $PY_BIN -m view_agent.eval.services start --gpus 6,7 --corpora scannet --workers scannet=22 --replicas scannet=3 --no-reuse --proxy-ports scannet=10100 2>&1 | tail -3
cat client_url.txt; curl -s -m 10 http://127.0.0.1:10100/health | head -c 200; echo

log "serving + eval clients"
NAME=base               MODEL_PATH=~/models/Qwen3-VL-8B-Instruct GPUS=0,1 PORT=8311 bash view_agent/train/graphrl/collect/run_eval_pass8.sh
NAME=her_final          MODEL_PATH=~/runs/her_final              GPUS=2,3 PORT=8312 bash view_agent/train/graphrl/collect/run_eval_pass8.sh
NAME=her_final_filtered MODEL_PATH=~/runs/her_final_filtered     GPUS=4,5 PORT=8313 bash view_agent/train/graphrl/collect/run_eval_pass8.sh

log "waiting for eval clients"
sleep 60
while pgrep -f "view_agent.eva[l] " >/dev/null; do
    for n in base her_final her_final_filtered; do
        D=exps/collect/eval_pass8_$n/scannet/tag_scannet_ivp_train
        echo "  $n: $(find $D -name metrics.json 2>/dev/null | wc -l)/4480"
    done
    sleep 300
done

log "summary"
export VIEWAGENT_PATH_REMAP=""
for n in base her_final her_final_filtered; do
    $PY_BIN -m view_agent.train.graphrl.sft_gen._common.pool_from_eval --dump exps/collect/eval_pass8_$n/scannet \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_eval.jsonl --policy-version eval_$n --out exps/pools/eval_pass8_$n.jsonl | tail -1
done
$PY_BIN - <<'EOF' | tee ~/eval_summary.txt
import json, collections
from pathlib import Path
from view_agent.train.graphrl.sft_gen._common.pool import read_pool, group_by_prompt
from view_agent.train.graphrl.sft_gen._common.nav import within_threshold
from view_agent.train.graphrl.sft_gen.graph.build import band_of
rows=[json.loads(l) for l in open('data/viewagent15k_scannet/interactive_view_planning_eval.jsonl')]
print(f"{'model':20s} {'eps':>5} {'pass@1':>7} {'pass@8':>7} {'reach@8':>8} {'submit%':>8} {'avg_turns':>9}  pass@8 short/medium/long")
for n in ("base","her_final","her_final_filtered"):
    p=Path(f'exps/pools/eval_pass8_{n}.jsonl')
    if not p.exists(): continue
    eps=list(read_pool(p)); g=group_by_prompt(eps)
    p1=sum(e.success for e in eps)/len(eps); p8=sum(any(e.success for e in v) for v in g.values())/len(g)
    reach=sum(any(any(within_threshold(x,e.target_pose) for x in e.poses) for e in v) for v in g.values())/len(g)
    sub=sum(e.submitted for e in eps)/len(eps); turns=sum(len(e.turns) for e in eps)/len(eps)
    band=collections.defaultdict(lambda:[0,0])
    for idx,v in g.items():
        b=band_of(rows[idx]['view_distance']); band[b][0]+=1; band[b][1]+=any(e.success for e in v)
    bs=" / ".join(f"{band[b][1]/band[b][0]:.1%}" if band[b][0] else "-" for b in ("short","medium","long"))
    print(f"{n:20s} {len(eps):5d} {p1:7.2%} {p8:7.2%} {reach:8.1%} {sub:8.1%} {turns:9.2f}  {bs}")
EOF
log "EVAL_DONE"
