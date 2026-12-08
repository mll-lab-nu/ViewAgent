#!/usr/bin/env bash
# The rl -> sft -> rl -> sft -> rl loop on the box, each phase a run_rl.sh launch that
# hands its HF checkpoint to the next. Demos for each SFT round come from the RL epoch
# just finished (rollout_data_all -> pool -> demos.py with that round's band stage).
#
#   MODEL0=~/runs/<best sft>  NAME=loop1  ALGO=her_cur_graph  bash loop.sh
#
# Resumable: a phase whose checkpoint already exists is skipped. Stages (user, 2026-09-22):
# initial SFT 80/10/10 (done outside), round 1 demos 10/80/10, round 2 demos 10/10/80.
set -uo pipefail
R=${R:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}; cd "$R"
[ -f "$R/.env" ] && { set -a; . "$R/.env"; set +a; }
export VIEWAGENT_ROOT=$R VIEWAGENT_PATH_REMAP= PYTHONPATH="$R/VAGEN/verl:$R/VAGEN:$R"
MODEL0=${MODEL0:?initial checkpoint (HF dir)}
NAME=${NAME:-loop_$(date +%m%d_%H%M)}
ROOT=$R/exps/rl/$NAME; mkdir -p "$ROOT"
STAGES=(${STAGES:-10,80,10 10,10,80})     # band weights of the demo rounds
K=${K:-1024}; ALGO=${ALGO:-her_cur_graph}   # sft_gen algorithm for the demo rounds (ablations: her_cur, her, graph, nemi)
RL_STEPS=${RL_STEPS:-0}                   # 0 = one epoch (steps_per_epoch = prompts / BATCH)
FINAL_STEPS=${FINAL_STEPS:-0}
TRAIN=${TRAIN:-$R/exps/rl/configs/train_uniform_n2281.yaml}   # whole D0 half, unweighted
JSONL=$R/data/viewagent15k_scannet/interactive_view_planning_train.jsonl
RL=$R/view_agent/train/graphrl/rl
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$ROOT/loop.log"; }
latest_hf() { ls -d "$1"/verl_checkpoints/global_step_*/actor/huggingface 2>/dev/null | sort -t_ -k3 -n | tail -1; }
run_phase() {  # run_phase <phase> <name> <model> <train yaml> [extra env]
    local phase=$1 name=$2 model=$3 train=$4; shift 4
    local exp=$ROOT/$name
    if [ -n "$(latest_hf "$exp")" ]; then log "$name: checkpoint exists, skipping"; return 0; fi
    log "$name: $phase from $model"
    env PHASE=$phase MODEL=$model TRAIN=$train NAME=$name EXP=$exp "$@" bash "$RL/run_rl.sh" > "$exp.log" 2>&1
    [ -n "$(latest_hf "$exp")" ] || { log "$name FAILED (no checkpoint); see $exp.log"; return 1; }
}
CUR=$MODEL0
r=0
for stage in "${STAGES[@]}"; do
    r=$((r + 1))
    run_phase rl rl_r$r "$CUR" "$TRAIN" STEPS=$RL_STEPS BATCH=${BATCH:-32} N=8 MINI=${MINI:-32} || exit 1
    CKPT=$(latest_hf "$ROOT/rl_r$r")
    if [ ! -f "$ROOT/demos_r$r/demo.yaml" ]; then
        log "demos_r$r: pool + demos (algo $ALGO, bands $stage)"
        python -m view_agent.train.graphrl.sft_gen._common.pool_from_rl --dump "$ROOT/rl_r$r/rollout_data_all" --jsonl "$JSONL" \
            --policy-version rl_r$r --out "$ROOT/pool_r$r.jsonl" --root "$R" 2>&1 | grep -v Warning | tail -1 | tee -a "$ROOT/loop.log"
        python -m view_agent.train.graphrl.rl.demos --algo "$ALGO" --pool "$ROOT/pool_r$r.jsonl" --jsonl "$JSONL" --k "$K" --bands "$stage" \
            --group-by scene --goal-cap 8 --workers ${WORKERS:-16} \
            --out "$ROOT/demos_r$r" --root "$R" --local-root "$R" --client-url-file "$R/client_url.txt" --render-token "${RENDER_SERVICE_TOKEN:-}" --path-remap "${VIEWAGENT_PATH_REMAP:-}" 2>&1 | grep -v Warning | tail -12 | tee -a "$ROOT/loop.log"
    fi
    run_phase demo demo_r$r "$CKPT" "$ROOT/demos_r$r/demo.yaml" BATCH=${DEMO_BATCH:-32} MINI=${DEMO_BATCH:-32} TEST_FREQ=0 || exit 1
    CUR=$(latest_hf "$ROOT/demo_r$r")
done
run_phase rl rl_final "$CUR" "$TRAIN" STEPS=$FINAL_STEPS BATCH=${BATCH:-32} N=8 MINI=${MINI:-32}
log "LOOP_DONE $(latest_hf "$ROOT/rl_final")"
