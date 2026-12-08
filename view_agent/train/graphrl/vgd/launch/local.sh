#!/usr/bin/env bash
# Run the View Graph Distillation controller (controller.py) on this machine, detached, for one experiment config.
# Every VGD example (examples/scannet_main_method, ai2thor_main_method, habitat_gs_main_method) starts its runs
# through this script.
#
#   CONFIG=view_agent/train/graphrl/vgd/configs/scannet_main_method_local.yaml bash view_agent/train/graphrl/vgd/launch/local.sh
#   CONFIG=... bash local.sh --dry-run            # write <exp>/config.yaml and print the stage commands; runs nothing
#                                                   (no model, corpus or GPU needed)
#   CONFIG=... bash local.sh --status             # running or not, last lines of the controller log
#   CONFIG=... bash local.sh --stop               # stop the controller and every process it started (Ray, SGLang, SFT)
#   CONFIG=... bash local.sh key.path=value ...   # config overrides, e.g. rl.steps=2 (later ones win)
#   FG=1 ...        run in the foreground          SMOKE=1 ...   minimum-size end-to-end run, name <name>_smoke
#
# Resumable: rerun the same command after an interruption. Finished stages are skipped (their DONE.json), an RL stage
# resumes from its latest verl checkpoint. The run lives in <VGD_EXP_ROOT>/<experiment.name> (default exps/vgd/<name>);
# the controller log is <exp>/controller.log, the stage log <exp>/pipeline.log, the final model <exp>/FINAL.json.
#
# Environment (all optional except CONFIG; the repo's .env is read first, see .env.example):
#   CONFIG            experiment yaml (view_agent/train/graphrl/vgd/configs/*.yaml or any file that inherits them)
#   EXP_NAME          experiment.name override (default: the config's)
#   VGD_EXP_ROOT      experiment root (default exps/vgd)
#   VGD_BASE_MODEL    start model, an absolute local HF directory (default models/Qwen2.5-VL-7B-Instruct)
#   VGD_TRAIN_JSONL / VGD_DEV_JSONL / VGD_CLIENT_URL   data and render service (see each config)
#   VAGEN_PY          python of the training stack (verl / SGLang / VAGEN; the pinned env), default python3
#   VGD_PY            python that runs the controller (default VAGEN_PY)
#   LF_CLI            LLaMA-Factory command for the SFT stages (default: llamafactory-cli of the controller's env)
#   CUDA_VISIBLE_DEVICES  GPUs (default 0-7); STACK_CHECK_STRICT=1 stops on a stack that differs from requirements/
#   WANDB_API_KEY     W&B logging of every stage (console only without it)
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
cd "$R"
[ -f .env ] && { set -a; . ./.env; set +a; }
: "${CONFIG:?CONFIG=<experiment yaml>, e.g. view_agent/train/graphrl/vgd/configs/scannet_main_method_local.yaml}"
[ -f "$CONFIG" ] || { echo "no such config: $CONFIG" >&2; exit 2; }
export VAGEN_PY=${VAGEN_PY:-python3}
PY=${VGD_PY:-$VAGEN_PY}
export PYTHONPATH="$R:$R/VAGEN${PYTHONPATH:+:$PYTHONPATH}"

MODE=start; ARGS=()
for a in "$@"; do
  case "$a" in
    --dry-run) MODE=dry ;;
    --stop) MODE=stop ;;
    --status) MODE=status ;;
    -h|--help) sed -n '2,28p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
[ -n "${EXP_NAME:-}" ] && ARGS=("experiment.name=$EXP_NAME" "${ARGS[@]}")
if [ "${SMOKE:-0}" = 1 ]; then   # one node of 8 GPUs: batch sizes divisible by 8
  ARGS+=(schedule.iterations=1 rl.steps=2 rl.train_batch=8 rl.mini_batch=8 rl.micro_batch_per_gpu=1 rl.save_freq=2
         rl.test_freq=2 rl.val_before_train=false final_rl.steps=2 final_rl.save_freq=2 final_rl.test_freq=2
         sft.epochs=1 sft.global_batch=8 distill.planning.per_scene=5)
fi

# the experiment name and directory exactly as the controller resolves them (inheritance, ${VAR:-default}, overrides)
resolve() {   # resolve name|dir
  "$PY" - "$1" "$MODE" "$CONFIG" "${ARGS[@]}" <<'PYEOF'
import sys
from pathlib import Path
from view_agent.train.graphrl.vgd.controller import finalize_config, load_config
cfg = finalize_config(load_config(Path(sys.argv[3]), sys.argv[4:]), dry_run=sys.argv[2] == "dry")
print(cfg["experiment"][sys.argv[1]])
PYEOF
}
if [ "${SMOKE:-0}" = 1 ]; then ARGS+=("experiment.name=$(resolve name)_smoke"); fi
EXP=$(resolve dir)
NAME=$(basename "$EXP")
PIDF=$EXP/controller.pid
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

tree_pids() {   # the controller and every descendant (Ray raylet / workers, SGLang, torchrun, ...)
  local all=" $1 " frontier="$1" next p c
  while [ -n "$frontier" ]; do
    next=""
    for p in $frontier; do
      for c in $(pgrep -P "$p" 2>/dev/null); do all+="$c "; next+="$c "; done
    done
    frontier=$next
  done
  echo "$all"
}

case "$MODE" in
  status)
    if running; then echo "running: pid $(cat "$PIDF") ($EXP)"; else echo "not running ($EXP)"; fi
    [ -f "$EXP/FINAL.json" ] && echo "finished: $(cat "$EXP/FINAL.json")"
    [ -f "$EXP/pipeline.log" ] && tail -n "${TAIL:-15}" "$EXP/pipeline.log"
    exit 0 ;;
  stop)
    running || { echo "not running ($PIDF)"; exit 0; }
    pid=$(cat "$PIDF"); pids=$(tree_pids "$pid")
    echo "stopping controller $pid and $(wc -w <<<"$pids") processes"
    kill -TERM $pids 2>/dev/null || true
    for _ in $(seq 60); do
      sleep 2; alive=0
      for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
      [ $alive = 0 ] && break
    done
    for p in $pids; do kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null; done
    # Ray daemons re-parent to init: stop only those started for this run (VGD_RUN_TAG in their environment)
    for p in $(pgrep -u "$(id -u)" -f "ray/(core/src/ray/raylet/raylet|core/src/ray/gcs/gcs_server)" 2>/dev/null); do
      tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "VGD_RUN_TAG=$NAME" && kill -KILL "$p" 2>/dev/null || true
    done
    rm -f "$PIDF"; echo stopped; exit 0 ;;
esac

running && { echo "already running: pid $(cat "$PIDF") ($EXP)"; exit 1; }
mkdir -p "$EXP"
export VGD_RUN_TAG=$NAME
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export DISABLE_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export WANDB_DIR=$EXP RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray}
# the start model is a local directory (VGD_BASE_MODEL): no hub access needed; set 0 to allow it
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

# the training / evaluation stack (requirements/, view_agent/utils/stack_check.py); every RL stage checks it again
PS_ARGS=(); [ "${STACK_CHECK_STRICT:-0}" = 1 ] && PS_ARGS=(--strict)
PYTHONPATH="$R/VAGEN/verl:$PYTHONPATH" "$VAGEN_PY" -m view_agent.utils.stack_check "${PS_ARGS[@]}" \
  || { echo "stack mismatch (STACK_CHECK_STRICT=1)" >&2; exit 1; }

CMD=("$PY" -m view_agent.train.graphrl.vgd.controller --config "$CONFIG" "${ARGS[@]}")
if [ "$MODE" = dry ]; then
  exec "${CMD[@]}" --dry-run
fi
REV=$(git -C "$R" rev-parse --short HEAD 2>/dev/null || echo "-")
WB=off; [ -n "${WANDB_API_KEY:-}" ] && WB=on
{ echo "[launch $(date '+%F %T')] $REV ${CMD[*]}"; echo "[launch] wandb: $WB"; } >> "$EXP/controller.log"
if [ "${FG:-0}" = 1 ]; then
  echo $$ > "$PIDF"; exec "${CMD[@]}" >> "$EXP/controller.log" 2>&1
fi
nohup setsid "${CMD[@]}" >> "$EXP/controller.log" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "started pid $(cat "$PIDF"): $EXP (log: $EXP/controller.log)"
