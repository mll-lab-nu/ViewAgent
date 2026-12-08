#!/usr/bin/env bash
# One GraphRL phase on the 8-GPU box: GRPO (RL phase) or demonstration NLL (demo phase)
# with VAGEN's V1 trainer + our GraphRLTrainer. Every knob has an env-var default; extra
# Hydra overrides can be appended.
#
#   MODEL=~/runs/her_final_filtered PHASE=rl   TRAIN=exps/rl/configs/train_b602020.yaml bash run_rl.sh
#   MODEL=<ckpt hf dir>            PHASE=demo TRAIN=exps/rl/configs/demo_iter1.yaml   bash run_rl.sh
#
# Checkpoints: SAVE_FREQ (default 20) resumable checkpoints under $EXP/verl_checkpoints, KEEP_CKPTS kept;
# RESUME=auto (default) continues a killed run from the latest one; SAVE_BEST copies the best pass@k
# validation's HF weights to $EXP/verl_checkpoints/best_eval. Nothing is pushed to the Hugging Face Hub
# (not allowed: organization policy; HF_UPLOAD_FINAL / HF_UPLOAD_BEST are pinned False). Trajectories: $EXP/rollout_data_all.
set -euo pipefail
R=${R:-$PWD}; V=$R/VAGEN; VERL=$V/verl         # launch from the repo root
cd "$R"
[ -f "$R/.env" ] && { set -a; . "$R/.env"; set +a; }
export VIEWAGENT_ROOT=$R PYTHONPATH="$VERL:$V:$R${PYTHONPATH:+:$PYTHONPATH}"
PYV=${VAGEN_PY:-python}                 # interpreter with verl + sglang + vagen (.env VAGEN_PY when not the active env)
export PATH="$(dirname "$(command -v "$PYV")"):$PATH"   # tools next to the interpreter (ninja for SGLang JIT, hf, ...)
export NCCL_NVLS_ENABLE=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PHASE=${PHASE:-rl}                     # rl | demo
MODEL=${MODEL:?model path (HF dir)}
TRAIN=${TRAIN:?train env yaml}
HARNESS=${HARNESS:-ivp_history}          # ivp_history (multi-turn IVP, one row per turn) | no_concat (single-turn tasks: p2v, v2p)
# Env yamls under examples/ carry __ROOT__ for the repo root; resolve them into exps/rl/configs/ before use.
resolve_yaml() { if grep -q "__ROOT__" "$1" 2>/dev/null; then local out="$R/exps/rl/configs/resolved_$(basename "$1")"; mkdir -p "$R/exps/rl/configs"; sed "s#__ROOT__#$R#g" "$1" > "$out"; echo "$out"; else echo "$1"; fi; }
VAL=${VAL:-$R/exps/rl/configs/val_eval_test.yaml}   # eval + test every TEST_FREQ steps; best checkpoint by the eval split
TRAIN=$(resolve_yaml "$TRAIN"); VAL=$(resolve_yaml "$VAL")
NAME=${NAME:-graphrl_${PHASE}_$(date +%m%d_%H%M)}
EXP=${EXP:-$R/exps/rl/$NAME}; mkdir -p "$EXP"
GPUS=${GPUS:-8}
N=${N:-8}                              # rollouts per prompt (rl); 1 for demo
BATCH=${BATCH:-32}                     # prompts per step
MINI=${MINI:-32}                       # ppo_mini_batch_size (prompts)
STEPS=${STEPS:-0}                      # 0 = EPOCHS epochs of the seed list
EPOCHS=${EPOCHS:-1}                    # passes over the prompt list when STEPS=0 (pass@8 validation at every epoch end)
PASS8_N=${PASS8_N:-1}                  # 1 = plain VAGEN validation everywhere (pass@1, n=1); 8 = also pass@8 at epoch ends / last step
BEST_N=${BEST_N:-1}                    # validation that picks the best checkpoint (1 = the every-TEST_FREQ pass@1)
MAX_EPISODES=${MAX_EPISODES:-64}       # episodes in flight per agent-loop worker (8 workers -> 512); validation would otherwise fire 4,480 at once
TEST_FREQ=${TEST_FREQ:-20}
SAVE_FREQ=${SAVE_FREQ:-20}             # resumable checkpoints every N steps (+ always the last step); 0 = last only
[ "$SAVE_FREQ" -le 0 ] && SAVE_FREQ=1000000
KEEP_CKPTS=${KEEP_CKPTS:-1}            # resumable checkpoints kept on disk (~130 GB each with optimizer state); best_eval/ is kept separately
RESUME=${RESUME:-auto}                 # auto: continue from the latest checkpoint in $EXP if any; disable: from scratch
SAVE_BEST=${SAVE_BEST:-True}           # copy the HF weights of the best pass@k validation to $EXP/verl_checkpoints/best_eval
HF_UPLOAD_FINAL=False; HF_UPLOAD_BEST=False   # Hub uploads are not allowed (organization policy); env values are ignored
HF_NAME=${HF_NAME:-$NAME}              # Hub repo name (namespace = the token's user or HF_NAMESPACE)
LR=${LR:-1e-6}
if [ "$PHASE" = demo ]; then N=1; LR=${DEMO_LR:-1e-5}; TEST_FREQ=${TEST_FREQ:-0}; fi
mapfile -t BASE < <(grep -vE '^\s*(#|$)' "$V/vagen/configs/training_defaults.flags" | sed "s|\$V|$V|g")
EXTRA=()
# wandb when a key is present (.env WANDB_API_KEY): project viewagent, run = $NAME (= the checkpoint folder name; demo phase demo_$NAME)
LOGGER="['console']"; [ -n "${WANDB_API_KEY:-}" ] && LOGGER="['console','wandb']" && export WANDB_PROJECT=${WANDB_PROJECT:-viewagent}
# One epoch = floor(prompts / BATCH) steps. VAGEN's config defaults total_training_steps to 401,
# so it must be set explicitly, else verl never sees the last step (no final validation / save).
if [ "$STEPS" -le 0 ]; then
    STEPS=$("$PYV" - "$TRAIN" "$BATCH" "$EPOCHS" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])); n = sum(int(e.get("n_envs") or len(e.get("seed_list", []))) for e in cfg["envs"])
print(max(1, n // int(sys.argv[2])) * int(sys.argv[3]))
PY
)
    echo "[run_rl] $EPOCHS epoch(s) = $STEPS steps"
fi
EXTRA+=(trainer.total_training_steps="$STEPS")
[ -n "${HF_NAMESPACE:-}" ] && EXTRA+=(+trainer.v1.graphrl.hf_namespace="$HF_NAMESPACE")
"$PYV" -m view_agent.train.graphrl.rl.main \
    --config-path="$V/vagen/configs" --config-name=vagen_multiturn \
    hydra.searchpath="[file://$VERL/verl/trainer/config]" \
    data.custom_cls.path="$V/vagen/training/dataset.py" \
    "${BASE[@]}" \
    +env_registry.ScanNetIVPStructured=view_agent.envs.scannet.scannet_ivp.env.ScanNetIVPStructured \
    data.train_files="$TRAIN" \
    data.val_files="$VAL" \
    data.train_batch_size="$BATCH" \
    data.max_prompt_length=6144 \
    data.max_response_length=1536 \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.actor.optim.lr="$LR" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$MINI" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.n="$N" \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_UTIL:-0.5} \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    algorithm.adv_estimator=trajectory_grpo \
    algorithm.use_kl_in_reward=False \
    critic.enable=False \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=colocate_async \
    +trainer.v1.graphrl.demo_mode=$([ "$PHASE" = demo ] && echo True || echo False) \
    +trainer.v1.graphrl.pass8_n=$PASS8_N \
    +trainer.v1.graphrl.best_n=$BEST_N \
    +trainer.v1.graphrl.best_source=${BEST_SOURCE:-scannet_ivp_eval} \
    +trainer.v1.graphrl.bank.groups=${BANK_GROUPS:-0} \
    +trainer.v1.graphrl.bank.max_age=${BANK_AGE:-8} \
    +trainer.v1.graphrl.bank.max_uses=${BANK_USES:-2} \
    +trainer.v1.graphrl.save_best=$SAVE_BEST \
    +trainer.v1.graphrl.hf_upload_final=$HF_UPLOAD_FINAL \
    +trainer.v1.graphrl.hf_upload_best=$HF_UPLOAD_BEST \
    +trainer.v1.graphrl.hf_name="$HF_NAME" \
    +trainer.v1.graphrl.hf_repo="${HF_REPO:-viewagent}" \
    trainer.resume_mode=$RESUME \
    trainer.max_actor_ckpt_to_keep=$KEEP_CKPTS \
    trainer.save_best_actor=False \
    trainer.harness="$HARNESS" \
    trainer.n_gpus_per_node="$GPUS" \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.total_epochs="$EPOCHS" \
    +trainer.v1.graphrl.max_concurrent_episodes="$MAX_EPISODES" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.val_before_train=${VAL_BEFORE:-True} \
    trainer.logger="$LOGGER" \
    trainer.project_name="${WANDB_PROJECT:-viewagent}" \
    trainer.experiment_name="$([ "$PHASE" = demo ] && echo demo_)$NAME" \
    trainer.default_local_dir="$EXP/verl_checkpoints" \
    trainer.rollout_data_dir="$EXP/rollout_data" \
    trainer.validation_data_dir="$EXP/validation" \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    "${EXTRA[@]}" "$@" \
    2>&1 | tee "$EXP/run.log"
