#!/usr/bin/env bash
# One RL stage of View Graph Distillation (VAGEN + verl), Table 17 of the paper.
#
#   MODEL=<hf dir> OUT=<stage dir> TRAIN=<train env yaml> VAL=<val env yaml> STEPS=60 \
#   NNODES=2 GPUS_PER_NODE=8 bash launch/rl.sh [extra hydra overrides]
#
# ALGO=ppo  (default): GAE (VAGEN default_gae == gae under concat: one row per episode), critic
#           on, actor lr 1e-6, critic lr 1e-5, train batch 128, mini 128, micro 2/GPU (actor
#           and critic), FSDP param+optimizer offload, gradient checkpointing, critic warmup 0,
#           SGLang async rollout, 32768 batched tokens, mem 0.6, TP 1, max prompt 4000 /
#           response 10000, n=1, kl 0.
# ALGO=grpo: Direct GRPO (filter): GRPO advantages, no critic, n=4 rollouts per prompt,
#           reward-variance filter (VAGEN reward_variance_top_p, top_p 0.9).
# Harness: VAGEN concat (the paper-era protocol), envs from the yaml (ScanNetIVP for
# validation; RecordingScanNetIVP -- registered here -- for the training rollouts).
# Multi-node: start the Ray cluster first and export RAY_ADDRESS (verl joins it);
# NNODES x GPUS_PER_NODE must match the cluster.
# AGENT_WORKERS (default 8): verl's agent loop splits BATCH x N rollouts into equal chunks, one
# per worker, so it must divide BATCH x N (the controller sets it).
# FlashAttention: verl loads the PPO critic with attn_implementation=flash_attention_2 (hard-coded).
# Without the flash-attn package transformers falls back to the `kernels` hub build
# (kernels-community/flash-attn2), which fails under HF_HUB_OFFLINE=1.
# SGLANG_ATTN (default fa3): SGLang's attention backend for the rollout. verl picks flashinfer for
# sglang >= 0.5.12 (FA3 CUDA-graph capture is broken there; we run eager), and with flashinfer the
# rollout distribution of Qwen2.5-VL-7B (GQA group 7) disagrees with the FSDP actor: rollout-vs-actor
# token KL 0.074, prob diff max 0.75 (the 3B, group 8: 0.002). fa3: KL 0.0011, triton 0.0023
# (7B, 1 PPO step, batch 16; 2026-11-13). Set SGLANG_ATTN= (empty) to keep verl's choice.
set -euo pipefail
R=${VGD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}
V=$R/VAGEN
VERL=${VERL:-$V/verl}
[ -f "$VERL/verl/trainer/config/ppo_trainer.yaml" ] || { echo "verl not found at $VERL (git -C $V submodule update --init verl)" >&2; exit 1; }
[ -f "$R/.env" ] && { set -a; . "$R/.env"; set +a; }
export VIEWAGENT_ROOT=$R PYTHONPATH="$VERL:$V:$R${PYTHONPATH:+:$PYTHONPATH}"
PYV=${VAGEN_PY:-python3}
# Log this stage's stack against the fixed versions (view_agent/utils/stack_check.py, requirements/);
# STACK_CHECK_STRICT=1 makes a mismatch fatal.
PS_ARGS=(); [ "${STACK_CHECK_STRICT:-0}" = 1 ] && PS_ARGS=(--strict)
"$PYV" -m view_agent.utils.stack_check "${PS_ARGS[@]}" || { echo "stack mismatch (STACK_CHECK_STRICT=1)" >&2; exit 1; }
export PATH="$(dirname "$(command -v "$PYV")"):$PATH"
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0} TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export RENDER_TLS_NO_VERIFY=${RENDER_TLS_NO_VERIFY:-1}

MODEL=${MODEL:?model dir}; OUT=${OUT:?stage dir}; TRAIN=${TRAIN:?train env yaml}; VAL=${VAL:?val env yaml}
ALGO=${ALGO:-ppo}
STEPS=${STEPS:-60}
NNODES=${NNODES:-2}; GPUS_PER_NODE=${GPUS_PER_NODE:-8}
BATCH=${BATCH:-128}; MINI=${MINI:-128}; MICRO=${MICRO:-2}
ACTOR_LR=${ACTOR_LR:-1e-6}; CRITIC_LR=${CRITIC_LR:-1e-5}
MAX_PROMPT=${MAX_PROMPT:-4000}; MAX_RESPONSE=${MAX_RESPONSE:-10000}
SAVE_FREQ=${SAVE_FREQ:-20}; TEST_FREQ=${TEST_FREQ:-20}; VAL_BEFORE=${VAL_BEFORE:-True}
SAVE_BEST=${SAVE_BEST:-False}           # VAGEN best_actor: verl's retention (max_actor_ckpt_to_keep=1) prunes it at
                                        # the next periodic save; the controller selects with ckpt_keeper instead
GPU_UTIL=${GPU_UTIL:-0.6}; BATCHED_TOKENS=${BATCHED_TOKENS:-32768}; AGENT_WORKERS=${AGENT_WORKERS:-8}
SGLANG_ATTN=${SGLANG_ATTN-fa3}
ATTN_ARGS=(); [ -n "$SGLANG_ATTN" ] && ATTN_ARGS=("+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=$SGLANG_ATTN")
PROJECT=${PROJECT:-vgd}; NAME=${NAME:-$(basename "$OUT")}
mkdir -p "$OUT"

case "$ALGO" in
  ppo)  N=${N:-1}; ALGO_ARGS=(algorithm.adv_estimator=default_gae critic.enable=True "critic.model.path=$MODEL"
                              critic.optim.lr="$CRITIC_LR" critic.ppo_micro_batch_size_per_gpu="$MICRO"
                              critic.fsdp.param_offload=True critic.fsdp.optimizer_offload=True
                              critic.model.enable_gradient_checkpointing=True filter.enable=False) ;;
  grpo) N=${N:-4}; ALGO_ARGS=(algorithm.adv_estimator=grpo critic.enable=False
                              filter.enable=True filter.name=reward_variance_top_p "filter.filter_kwargs.top_p=${FILTER_TOP_P:-0.9}") ;;
  *) echo "ALGO must be ppo or grpo" >&2; exit 1 ;;
esac

mapfile -t BASE < <(grep -vE '^\s*(#|$)' "$V/vagen/configs/training_defaults.flags" | sed "s|\$V|$V|g")
LOGGER="['console']"; [ -n "${WANDB_API_KEY:-}" ] && LOGGER="['console','wandb']"
RESUME=${RESUME:-auto}

# The trainer runs under early_stop_run.sh: it tees to run.log and, when ckpt_keeper writes
# EARLY_STOP.json (final_rl.plateau_patience_steps; final RL only), stops the trainer after that
# step's checkpoint and exits 0. Without a request it returns the trainer's exit code.
exec bash "$(dirname "${BASH_SOURCE[0]}")/early_stop_run.sh" "$OUT/EARLY_STOP.json" \
    "$OUT/verl_checkpoints/latest_checkpointed_iteration.txt" "$OUT/run.log" -- \
  "$PYV" -m vagen.training.main \
    --config-path="$V/vagen/configs" --config-name=vagen_multiturn \
    hydra.searchpath="[file://$VERL/verl/trainer/config]" \
    data.custom_cls.path="$V/vagen/training/dataset.py" \
    "${BASE[@]}" \
    +env_registry.ScanNetIVP=view_agent.envs.scannet.scannet_ivp.env.ScanNetIVP \
    +env_registry.ScanNetIVPRecord=view_agent.train.graphrl.vgd.record_env.RecordingScanNetIVP \
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$PYTHONPATH'" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.RENDER_TLS_NO_VERIFY='$RENDER_TLS_NO_VERIFY'" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.RENDER_ROUTE_POLICY='${RENDER_ROUTE_POLICY:-least_inflight}'" \
    data.train_files="$TRAIN" data.val_files="$VAL" \
    data.train_batch_size="$BATCH" data.max_prompt_length="$MAX_PROMPT" data.max_response_length="$MAX_RESPONSE" \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr="$ACTOR_LR" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$MINI" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$MICRO" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$MICRO" \
    actor_rollout_ref.rollout.name=sglang actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="$N" \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_UTIL" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$BATCHED_TOKENS" \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    "${ATTN_ARGS[@]}" \
    actor_rollout_ref.rollout.agent.num_workers="$AGENT_WORKERS" \
    algorithm.kl_ctrl.kl_coef=0.0 \
    "${ALGO_ARGS[@]}" \
    trainer.harness=concat \
    trainer.critic_warmup=0 \
    trainer.nnodes="$NNODES" trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.total_training_steps="$STEPS" \
    trainer.save_freq="$SAVE_FREQ" trainer.test_freq="$TEST_FREQ" trainer.val_before_train="$VAL_BEFORE" \
    trainer.save_best_actor="$SAVE_BEST" \
    trainer.max_actor_ckpt_to_keep=1 trainer.max_critic_ckpt_to_keep=1 \
    trainer.resume_mode="$RESUME" \
    trainer.logger="$LOGGER" trainer.project_name="$PROJECT" trainer.experiment_name="$NAME" \
    trainer.default_local_dir="$OUT/verl_checkpoints" \
    trainer.rollout_data_dir="$OUT/rollout_data" \
    trainer.validation_data_dir="$OUT/validation" \
    actor_rollout_ref.actor.checkpoint.save_contents="['model','hf_model','optimizer','extra']" \
    "$@" \
    huggingface_hub.hf_save_freq=null   # last, so no caller can turn on VAGEN's Hub upload: uploads are not allowed
