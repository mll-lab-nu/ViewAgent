#!/usr/bin/env bash
# Launch one LLaMA-Factory SFT run (llamafactory-cli of the active env, or LF_CLI from .env).
#
#   bash launch_sft.sh her_final          0,1 29501
#   bash launch_sft.sh her_final_filtered 2,3 29502
#
# Dataset dirs: exps/sft/<name>_k1024 (dataset_info.json + <name>.json); outputs: exps/sft_runs/<name>.
# DATASET / DATASET_DIR override the dataset when the run name differs from it (e.g. the same data trained from base).
# (train.log, sft.yaml, checkpoint-*, final weights). GRAD_ACCUM (default 4) x #GPUs x 1 = rows per
# update; keep it at 16 rows: 4 GPUs -> 4, 8 GPUs -> 2, 2 GPUs -> 8.
set -euo pipefail
NAME="${1:?dataset name}"; GPUS="${2:?gpu ids}"; PORT="${3:-29500}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=${R:-$PWD}                                   # repo root (launch from it); outputs live under exps/
OUT=${OUT:-$R/exps/sft_runs/$NAME}; mkdir -p "$OUT"
DATASET_DIR=${DATASET_DIR:-$R/exps/sft/${NAME}_k${K:-1024}}
DATASET=${DATASET:-$NAME}                                # dataset key in dataset_info.json (default: the run name)
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}    # HF id or local dir (.env BASE_MODEL)
LF_CLI=${LF_CLI:-llamafactory-cli}                    # from `pip install -e LLaMA-Factory` (submodule) in the active env, or .env LF_CLI
export PATH="$(dirname "$(command -v "$LF_CLI")"):$PATH"
CFG="$OUT/sft.yaml"
sed -e "s#__DATASET__#$DATASET#" -e "s#__DATASET_DIR__#$DATASET_DIR#" -e "s#__OUTPUT_DIR__#$OUT#" \
    -e "s#__BASE_MODEL__#$BASE_MODEL#" -e "s#__ROOT__#$R#" -e "s#__DS_CONFIG__#$R/LLaMA-Factory/examples/deepspeed/ds_z3_config.json#" "$HERE/lf_sft.yaml" > "$CFG"
NPROC=$(( $(tr ',' '\n' <<<"$GPUS" | wc -l) ))
GA="${GRAD_ACCUM:-$(( 16 / NPROC ))}"
sed -i "s#^gradient_accumulation_steps: .*#gradient_accumulation_steps: $GA#" "$CFG"
# STEPS overrides the update budget (default 510 in lf_sft.yaml); use it for small datasets.
[ -n "${STEPS:-}" ] && sed -i "s#^max_steps: .*#max_steps: $STEPS#" "$CFG"
# SAVE_STEPS keeps a weights-only checkpoint every N updates (all kept), e.g. one per epoch for an epoch sweep;
# VAL_SIZE holds out that fraction of the dataset and reports its loss at the same cadence (eval_loss in train.log).
if [ -n "${SAVE_STEPS:-}" ]; then
    sed -i -e "s#^save_steps: .*#save_steps: $SAVE_STEPS#" -e "s#^save_total_limit: .*#save_total_limit: 100#" "$CFG"
fi
if [ -n "${VAL_SIZE:-}" ]; then
    printf 'val_size: %s\neval_strategy: steps\neval_steps: %s\nper_device_eval_batch_size: 1\n' "$VAL_SIZE" "${SAVE_STEPS:-${STEPS:-510}}" >> "$CFG"
fi
# FINETUNING_TYPE=lora trains a LoRA adapter instead of full weights (default: full, as in lf_sft.yaml):
# LORA_RANK (16), LORA_ALPHA (2 x rank), LORA_TARGET (all linear layers of the LLM). Merge the adapter before serving:
#   llamafactory-cli export (model_name_or_path=<start>, adapter_name_or_path=<run>, template=qwen3_vl_nothink, export_dir=...).
# LR overrides learning_rate (default 1e-5 in lf_sft.yaml; LoRA usually wants ~1e-4).
if [ "${FINETUNING_TYPE:-full}" = lora ]; then
    R_=${LORA_RANK:-16}
    sed -i "s#^finetuning_type: .*#finetuning_type: lora#" "$CFG"
    printf 'lora_rank: %s\nlora_alpha: %s\nlora_dropout: 0.0\nlora_target: %s\n' "$R_" "${LORA_ALPHA:-$((2 * R_))}" "${LORA_TARGET:-all}" >> "$CFG"
fi
[ -n "${LR:-}" ] && sed -i "s#^learning_rate: .*#learning_rate: $LR#" "$CFG"
[ -n "${SEED:-}" ] && sed -i "s#^seed: .*#seed: $SEED#" "$CFG"          # training seed (default 0 in lf_sft.yaml)
# MASK_REASONING=true: the <reasoning> content of every response is masked from the loss (GRAIL: model-owned reasoning;
# LLaMA-Factory fork data arg mask_reasoning_span). Default off.
[ "${MASK_REASONING:-false}" = true ] && echo "mask_reasoning_span: true" >> "$CFG"
# FREEZE_VISION=false also trains the vision tower and the multimodal projector (default: both frozen, as in lf_sft.yaml).
if [ "${FREEZE_VISION:-true}" = false ]; then
    sed -i -e "s#^freeze_vision_tower: .*#freeze_vision_tower: false#" -e "s#^freeze_multi_modal_projector: .*#freeze_multi_modal_projector: false#" "$CFG"
fi
# MODEL overrides the starting weights (default: the base model in lf_sft.yaml). The loop's SFT
# stages start from the RL checkpoint of the previous epoch, e.g. MODEL=<exp>/verl_checkpoints/global_step_N/actor/huggingface.
[ -n "${MODEL:-}" ] && sed -i "s#^model_name_or_path: .*#model_name_or_path: $MODEL#" "$CFG"
# wandb for the SFT runs too when a key is present (project viewagent, run name = sft_<dataset>)
if [ -n "${WANDB_API_KEY:-}" ]; then
    sed -i "s#^report_to: .*#report_to: wandb#" "$CFG"; echo "run_name: $NAME" >> "$CFG"; export WANDB_PROJECT=${WANDB_PROJECT:-viewagent}
fi
# RESUME=1 continues from the latest checkpoint-*/ in the output dir (LLaMA-Factory resume_from_checkpoint).
if [ "${RESUME:-0}" = 1 ]; then
    LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
    if [ -n "$LAST" ]; then
        sed -i "s#^overwrite_output_dir: .*#overwrite_output_dir: false#" "$CFG"
        echo "resume_from_checkpoint: $LAST" >> "$CFG"
        echo "resuming from $LAST"
    fi
fi
export CUDA_VISIBLE_DEVICES="$GPUS" MASTER_PORT="$PORT" FORCE_TORCHRUN=1 NPROC_PER_NODE=$NPROC
export TOKENIZERS_PARALLELISM=false DS_SKIP_CUDA_CHECK=1 DS_BUILD_OPS=0
# The DL AMI puts /usr/local/cuda/lib64 on LD_LIBRARY_PATH; its cuDNN shadows the wheel's
# and conv3d (the vision patch embed) dies with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED.
unset LD_LIBRARY_PATH
# SF Compute / other VMs: NVLink SHARP multicast (NVLS) cannot be bound without Fabric
# Manager and NCCL dies with "unhandled cuda error"; plain NVLink P2P still works.
export NCCL_NVLS_ENABLE=0
setsid nohup "$LF_CLI" train "$CFG" > "$OUT/train.log" 2>&1 < /dev/null &
echo "$NAME on GPUs $GPUS (pid $!) -> $OUT/train.log"
