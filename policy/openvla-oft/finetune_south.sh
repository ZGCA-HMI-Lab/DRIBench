#!/usr/bin/env bash
# Activate dribench_oft before running. Extra arguments override training defaults.
set -euo pipefail
OFT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$OFT_DIR/../.." && pwd)"
if [[ "${OFT_DIRECT_NETWORK:-0}" == 1 ]]; then
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
fi
if [[ "${1:-}" == --help ]]; then
  cat <<'HELP'
Usage: [GPUS=0,1 NPROC_PER_NODE=2 BATCH_SIZE=2 GRAD_ACCUMULATION_STEPS=4] bash policy/openvla-oft/finetune_south.sh [--dry-run] [finetune.py options]
Environment: VLA_PATH (local base path or HF ID), DATA_ROOT_DIR, RUN_ROOT_DIR,
RUN_ID, WANDB_MODE (default offline), WANDB_ENTITY, WANDB_PROJECT.
Default effective batch is at least 16. No training starts with --dry-run.
Example smoke: RUN_ID=south_oft_smoke bash policy/openvla-oft/finetune_south.sh --max_steps 2 --save_freq 1
HELP
  exit 0
fi
DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
  IFS=',' read -ra GPU_LIST <<< "$GPUS"
  NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_LIST[@]}}"
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ && "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo 'GPU count and batch size must be positive integers' >&2; exit 2; }
GRAD_ACCUMULATION_STEPS="${GRAD_ACCUMULATION_STEPS:-$(( (16 + NPROC_PER_NODE * BATCH_SIZE - 1) / (NPROC_PER_NODE * BATCH_SIZE) ))}"
[[ "$GRAD_ACCUMULATION_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo 'Gradient accumulation must be a positive integer' >&2; exit 2; }
export OPENVLA_ROBOT_PLATFORM=ALOHA
export TOKENIZERS_PARALLELISM=false
export TF_FORCE_GPU_ALLOW_GROWTH=true
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONPATH="$OFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$OFT_DIR"
COMMAND=(python -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node "$NPROC_PER_NODE"
  vla-scripts/finetune.py
  --vla_path "${VLA_PATH:-openvla/openvla-7b}"
  --dataset_format lerobot
  --data_root_dir "${DATA_ROOT_DIR:-$ROOT_DIR/data_lerobot/dribench_south_all}"
  --lerobot_repo_id local/dribench_south_all --dataset_name aloha_robotwin_south_all
  --run_root_dir "${RUN_ROOT_DIR:-$OFT_DIR/checkpoints}"
  --run_id_override "${RUN_ID:-south_oft}"
  --use_l1_regression True --use_diffusion False --use_film True
  --num_images_in_input 3 --use_proprio True --use_val_set False
  --batch_size "$BATCH_SIZE" --grad_accumulation_steps "$GRAD_ACCUMULATION_STEPS"
  --learning_rate 5e-4 --lr_warmup_steps 1000 --num_steps_before_decay 15000
  --max_steps 20000 --save_freq 2000 --save_latest_checkpoint_only False
  --merge_lora_during_training False --image_aug True --lora_rank 32
  --wandb_project "${WANDB_PROJECT:-robotwin-oft}")
if [[ -n "${WANDB_ENTITY:-}" ]]; then COMMAND+=(--wandb_entity "$WANDB_ENTITY"); fi
COMMAND+=("$@")
printf 'Effective batch (before CLI overrides): %s\n' "$((NPROC_PER_NODE * BATCH_SIZE * GRAD_ACCUMULATION_STEPS))"
printf '%q ' "${COMMAND[@]}"; printf '\n'
if (( DRY_RUN )); then exit 0; fi
exec "${COMMAND[@]}"
