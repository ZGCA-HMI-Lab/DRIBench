#!/usr/bin/env bash
# Full parameter OFT + FSDP; activate dribench_oft first.
set -euo pipefail
OFT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$OFT_DIR/../.." && pwd)"
if [[ "${OFT_DIRECT_NETWORK:-0}" == 1 ]]; then
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
fi
if [[ "${1:-}" == --help ]]; then
  echo 'Usage: GPUS=0,1,2,3,4,5,6,7 BATCH_SIZE=4 GRAD_ACCUMULATION_STEPS=2 bash policy/openvla-oft/finetune_full_south.sh [--dry-run] [FullConfig options]'
  echo 'Set VLA_PATH, DATA_ROOT_DIR, RUN_ROOT_DIR, RUN_ID to override paths. Logs: FULL_LOG_ROOT (default logs/openvla_oft_full), or FULL_LOG_DIR for an exact directory.'
  echo 'Single-GPU smoke needs --cpu_offload True --grad_accumulation_steps 1.'
  echo 'Speed options: --sharding_strategy shard_grad_op --gradient_checkpointing True --num_workers 16; BS8 without checkpointing exhausted eight 80GiB GPUs.'
  exit 0
fi
DRY_RUN=0
if [[ "${1:-}" == --dry-run ]]; then DRY_RUN=1; shift; fi
LOG_DIR="${FULL_LOG_DIR:-${FULL_LOG_ROOT:-$ROOT_DIR/logs/openvla_oft_full}/${RUN_ID:-south_full_8gpu_bs4_acc2}/$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$}"
LOG_DIR="$(realpath -m -- "$LOG_DIR")"
if (( ! DRY_RUN )); then
  mkdir -p "$LOG_DIR/torchrun"
  exec > >(tee -a "$LOG_DIR/train.log") 2>&1
  finish_logging() {
    training_exit_code=$?
    trap - EXIT
    printf '\nTraining exit code: %s\n' "$training_exit_code"
    printf '%s\n' "$training_exit_code" > "$LOG_DIR/exit_code"
    exit "$training_exit_code"
  }
  trap finish_logging EXIT
  printf 'Logs: %s\nPython: %s\n' "$LOG_DIR" "$(command -v python)"
fi
if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
  IFS=',' read -ra GPU_LIST <<< "$GPUS"
  NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_LIST[@]}}"
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
BATCH_SIZE="${BATCH_SIZE:-4}"
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ && "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo 'GPU count and batch size must be positive integers' >&2; exit 2; }
GRAD_ACCUMULATION_STEPS="${GRAD_ACCUMULATION_STEPS:-$(( (64 + NPROC_PER_NODE * BATCH_SIZE - 1) / (NPROC_PER_NODE * BATCH_SIZE) ))}"
[[ "$GRAD_ACCUMULATION_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo 'Accumulation must be a positive integer' >&2; exit 2; }
export OPENVLA_ROBOT_PLATFORM=ALOHA TOKENIZERS_PARALLELISM=false TF_FORCE_GPU_ALLOW_GROWTH=true
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$OFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$OFT_DIR"
COMMAND=(python -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node "$NPROC_PER_NODE"
  --log-dir "$LOG_DIR/torchrun" --tee 3
  vla-scripts/finetune_full.py
  --vla_path "${VLA_PATH:-openvla/openvla-7b}"
  --data_root_dir "${DATA_ROOT_DIR:-$ROOT_DIR/data_lerobot/dribench_south_all}"
  --run_dir "${RUN_ROOT_DIR:-$ROOT_DIR/runs/openvla_oft_full}/${RUN_ID:-south_full_8gpu_bs4_acc2}"
  --batch_size "$BATCH_SIZE" --grad_accumulation_steps "$GRAD_ACCUMULATION_STEPS"
  --learning_rate 1e-5 --gradient_checkpointing True
  --max_steps 71944 --lr_warmup_steps 1000 --num_steps_before_decay 60000
  --save_freq 2000 --log_freq 10 "$@")
printf 'Mode: full parameter; effective batch (before CLI overrides): %s\n' "$((NPROC_PER_NODE * BATCH_SIZE * GRAD_ACCUMULATION_STEPS))"
printf 'CUDA_VISIBLE_DEVICES: %s\n' "${CUDA_VISIBLE_DEVICES:-all}"
printf '%q ' "${COMMAND[@]}"; printf '\n'
if (( DRY_RUN )); then exit 0; fi
printf '%q ' "${COMMAND[@]}" > "$LOG_DIR/command.txt"
printf '\n' >> "$LOG_DIR/command.txt"
"${COMMAND[@]}"
