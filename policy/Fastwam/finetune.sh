#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/south_env.sh"
if [[ $# -lt 2 ]]; then
    echo "Usage: bash $0 {check|sample|stats|text|train} GPU_IDS [HYDRA_OVERRIDES...]" >&2
    exit 2
fi
mode=$1
export CUDA_VISIBLE_DEVICES=$2
shift 2
cd "$fastwam_dir"
case "$mode" in
    check|sample|stats)
        exec "$python_bin" scripts/south_data.py "$mode" "$@" ;;
    text)
        "$python_bin" scripts/south_data.py check "$@"
        exec "$python_bin" scripts/precompute_text_embeds.py task=robotwin_south +overwrite=false "$@" ;;
    train)
        "$python_bin" scripts/south_data.py check "$@"
        gpu_ids="${CUDA_VISIBLE_DEVICES//,/ }"
        read -r -a gpu_list <<< "$gpu_ids"
        if [[ ${#gpu_list[@]} -eq 1 && ${FASTWAM_USE_DEEPSPEED:-0} != 1 ]]; then
            exec "$python_bin" scripts/train.py task=robotwin_south "$@"
        fi
        exec bash scripts/train_zero1.sh "${#gpu_list[@]}" task=robotwin_south "$@" ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
