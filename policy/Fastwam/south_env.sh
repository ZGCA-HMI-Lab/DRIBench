#!/usr/bin/env bash
# Source this file; all paths derive from this checkout, never the modified fork.
fastwam_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
robotwin_dir="$(cd -- "$fastwam_dir/../.." && pwd)"
export FASTWAM_DATASET="${FASTWAM_DATASET:-$robotwin_dir/data_lerobot/dribench_south_all}"
export FASTWAM_TEXT_CACHE="${FASTWAM_TEXT_CACHE:-$fastwam_dir/assets/south_text_cache}"
export FASTWAM_MODEL_ROOT="${FASTWAM_MODEL_ROOT:-$fastwam_dir/pretrained_model}"
export FASTWAM_ACTION_DIT="${FASTWAM_ACTION_DIT:-$FASTWAM_MODEL_ROOT/ActionDIT/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"
export DIFFSYNTH_MODEL_BASE_PATH="$FASTWAM_MODEL_ROOT"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$fastwam_dir/src:$fastwam_dir:$robotwin_dir:$robotwin_dir/envs/curobo/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-$(command -v python)}"
# Native torchcodec, torch and simulator libraries need this environment's libs.
python_prefix="$(dirname -- "$(dirname -- "$python_bin")")"
export PATH="$(dirname -- "$python_bin"):$PATH"
export LD_LIBRARY_PATH="$python_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
