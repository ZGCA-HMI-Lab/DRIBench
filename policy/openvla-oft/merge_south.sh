#!/usr/bin/env bash
set -euo pipefail
OFT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${OFT_DIRECT_NETWORK:-0}" == 1 ]]; then
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
fi
if [[ $# -lt 1 || "${1:-}" == --help ]]; then
  echo 'Usage: VLA_PATH=/path/to/base bash policy/openvla-oft/merge_south.sh /path/to/south_checkpoint'
  exit 0
fi
CHECKPOINT_DIR="$(cd -- "$1" && pwd)"
export OPENVLA_ROBOT_PLATFORM=ALOHA
export PYTHONPATH="$OFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
python "$OFT_DIR/scripts/check_south.py" --checkpoint "$CHECKPOINT_DIR" --unmerged
cd "$OFT_DIR"
python vla-scripts/merge_lora_weights_and_save.py \
  --base_checkpoint "${VLA_PATH:-openvla/openvla-7b}" \
  --lora_finetuned_checkpoint_dir "$CHECKPOINT_DIR"
python scripts/check_south.py --checkpoint "$CHECKPOINT_DIR"
