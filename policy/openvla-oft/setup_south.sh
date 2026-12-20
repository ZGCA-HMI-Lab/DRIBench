#!/usr/bin/env bash
# Installs OFT into its own Conda environment, leaving simulator/pi05 untouched.
set -euo pipefail
OFT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BASE="${DRIBENCH_CONDA_BASE:-$(conda info --base)}"
OFT_ENV="${OFT_ENV:-dribench_oft}"
if [[ "${OFT_DIRECT_NETWORK:-0}" == 1 ]]; then
  # Apply only to this installer process; do not alter the user's proxy configuration.
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
  export PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL=
  export PIP_INDEX_URL="${OFT_PIP_INDEX_URL:-https://pypi.org/simple}"
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0=
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda run -n "$OFT_ENV" python --version >/dev/null 2>&1; then
  conda create -y -n "$OFT_ENV" python=3.10 pip
fi
conda activate "$OFT_ENV"
python -m pip install 'numpy==1.26.4' 'setuptools<81' wheel packaging ninja
# pyproject pins torch, PEFT, timm and the Transformers fork used by OFT.
python -m pip install -e "$OFT_DIR" 'diffusers==0.33.1' -r "$OFT_DIR/requirements-south.txt"
if [[ -n "${LEROBOT_SOURCE:-}" ]]; then
  [[ "$(git -C "$LEROBOT_SOURCE" rev-parse HEAD)" == a445d9c9da6bea99a8972daa4fe1fdd053d711d2 ]] || {
    echo 'LEROBOT_SOURCE must be checked out at the pinned v2.1 revision' >&2; exit 2;
  }
  git -C "$LEROBOT_SOURCE" diff --quiet HEAD -- || { echo 'LEROBOT_SOURCE has tracked changes' >&2; exit 2; }
  python -m pip install --no-deps "$LEROBOT_SOURCE"
else
  GIT_LFS_SKIP_SMUDGE=1 python -m pip install --no-deps \
    'lerobot @ https://codeload.github.com/huggingface/lerobot/zip/a445d9c9da6bea99a8972daa4fe1fdd053d711d2'
fi
if [[ "${OFT_INSTALL_FLASH_ATTN:-0}" == 1 ]]; then
  MAX_JOBS="${MAX_JOBS:-4}" python -m pip install 'flash-attn==2.5.5' --no-build-isolation
fi
export OPENVLA_ROBOT_PLATFORM=ALOHA
export PYTHONPATH="$OFT_DIR${PYTHONPATH:+:$PYTHONPATH}"
python "$OFT_DIR/scripts/check_south.py" --check-environment
