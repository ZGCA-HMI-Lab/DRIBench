#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python assets/_download.py
(
    cd assets
    sha256sum -c SHA256SUMS
    for archive in embodiments.zip objects.zip background_texture.zip; do
        unzip -qn "$archive"
    done
)
python script/update_embodiment_config_path.py
