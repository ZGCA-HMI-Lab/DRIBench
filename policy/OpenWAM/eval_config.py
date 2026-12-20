"""Lightweight checkpoint validation and immutable evaluation snapshot selection."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[2]
PATTERN = re.compile(r"checkpoint_step_(\d+)\.safetensors$")


def complete_weights(path):
    """Reject a file still being written; no torch/safetensors import needed."""
    try:
        with path.open('rb') as handle:
            size = int.from_bytes(handle.read(8), 'little')
            if not 0 < size < 64 * 1024 * 1024:
                return False
            header = json.loads(handle.read(size))
        offsets = [value['data_offsets'][1] for key, value in header.items() if key != '__metadata__']
        return bool(offsets) and 8 + size + max(offsets) == path.stat().st_size
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resolve_config(config, dry_run=False):
    config = dict(config)
    source = Path(config['checkpoint_path']).expanduser()
    if not source.is_absolute():
        source = ROOT / source
    source = source.resolve()
    if dry_run and not source.exists():
        # Planning without published weights. Real evaluation always checks the checkpoint.
        config["checkpoint_path"] = str(source)
        return config
    if source.is_dir():
        weights = [(int(match[1]), path) for path in source.glob('checkpoint_step_*.safetensors')
                   if (match := PATTERN.fullmatch(path.name)) and complete_weights(path)]
        if not weights:
            raise FileNotFoundError(f'No finished OpenWAM weights in {source}')
        step, source = max(weights)
    else:
        match = PATTERN.fullmatch(source.name)
        if not source.is_file() or not match or not complete_weights(source):
            raise FileNotFoundError(f'Expected checkpoint_step_<step>.safetensors: {source}')
        step = int(match[1])
    directory = source.parent
    saved = yaml.safe_load((directory / 'config.yaml').read_text())
    architecture, data = saved['model']['architecture'], saved['dataloader']
    native = (architecture.get('action_dim') == architecture.get('state_dim') == 14
              and not data.get('unify_action'))
    masked = (architecture.get('action_dim') == architecture.get('state_dim') == 80
              and data.get('unify_action') is True
              and data.get('unify_action_map', ['0-13']) in (['0-13'], list(range(14)))
              and data.get('unify_state_map', ['0-13']) in (['0-13'], list(range(14))))
    if (not (native or masked) or data.get('type') != 'robotwin_south'
            or data.get('action_mode') != 'joint' or data.get('normalize_mode') != 'min-max'):
        raise ValueError('Evaluate a trained south 14D or masked 80D joint checkpoint, not the Alpha foundation')
    for name in ('normalization_stats.npy', 'tokenizer'):
        if not (directory / name).exists():
            raise FileNotFoundError(directory / name)
    if not dry_run and not (directory / 'eval_snapshot.json').is_file():
        identity = hashlib.sha256(str(directory).encode()).hexdigest()[:12]
        parent = ROOT / 'policy/OpenWAM/assets/eval_checkpoints' / identity
        target = parent / f'step_{step:06d}'
        target_weights = target / source.name
        if not target_weights.is_file():
            parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix='.snapshot-', dir=parent))
            try:
                method = 'hardlink'
                try:
                    os.link(source, temporary / source.name)
                except OSError:
                    method = 'copy'
                    shutil.copy2(source, temporary / source.name)
                for name in ('config.yaml', 'normalization_stats.npy'):
                    shutil.copy2(directory / name, temporary / name)
                shutil.copytree(directory / 'tokenizer', temporary / 'tokenizer')
                (temporary / 'eval_snapshot.json').write_text(json.dumps(dict(
                    source_weights=str(source), step=step, method=method,
                    size=(temporary / source.name).stat().st_size), indent=2) + '\n')
                try:
                    temporary.rename(target)
                except OSError:
                    if not target_weights.is_file():
                        raise
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        source = target_weights
    config['checkpoint_path'] = str(source)
    config['ckpt_setting'] = f'openwam_south_step_{step:06d}'
    return config
