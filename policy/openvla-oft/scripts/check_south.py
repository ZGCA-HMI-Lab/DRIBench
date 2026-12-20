"""Validate OFT environment, south data, and deployment checkpoints independently."""
import argparse
import importlib
import importlib.metadata
import json
import os
import inspect
from pathlib import Path
import sys

import numpy as np

OFT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OFT_DIR))
sys.path.insert(0, str(OFT_DIR.parent))
os.environ.setdefault('OPENVLA_ROBOT_PLATFORM', 'ALOHA')


def check_environment():
    import torch
    from prismatic.vla.constants import ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK
    from experiments.robot import openvla_utils  # noqa: F401
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: F401
    from transformers.models.llama import modeling_llama
    # The OFT fork removes causal attention for parallel action decoding.
    source = inspect.getsource(modeling_llama.LlamaSdpaAttention.forward)
    if 'is_causal=False' not in source or 'new_mask' not in source:
        raise RuntimeError('Install the Transformers OFT fork; standard Transformers uses causal attention')
    from transformers import LlamaConfig, LlamaModel
    config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4)
    config._attn_implementation = 'sdpa'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    tiny_model = LlamaModel(config).to(device=device, dtype=dtype).eval()
    with torch.inference_mode():
        first = tiny_model(torch.tensor([[1, 2, 3]], device=device)).last_hidden_state[:, 0]
        changed_future = tiny_model(torch.tensor([[1, 2, 4]], device=device)).last_hidden_state[:, 0]
    if torch.allclose(first, changed_future):
        raise RuntimeError('OFT SDPA must allow attention to future tokens')
    if (ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK) != (14, 14, 25):
        raise RuntimeError('Expected ALOHA dimensions (14,14,25)')
    normalized = openvla_utils.normalize_proprio(
        np.ones(14), {'min': [1.0] * 14, 'max': [1.0] * 14})
    if not np.array_equal(normalized, np.zeros(14)):
        raise RuntimeError('Constant proprio dimensions must normalize to zero')
    return dict(cuda_available=torch.cuda.is_available(), attention_device=str(device),
                attention_dtype=str(dtype), bidirectional_attention=True, versions={
        name: importlib.metadata.version(name) for name in
        ('torch', 'transformers', 'peft', 'lerobot', 'datasets', 'draccus', 'tensorflow-metadata')})


def check_checkpoint(path, key, unmerged=False, use_film=True):
    path = path.expanduser().resolve()
    stats = json.loads((path / 'dataset_statistics.json').read_text())
    if key not in stats:
        raise ValueError(f'{key!r} missing in dataset_statistics.json; available: {list(stats)}')
    for name in ('action', 'proprio'):
        for bound in ('min', 'max'):
            values = np.asarray(stats[key][name][bound])
            if values.shape != (14,) or not np.isfinite(values).all():
                raise ValueError(f'Invalid {name}/{bound}: expected finite 14D statistics')
        if np.any(np.asarray(stats[key][name]['max']) < np.asarray(stats[key][name]['min'])):
            raise ValueError(f'Invalid bounds: {name}')
    components = {}
    for name in ('action_head', 'proprio_projector') + (('vision_backbone',) if use_film else ()):
        files = list(path.glob(f'{name}*checkpoint*.pt'))
        if len(files) != 1:
            raise ValueError(f'Expected exactly one {name} checkpoint in {path}, got {files}')
        components[name] = files[0].name
    # All component files must refer to the same training step.
    if len({name.split('--', 1)[1] for name in components.values()}) != 1:
        raise ValueError('Checkpoint components refer to different training steps')
    required = ['preprocessor_config.json', 'tokenizer_config.json']
    if unmerged:
        required += ['lora_adapter/adapter_config.json']
        weights = list((path / 'lora_adapter').glob('adapter_model.*'))
    else:
        required += ['config.json', 'configuration_prismatic.py', 'modeling_prismatic.py', 'processing_prismatic.py']
        weights = list(path.glob('model*.safetensors')) + list(path.glob('pytorch_model*.bin'))
        for index in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
            if (path / index).is_file():
                required += list(set(json.loads((path / index).read_text())['weight_map'].values()))
    missing = [name for name in required if not (path / name).is_file()]
    if missing or not weights:
        raise FileNotFoundError(f'Incomplete checkpoint {path}; missing={missing}, model_weights={len(weights)}')
    return dict(path=str(path), unnorm_key=key, components=components, merged=not unmerged)


def load_data(path, key):
    from prismatic.vla.datasets import LeRobotVLADataset
    return LeRobotVLADataset(path, key, lambda batch: batch, (224, 224))


def check_data(dataset, indices):
    rows = []
    for index in indices:
        if not 0 <= index < len(dataset):
            raise ValueError(f'Index outside dataset: {index}')
        batch = dataset[index]
        actions = batch['action']
        state = batch['observation']['proprio']
        if actions.shape != (25, 14) or state.shape != (1, 14):
            raise ValueError('Invalid action/proprio dimensions')
        if not np.isfinite(actions).all() or not np.isfinite(state).all():
            raise ValueError('Non-finite data')
        if np.abs(actions).max() > 1.00001 or np.abs(state).max() > 1.00001:
            raise ValueError('Data outside BOUNDS normalization range')
        rows.append(dict(index=index, action_shape=list(actions.shape), state_shape=list(state.shape),
                         camera_order=list(batch['observation'])[:3],
                         instruction=batch['task']['language_instruction']))
    return dict(frames=len(dataset), samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-environment', action='store_true')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--indices', nargs='+', type=int, default=[0])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--unnorm-key', default='aloha_robotwin_south_all')
    parser.add_argument('--unmerged', action='store_true')
    parser.add_argument('--no-film', action='store_true')
    parser.add_argument('--infer', action='store_true', help='Load merged weights and infer on real data')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not any((args.check_environment, args.data, args.checkpoint)):
        parser.error('Select --check-environment, --data, or --checkpoint')
    if args.infer and (not args.data or not args.checkpoint or args.unmerged):
        parser.error('--infer requires --data and a merged --checkpoint')
    report = {}
    if args.check_environment:
        report['environment'] = check_environment()
    if args.checkpoint:
        report['checkpoint'] = check_checkpoint(args.checkpoint, args.unnorm_key, args.unmerged, not args.no_film)
    if args.data:
        dataset = load_data(args.data, args.unnorm_key)
        report['data'] = check_data(dataset, args.indices)
    if args.infer:
        policy = importlib.import_module('openvla-oft.deploy_policy')
        model = policy.get_model(dict(checkpoint_path=str(args.checkpoint.resolve()),
                                      unnorm_key=args.unnorm_key, use_film=not args.no_film,
                                      num_open_loop_steps=25))
        sample = dataset.dataset[args.indices[0]]
        request = {name: np.moveaxis(np.rint(sample[key].numpy() * 255).astype(np.uint8), 0, -1)
                   for name, (_, key) in zip(('full_image', 'left_wrist_image', 'right_wrist_image'),
                                            dataset.CAMERA_KEYS)}
        request.update(state=sample['observation.state'].numpy(),
                       instruction=dataset.meta.tasks[int(sample['task_index'])])
        actions = model.predict(request)
        report['inference'] = dict(shape=list(actions.shape), finite=bool(np.isfinite(actions).all()))
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + '\n')


if __name__ == '__main__':
    main()
