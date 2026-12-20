"""FSDP full-training checkpoints and self-contained OFT inference exports."""
import gc
import json
from pathlib import Path
import random
import re
import shutil

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP, StateDictType,
    ShardedStateDictConfig, ShardedOptimStateDictConfig, FullStateDictConfig,
)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def sharded_context(model):
    return FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT,
                               ShardedStateDictConfig(offload_to_cpu=True),
                               ShardedOptimStateDictConfig(offload_to_cpu=True))


def parameter_layout(model):
    return [(name, tuple(parameter.shape)) for name, parameter in model.named_parameters()]


def save_resume_state(model, optimizer, scheduler, directory, step, metadata):
    """All ranks participate; checkpoints require the same world size on resume."""
    directory = Path(directory)
    rank = dist.get_rank()
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    with sharded_context(model):
        state = model.state_dict()
        # Same-world-size resume: retain local optimizer shards instead of all-gathering
        # each original parameter's Adam state. Validate the exact partition on load.
        optim = optimizer.state_dict()
        torch.save(dict(model=state, optimizer=optim, scheduler=scheduler.state_dict(),
                        parameter_layout=parameter_layout(model), step=step, rng=rng_state()),
                   directory / f'rank_{rank:05d}.pt')
    del state, optim
    gc.collect()
    dist.barrier()
    if rank == 0:
        (directory / 'metadata.json').write_text(json.dumps(dict(metadata, step=step,
            world_size=dist.get_world_size(), status='complete'), indent=2) + '\n')
    dist.barrier()


def load_resume_state(model, optimizer, scheduler, directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'metadata.json').read_text())
    if metadata['status'] != 'complete' or metadata['world_size'] != dist.get_world_size():
        raise ValueError('Resume requires a complete checkpoint and the same world size')
    state = torch.load(directory / f'rank_{dist.get_rank():05d}.pt', map_location='cpu')
    if state['parameter_layout'] != parameter_layout(model):
        raise ValueError('Resume requires the same FSDP parameter order and local shard shapes')
    with sharded_context(model):
        model.load_state_dict(state.pop('model'), strict=True)
        optim = state.pop('optimizer')
        optimizer.load_state_dict(optim)
    scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng'])
    step = state['step']
    del state, optim
    gc.collect()
    return step


def inference_state(full_state, use_film):
    """Map FiLM-wrapped trained weights to vanilla HF backbone + FiLM sidecar."""
    hf, vision, head, proprio = {}, {}, {}, {}
    for key, value in full_state.items():
        if key.startswith('vla.'):
            key = key[len('vla.'):]
            if use_film and key.startswith('vision_backbone.'):
                vision[key[len('vision_backbone.'):]] = value.to(device='cpu', dtype=torch.bfloat16).contiguous()
                if re.search(r'\.blocks\.\d+\.(scale|shift)\.', key):
                    continue
                key = key.replace('vision_backbone.vision_backbone.', 'vision_backbone.', 1)
                key = re.sub(r'(\.blocks\.\d+)\.block\.', r'\1.', key)
            hf[key] = value.to(device='cpu', dtype=torch.bfloat16).contiguous() if value.is_floating_point() else value.cpu()
        elif key.startswith('action_head.'):
            head[key[len('action_head.'):]] = value.to(device='cpu', dtype=torch.bfloat16).contiguous()
        elif key.startswith('proprio_projector.'):
            proprio[key[len('proprio_projector.'):]] = value.to(device='cpu', dtype=torch.bfloat16).contiguous()
        else:
            raise ValueError(f'Unexpected full training state key: {key}')
    return hf, vision, head, proprio


def export_inference(model, processor, statistics, directory, step, use_film=True):
    """All ranks gather; only rank zero writes HF weights and component sidecars."""
    directory = Path(directory)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        full = model.state_dict()
    if dist.get_rank() == 0:
        directory.mkdir(parents=True, exist_ok=False)
        hf, vision, head, proprio = inference_state(full, use_film)
        base = model.module.vla
        base.save_pretrained(directory, state_dict=hf, safe_serialization=True, max_shard_size='5GB')
        processor.save_pretrained(directory)
        if use_film:
            torch.save(vision, directory / f'vision_backbone--{step}_checkpoint.pt')
        torch.save(head, directory / f'action_head--{step}_checkpoint.pt')
        torch.save(proprio, directory / f'proprio_projector--{step}_checkpoint.pt')
        (directory / 'dataset_statistics.json').write_text(json.dumps(statistics, indent=2) + '\n')
        (directory / 'training_mode.json').write_text(json.dumps(dict(
            mode='full', use_lora=False, use_film=use_film, use_proprio=True,
            num_images_in_input=3, step=step), indent=2) + '\n')
        source = Path(__file__).resolve().parents[1] / 'extern/hf'
        for name in ('configuration_prismatic.py', 'modeling_prismatic.py', 'processing_prismatic.py'):
            shutil.copy2(source / name, directory / name)
        config = json.loads((directory / 'config.json').read_text())
        config['torch_dtype'] = 'bfloat16'
        config['auto_map'] = dict(AutoConfig='configuration_prismatic.OpenVLAConfig',
                                 AutoModelForVision2Seq='modeling_prismatic.OpenVLAForActionPrediction')
        (directory / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        del hf, vision, head, proprio
    del full
    gc.collect()
    dist.barrier()
