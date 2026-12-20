"""Full-parameter south OFT training with native FSDP and activation recomputation."""
import dataclasses
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

import draccus
from accelerate import init_empty_weights
import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, CPUOffload, MixedPrecision, ShardingStrategy, BackwardPrefetch
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl,
)
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoProcessor, AutoModelForVision2Seq
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune as oft
from prismatic.models.film_vit_wrapper import FiLMedPrismaticVisionBackbone, FiLMedVisionTransformerBlock
from prismatic.training.full_checkpoint import save_resume_state, load_resume_state, export_inference
from prismatic.training.south_loader import iter_rank_samples, initialize_worker


@dataclass
class FullConfig:
    vla_path: str = 'openvla/openvla-7b'
    data_root_dir: Path = Path('../../data_lerobot/dribench_south_all')
    run_dir: Path = Path('checkpoints/south_full')
    resume_dir: Path | None = None
    dataset_name: str = 'aloha_robotwin_south_all'
    batch_size: int = 4
    grad_accumulation_steps: int = 2
    learning_rate: float = 1e-5
    lr_warmup_steps: int = 1000
    num_steps_before_decay: int = 60000
    max_steps: int = 71944
    save_freq: int = 2000
    log_freq: int = 10
    seed: int = 0
    use_film: bool = True
    gradient_checkpointing: bool = True
    cpu_offload: bool = False
    image_aug: bool = True
    export_hf: bool = True
    save_checkpoints: bool = True
    num_workers: int = 4
    prefetch_factor: int = 2
    backward_prefetch: bool = True
    fused_optimizer: bool = True
    continuous_action_only: bool = True
    sharding_strategy: str = 'full_shard'


class ModuleHandle:
    """Accessors expected by the shared OFT forward pass; does not register modules twice."""
    def __init__(self, module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def parameters(self):
        return self.module.parameters()


class FullOFT(torch.nn.Module):
    def __init__(self, vla, use_film=True):
        super().__init__()
        if use_film:
            vla.vision_backbone = FiLMedPrismaticVisionBackbone(vla.vision_backbone, llm_dim=vla.llm_dim)
            vla.vision_backbone.batch_images = True
        vla.vision_backbone.set_num_images_in_input(3)
        vla.config.use_cache = False
        vla.language_model.config.use_cache = False
        self.vla = vla
        self.proprio_projector = oft.ProprioProjector(vla.llm_dim, 14)
        self.action_head = oft.L1RegressionActionHead(input_dim=vla.llm_dim, hidden_dim=vla.llm_dim, action_dim=14)
        self.use_film = use_film
        self.continuous_action_only = True
        self.num_patches = vla.vision_backbone.get_num_patches() * 3 + 1
        # Every backbone parameter and every added component is trainable.
        self.requires_grad_(True)

    def forward(self, batch):
        return oft.run_forward_pass(
            vla=ModuleHandle(self.vla), action_head=ModuleHandle(self.action_head),
            noisy_action_projector=None, proprio_projector=self.proprio_projector,
            batch=batch, action_tokenizer=None, device_id=next(self.parameters()).device,
            use_l1_regression=True, use_diffusion=False, use_proprio=True,
            use_film=self.use_film, num_patches=self.num_patches,
            continuous_action_only=self.continuous_action_only,
        )


class ResumableSouthDataset(oft.LeRobotVLADataset):
    sample_offset = 0
    batch_size = 1

    def __iter__(self):
        return iter_rank_samples(self, self.batch_size)


def wrap_full_model(model, device, cpu_offload=False, gradient_checkpointing=True, backward_prefetch=True,
                    sharding_strategy='full_shard'):
    block_types = {LlamaDecoderLayer, FiLMedVisionTransformerBlock}
    # Plain timm blocks are wrapped too when FiLM is disabled.
    if not model.use_film:
        from timm.models.vision_transformer import Block
        block_types.add(Block)
    def initialize_meta(module):
        if any(parameter.is_meta for parameter in module.parameters(recurse=False)):
            module.to_empty(device=device, recurse=False)
    strategies = {'full_shard': ShardingStrategy.FULL_SHARD, 'shard_grad_op': ShardingStrategy.SHARD_GRAD_OP}
    wrapped = FSDP(model, sharding_strategy=strategies[sharding_strategy],
                   auto_wrap_policy=ModuleWrapPolicy(block_types),
                   mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                                                  buffer_dtype=torch.bfloat16),
                   cpu_offload=CPUOffload(offload_params=cpu_offload),
                   device_id=device, sync_module_states=device.type == 'cuda' and dist.get_world_size() > 1,
                   param_init_fn=initialize_meta, use_orig_params=True, limit_all_gathers=True,
                   backward_prefetch=BackwardPrefetch.BACKWARD_PRE if backward_prefetch else None)
    if gradient_checkpointing:
        # Checkpoint inside each FSDP unit so backward recomputation uses gathered parameters.
        apply_activation_checkpointing(wrapped,
            checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda module: isinstance(module, tuple(block_types)))
    return wrapped


def register_hf():
    AutoConfig.register('openvla', oft.OpenVLAConfig)
    AutoImageProcessor.register(oft.OpenVLAConfig, oft.PrismaticImageProcessor)
    AutoProcessor.register(oft.OpenVLAConfig, oft.PrismaticProcessor)
    AutoModelForVision2Seq.register(oft.OpenVLAConfig, oft.OpenVLAForActionPrediction)


def build_meta_joint(config, use_film):
    # Keep constructor buffers/scalar setup on CPU: timm reads stochastic-depth
    # schedules as Python numbers. Only parameters need to be on meta.
    with init_empty_weights(include_buffers=False):
        vla = AutoModelForVision2Seq.from_config(config, trust_remote_code=False,
                torch_dtype=torch.float32, attn_implementation='sdpa')
        return FullOFT(vla, use_film)


def schedule_factor(step, cfg):
    warmup = min(1.0, 0.1 + 0.9 * step / cfg.lr_warmup_steps) if cfg.lr_warmup_steps else 1.0
    return warmup * (0.1 if step >= cfg.num_steps_before_decay else 1.0)


@record
@draccus.wrap()
def main(cfg: FullConfig):
    if cfg.num_workers < 0 or cfg.prefetch_factor < 1:
        raise ValueError('num_workers must be nonnegative and prefetch_factor positive')
    if cfg.sharding_strategy not in ('full_shard', 'shard_grad_op'):
        raise ValueError('sharding_strategy must be full_shard or shard_grad_op')
    if min(cfg.batch_size, cfg.grad_accumulation_steps, cfg.max_steps, cfg.save_freq, cfg.log_freq) < 1:
        raise ValueError('batch, accumulation, steps and save frequency must be positive')
    if cfg.cpu_offload and cfg.grad_accumulation_steps != 1:
        raise ValueError('FSDP CPU offload requires grad_accumulation_steps=1')
    rank, local_rank = int(os.environ.get('RANK', '0')), int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    # Prismatic logging uses accelerate.PartialState, which may already initialize NCCL on import.
    if not dist.is_initialized():
        dist.init_process_group('nccl')
    try:
        oft.set_seed(cfg.seed)
        register_hf()
        if (oft.ACTION_DIM, oft.PROPRIO_DIM, oft.NUM_ACTIONS_CHUNK) != (14, 14, 25):
            raise ValueError('Set OPENVLA_ROBOT_PLATFORM=ALOHA before importing the trainer')
        cfg.run_dir = cfg.run_dir.expanduser().resolve()
        cfg.data_root_dir = cfg.data_root_dir.expanduser().resolve()
        cfg.vla_path = str(Path(cfg.vla_path).expanduser().resolve())
        if not (Path(cfg.vla_path) / 'model.safetensors.index.json').is_file():
            raise ValueError('Provide the complete local OpenVLA-7B base directory')
        if rank == 0:
            if cfg.run_dir.exists() and any(cfg.run_dir.iterdir()) and cfg.resume_dir is None:
                raise FileExistsError(f'Choose a fresh run_dir or specify resume_dir: {cfg.run_dir}')
            cfg.run_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=False)
        # Only rank zero loads CPU weights; other ranks materialize on GPU during FSDP sync.
        if rank == 0:
            vla = AutoModelForVision2Seq.from_pretrained(cfg.vla_path, trust_remote_code=False,
                    torch_dtype=torch.float32, low_cpu_mem_usage=True, attn_implementation='sdpa')
            joint = FullOFT(vla, cfg.use_film)
        else:
            config = AutoConfig.from_pretrained(cfg.vla_path, trust_remote_code=False)
            joint = build_meta_joint(config, cfg.use_film)
        total = sum(p.numel() for p in joint.parameters())
        trainable = sum(p.numel() for p in joint.parameters() if p.requires_grad)
        if total != trainable:
            raise RuntimeError('Full training must not freeze any parameters')
        if rank == 0:
            print(f'FULL_TRAIN total={total} trainable={trainable} frozen=0 world_size={dist.get_world_size()}', flush=True)
        joint.continuous_action_only = cfg.continuous_action_only
        model = wrap_full_model(joint, device, cfg.cpu_offload, cfg.gradient_checkpointing,
                                cfg.backward_prefetch, cfg.sharding_strategy)
        if rank == 0:
            print('FULL_PERFORMANCE ' + json.dumps(dict(
                sharding_strategy=cfg.sharding_strategy, gradient_checkpointing=cfg.gradient_checkpointing,
                backward_prefetch=cfg.backward_prefetch, num_workers=cfg.num_workers,
                fused_optimizer=cfg.fused_optimizer and not cfg.cpu_offload,
                continuous_action_only=cfg.continuous_action_only, batched_cameras=cfg.use_film)), flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, betas=(.9, .95),
                                     weight_decay=0.0, foreach=False,
                                     fused=cfg.fused_optimizer and not cfg.cpu_offload)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: schedule_factor(step, cfg))
        start_step = 0
        settings = dataclasses.asdict(cfg)
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()}
        settings['data_pipeline_version'] = 2
        contract = {key: settings[key] for key in ('batch_size', 'grad_accumulation_steps', 'dataset_name',
                    'data_root_dir', 'vla_path', 'seed', 'use_film', 'gradient_checkpointing', 'image_aug',
                    'learning_rate', 'lr_warmup_steps', 'num_steps_before_decay', 'data_pipeline_version')}
        if cfg.resume_dir is not None:
            saved = json.loads((cfg.resume_dir / 'metadata.json').read_text())
            if saved['contract'] != contract:
                raise ValueError('Resume dataset/model/batch/optimizer/data-pipeline settings differ from checkpoint; '
                                 'the optimized loader requires a new run for pre-v2 checkpoints')
            start_step = load_resume_state(model, optimizer, scheduler, cfg.resume_dir)
            if rank == 0:
                print(f'FULL_RESUME step={start_step} checkpoint={cfg.resume_dir}', flush=True)
        if start_step >= cfg.max_steps:
            raise ValueError('max_steps must exceed the resumed step')
        tokenizer = oft.ActionTokenizer(processor.tokenizer)
        transform = oft.RLDSBatchTransform(tokenizer, processor.tokenizer,
            image_transform=processor.image_processor.apply_transform, prompt_builder_fn=oft.PurePromptBuilder,
            use_wrist_image=True, use_proprio=True)
        dataset = ResumableSouthDataset(cfg.data_root_dir, cfg.dataset_name, transform,
            tuple(joint.vla.config.image_sizes), image_aug=cfg.image_aug)
        dataset.sample_offset = start_step * cfg.grad_accumulation_steps * cfg.batch_size
        dataset.batch_size = cfg.batch_size
        worker_options = dict(persistent_workers=True, prefetch_factor=cfg.prefetch_factor,
                              multiprocessing_context='fork', worker_init_fn=initialize_worker) if cfg.num_workers else {}
        loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
            pin_memory=True, **worker_options,
            collate_fn=oft.PaddedCollatorForActionPrediction(processor.tokenizer.model_max_length,
                         processor.tokenizer.pad_token_id, padding_side='right'),
            generator=torch.Generator().manual_seed(cfg.seed + rank))
        if rank == 0:
            (cfg.run_dir / 'config.json').write_text(json.dumps(settings, indent=2) + '\n')
            (cfg.run_dir / 'parameters.json').write_text(json.dumps(dict(total=total, trainable=trainable, frozen=0), indent=2) + '\n')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        iterator = iter(loader)
        torch.cuda.reset_peak_memory_stats()
        for step in range(start_step + 1, cfg.max_steps + 1):
            started, loss_sum = time.monotonic(), 0.0
            data_seconds, compute_events = 0.0, []
            for _ in range(cfg.grad_accumulation_steps):
                # Keep FSDP synchronized per microbatch; avoids retaining full unsharded gradients.
                data_started = time.monotonic()
                batch = next(iterator)
                data_seconds += time.monotonic() - data_started
                events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                events[0].record()
                loss, metrics = model(batch)
                events[1].record()
                if not torch.isfinite(loss).all():
                    raise RuntimeError(f'Non-finite loss at step {step}')
                (loss / cfg.grad_accumulation_steps).backward()
                events[2].record()
                compute_events.append(events)
                loss_sum += float(loss.detach()) / cfg.grad_accumulation_steps
            optimizer_start = torch.cuda.Event(enable_timing=True)
            optimizer_end = torch.cuda.Event(enable_timing=True)
            optimizer_start.record()
            grad_norm = model.clip_grad_norm_(1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f'Non-finite gradient norm at step {step}')
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_end.record()
            torch.cuda.synchronize()
            mean_loss = torch.tensor(loss_sum, device=device, dtype=torch.float32)
            dist.all_reduce(mean_loss, op=dist.ReduceOp.SUM)
            mean_loss /= dist.get_world_size()
            row = dict(step=step, loss=float(mean_loss), grad_norm=float(grad_norm), lr=scheduler.get_last_lr()[0],
                       elapsed_seconds=round(time.monotonic() - started, 3),
                       data_wait_seconds=round(data_seconds, 3),
                       forward_seconds=round(sum(e[0].elapsed_time(e[1]) for e in compute_events) / 1000, 3),
                       backward_seconds=round(sum(e[1].elapsed_time(e[2]) for e in compute_events) / 1000, 3),
                       optimizer_seconds=round(optimizer_start.elapsed_time(optimizer_end) / 1000, 3),
                       peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                       peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
            if rank == 0:
                with (cfg.run_dir / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                if step == start_step + 1 or step % cfg.log_freq == 0:
                    print('FULL_STEP ' + json.dumps(row), flush=True)
            if cfg.save_checkpoints and (step % cfg.save_freq == 0 or step == cfg.max_steps):
                directory = cfg.run_dir / f'step_{step:08d}'
                save_resume_state(model, optimizer, scheduler, directory / 'resume', step,
                                  dict(mode='full', contract=contract, settings=settings))
                if cfg.export_hf:
                    export_inference(model, processor, dataset.dataset_statistics, directory / 'export', step, cfg.use_film)
                if rank == 0:
                    pointer = cfg.run_dir / 'latest.json.tmp'
                    pointer.write_text(json.dumps(dict(step=step, resume_dir=str(directory / 'resume'),
                                      export_dir=str(directory / 'export') if cfg.export_hf else None), indent=2) + '\n')
                    pointer.replace(cfg.run_dir / 'latest.json')
        if rank == 0:
            print(f'FULL_TRAIN_COMPLETE step={cfg.max_steps}', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
