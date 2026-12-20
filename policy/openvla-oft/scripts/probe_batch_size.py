"""Measure single-GPU OFT training batch capacity using the real south trainer.

Each trial runs in a fresh torchrun process, uses real LeRobot batches, performs
AdamW updates, and suppresses checkpoint writes. The largest candidate is retried
for more updates. No settings in the normal training entry point are changed.
"""
import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

OFT_DIR = Path(__file__).resolve().parents[1]
ROOT = OFT_DIR.parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def worker(args):
    import torch
    args.run_dir.mkdir(parents=True, exist_ok=True)
    result = dict(batch_size=args.batch_size, requested_steps=args.steps, optimizer_steps=[],
                  status='error', model_path=str(args.model_path), data=str(args.data))
    start = time.monotonic()
    try:
        sys.path.insert(0, str(OFT_DIR))
        spec = importlib.util.spec_from_file_location('_oft_batch_probe_trainer', OFT_DIR / 'vla-scripts/finetune.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.set_seed(0)
        original_forward = module.run_forward_pass
        original_adam = module.AdamW
        original_checkpointing = module.enable_training_gradient_checkpointing
        current = {}
        recomputations = {}
        models = {}
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()

        def forward(*positional, **kwargs):
            loss, metrics = original_forward(*positional, **kwargs)
            if not torch.isfinite(loss).all():
                raise RuntimeError('Non-finite training loss')
            current.update(loss=float(loss.detach()), input_tokens=kwargs['batch']['input_ids'].shape[1])
            models.update(vla=kwargs['vla'], action_head=kwargs['action_head'],
                          proprio_projector=kwargs['proprio_projector'])
            return loss, metrics

        def enable_checkpointing(model):
            flags = original_checkpointing(model)
            result['checkpointing_enabled'] = flags
            base = model.get_base_model()
            vision = base.vision_backbone.vision_backbone
            tracked = dict(language=base.language_model.model.layers[0],
                           siglip=vision.featurizer.blocks[0], dino=vision.fused_featurizer.blocks[0])
            for name, block in tracked.items():
                recomputations[name] = 0
                def record(module, inputs, name=name):
                    recomputations[name] += 1
                block.register_forward_pre_hook(record)
            return flags

        class MeasuredAdamW(original_adam):
            def step(self, closure=None):
                if args.gradient_checkpointing and not result['optimizer_steps']:
                    gradients = {
                        'language_lora': any(p.grad is not None for n, p in models['vla'].named_parameters()
                                             if 'language_model' in n and 'lora_' in n),
                        'vision_film': any(p.grad is not None for n, p in models['vla'].named_parameters()
                                           if 'vision_backbone' in n and ('.scale.' in n or '.shift.' in n)),
                        'action_head': any(p.grad is not None for p in models['action_head'].parameters()),
                        'proprio_projector': any(p.grad is not None for p in models['proprio_projector'].parameters()),
                    }
                    result['gradient_flow'] = gradients
                    if not all(gradients.values()):
                        raise RuntimeError(f'Missing gradients with checkpointing: {gradients}')
                value = super().step(closure)
                torch.cuda.synchronize()
                row = dict(step=len(result['optimizer_steps']) + 1, **current,
                           peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                           peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1))
                if recomputations:
                    row['block_forward_calls'] = dict(recomputations)
                result['optimizer_steps'].append(row)
                write_json(args.run_dir / 'progress.json', dict(result, status='running'))
                print('PROBE_STEP ' + json.dumps(row), flush=True)
                return value

        module.run_forward_pass = forward
        module.AdamW = MeasuredAdamW
        module.enable_training_gradient_checkpointing = enable_checkpointing
        module.save_training_checkpoint = lambda **kwargs: print('PROBE: checkpoint saving suppressed', flush=True)
        config = module.FinetuneConfig(
            vla_path=str(args.model_path), dataset_format='lerobot', data_root_dir=args.data,
            dataset_name='aloha_robotwin_south_all', lerobot_repo_id='local/dribench_south_all',
            run_root_dir=args.run_dir / 'training', run_id_override='memory_probe',
            use_l1_regression=True, use_diffusion=False, use_film=True,
            num_images_in_input=3, use_proprio=True, use_val_set=False,
            batch_size=args.batch_size, grad_accumulation_steps=1,
            max_steps=args.steps, save_freq=1000000, wandb_log_freq=1,
            lr_warmup_steps=1000, learning_rate=5e-4, image_aug=True, lora_rank=32,
            gradient_checkpointing=args.gradient_checkpointing,
        )
        result['configuration'] = dict(images=3, action_dim=14, action_chunk=25, film=True,
                                       proprio=True, lora_rank=32, gradient_accumulation_steps=1,
                                       gradient_checkpointing=args.gradient_checkpointing,
                                       attention='sdpa', precision='bf16',
                                       ddp_world_size=1, optimizer='AdamW')
        module.finetune.__wrapped__(config)
        if len(result['optimizer_steps']) != args.steps:
            raise RuntimeError('Training ended before the requested optimizer updates')
        if args.gradient_checkpointing and any(recomputations[name] <= expected * args.steps
                                               for name, expected in [('language', 1), ('siglip', 3), ('dino', 3)]):
            raise RuntimeError(f'Checkpointed blocks were not recomputed: {recomputations}')
        result['status'] = 'passed'
    except Exception as error:
        result['status'] = 'oom' if isinstance(error, torch.cuda.OutOfMemoryError) else 'error'
        result['error'] = str(error)
        result['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        result['elapsed_seconds'] = round(time.monotonic() - start, 2)
        if torch.cuda.is_initialized():
            result['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            result['peak_reserved_mib'] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        write_json(args.run_dir / 'result.json', result)
        print('PROBE_RESULT ' + json.dumps(result), flush=True)
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return 0 if result['status'] == 'passed' else 2 if result['status'] == 'oom' else 1


def run_search(args):
    args.run_dir.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu,
                       OPENVLA_ROBOT_PLATFORM='ALOHA', WANDB_MODE='disabled',
                       TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       HF_DATASETS_OFFLINE='1', TF_FORCE_GPU_ALLOW_GROWTH='true', OMP_NUM_THREADS='4')
    environment['PYTHONPATH'] = str(OFT_DIR) + os.pathsep + environment.get('PYTHONPATH', '')
    report = dict(status='running', max_batch_size=args.max_batch_size, gpu=args.gpu,
                  gradient_checkpointing=args.gradient_checkpointing,
                  model_path=str(args.model_path), data=str(args.data), trials=[])
    write_json(args.run_dir / 'summary.json', report)

    def trial(batch, steps):
        for previous in report['trials']:
            if previous['batch_size'] == batch and previous['requested_steps'] == steps:
                return previous['status'] == 'passed'
        directory = args.run_dir / f'bs_{batch}_steps_{steps}'
        directory.mkdir()
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes', '1',
                   '--nproc-per-node', '1', str(Path(__file__).resolve()), '--worker',
                   '--model-path', str(args.model_path), '--data', str(args.data),
                   '--run-dir', str(directory), '--batch-size', str(batch), '--steps', str(steps),
                   '--confirm-steps', str(max(steps, args.confirm_steps))]
        if args.gradient_checkpointing:
            command.append('--gradient-checkpointing')
        print(f'Testing batch={batch}, optimizer updates={steps}', flush=True)
        peak_total = 0
        start = time.monotonic()
        with (directory / 'train.log').open('w') as log:
            process = subprocess.Popen(command, cwd=OFT_DIR, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    try:
                        used = subprocess.check_output([
                            'nvidia-smi', f'--id={args.gpu}', '--query-gpu=memory.used',
                            '--format=csv,noheader,nounits'], text=True, timeout=5)
                        peak_total = max(peak_total, int(used.strip()))
                    except (ValueError, subprocess.SubprocessError):
                        pass
                    if time.monotonic() - start > args.trial_timeout:
                        raise TimeoutError(f'Batch {batch} exceeded {args.trial_timeout}s')
                    time.sleep(1)
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        result_path = directory / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.is_file() else dict(
            batch_size=batch, requested_steps=steps, status='error', error=f'Worker exited {process.returncode}')
        result.update(peak_total_gpu_mib=peak_total, log_path=str(directory / 'train.log'))
        report['trials'].append(result)
        write_json(args.run_dir / 'summary.json', report)
        print(f"batch={batch}: {result['status']}, total GPU peak={peak_total} MiB", flush=True)
        if result['status'] not in ('passed', 'oom'):
            raise RuntimeError(f"Trial failed: {result.get('error')}; inspect {directory / 'train.log'}")
        return result['status'] == 'passed'

    try:
        lower, upper, batch = 0, None, 1
        while True:
            if not trial(batch, args.steps):
                upper = batch
                break
            lower = batch
            if batch == args.max_batch_size:
                break
            batch = min(batch * 2, args.max_batch_size)
        if upper is not None:
            while upper - lower > 1:
                batch = (upper + lower) // 2
                if trial(batch, args.steps):
                    lower = batch
                else:
                    upper = batch
        # Confirm the boundary with more real batches and already initialized Adam states.
        while lower > 0 and not trial(lower, args.confirm_steps):
            upper, lower = lower, lower - 1
        report.update(status='complete', largest_confirmed_batch=lower,
                      smallest_failed_batch=upper, confirm_steps=args.confirm_steps,
                      reached_cap=lower == args.max_batch_size)
        write_json(args.run_dir / 'summary.json', report)
        print(json.dumps({key: value for key, value in report.items() if key != 'trials'}, indent=2), flush=True)
    except BaseException as error:
        report.update(status='error', error=str(error))
        write_json(args.run_dir / 'summary.json', report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data_lerobot/dribench_south_all')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--max-batch-size', type=int, default=32)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--confirm-steps', type=int, default=10)
    parser.add_argument('--trial-timeout', type=int, default=1200)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--batch-size', type=int)
    args = parser.parse_args()
    if not 1 <= args.max_batch_size <= 32 or args.steps < 2 or args.confirm_steps < args.steps:
        parser.error('Require batch cap in [1,32], steps >= 2, and confirm-steps >= steps')
    args.model_path = args.model_path.expanduser().resolve()
    args.data = args.data.expanduser().resolve()
    args.run_dir = (args.run_dir or ROOT / 'eval_result/openvla-oft' /
                    datetime.now().strftime('batch_probe_%Y%m%d_%H%M%S')).resolve()
    if args.worker:
        return worker(args)
    run_search(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
