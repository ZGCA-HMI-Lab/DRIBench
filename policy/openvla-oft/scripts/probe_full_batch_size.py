"""Probe full-parameter OFT capacity with real FSDP optimizer updates.

With one GPU this uses CPU offload; with multiple GPUs it uses GPU FSDP shards.
These modes have different memory layouts and their limits are reported separately.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

OFT_DIR = Path(__file__).resolve().parents[1]
ROOT = OFT_DIR.parents[1]


def save(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def stop_process_tree(process, timeout=15):
    """torchrun workers may use separate process groups; clean up descendants too."""
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()
    psutil.wait_procs(children, timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--model-path', type=Path, default=Path('openvla/openvla-7b'))
    parser.add_argument('--data', type=Path, default=ROOT / 'data_lerobot/dribench_south_all')
    parser.add_argument('--max-batch-size', type=int, default=32)
    parser.add_argument('--start-batch-size', type=int, default=8)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--confirm-steps', type=int, default=5)
    parser.add_argument('--trial-timeout', type=int, default=1800)
    parser.add_argument('--cpu-offload', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--powers-of-two-only', action='store_true', help='Only test doubling candidates; never binary search')
    parser.add_argument('--sharding-strategy', choices=['full_shard', 'shard_grad_op'], default='full_shard')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    gpus = args.gpus.split(',')
    if len(set(gpus)) != len(gpus) or any(not item for item in gpus):
        parser.error('Provide a nonempty list of distinct GPU IDs')
    if not 1 <= args.max_batch_size <= 32 or args.start_batch_size < 1:
        parser.error('Batch cap must be in [1,32] and starting batch must be positive')
    if args.steps < 2 or args.confirm_steps < args.steps:
        parser.error('Require steps >= 2 and confirm-steps >= steps')
    if args.powers_of_two_only and any(n & (n - 1) for n in (args.start_batch_size, args.max_batch_size)):
        parser.error('Power-of-two mode requires power-of-two start and cap')
    if args.start_batch_size > args.max_batch_size or args.num_workers < 0:
        parser.error('Start must not exceed cap and workers must be nonnegative')
    args.cpu_offload = len(gpus) == 1 if args.cpu_offload is None else args.cpu_offload
    root = (args.run_dir or ROOT / 'eval_result/openvla-oft' /
            datetime.now().strftime('full_batch_probe_%Y%m%d_%H%M%S')).resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', training_mode='full', gpus=gpus, world_size=len(gpus),
                  cpu_offload=args.cpu_offload, gradient_checkpointing=True,
                  powers_of_two_only=args.powers_of_two_only, sharding_strategy=args.sharding_strategy,
                  num_workers=args.num_workers,
                  max_batch_size=args.max_batch_size, steps=args.steps, confirm_steps=args.confirm_steps,
                  grad_accumulation_steps=1, model_path=str(args.model_path.resolve()),
                  data=str(args.data.resolve()), trials=[])
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus,
        OPENVLA_ROBOT_PLATFORM='ALOHA', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
        HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TF_FORCE_GPU_ALLOW_GROWTH='true')
    environment['PYTHONPATH'] = str(OFT_DIR) + os.pathsep + environment.get('PYTHONPATH', '')
    save(root / 'summary.json', report)
    print(f'Full parameter capacity test: {len(gpus)} GPU(s), CPU offload={args.cpu_offload}', flush=True)
    print(f'Results: {root}', flush=True)

    def trial(batch, steps):
        for previous in report['trials']:
            if previous['batch_size'] == batch and previous['requested_steps'] == steps:
                return previous['status'] == 'passed'
        directory = root / f'bs_{batch}_steps_{steps}'
        directory.mkdir()
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes', '1',
            '--nproc-per-node', str(len(gpus)), str(OFT_DIR / 'vla-scripts/finetune_full.py'),
            '--vla_path', str(args.model_path.resolve()), '--data_root_dir', str(args.data.resolve()),
            '--run_dir', str(directory / 'train'), '--batch_size', str(batch),
            '--grad_accumulation_steps', '1', '--max_steps', str(steps), '--save_checkpoints', 'False',
            '--export_hf', 'False', '--log_freq', '1', '--gradient_checkpointing', 'True',
            '--cpu_offload', str(args.cpu_offload), '--lr_warmup_steps', '1000']
        command += ['--sharding_strategy', args.sharding_strategy, '--num_workers', str(args.num_workers)]
        print(f'Testing per-GPU batch={batch}, optimizer updates={steps}', flush=True)
        peak = {}
        started = time.monotonic()
        with (directory / 'train.log').open('w') as stream:
            process = subprocess.Popen(command, cwd=OFT_DIR, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    output = subprocess.check_output(['nvidia-smi', f'--id={args.gpus}',
                        '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True, timeout=10)
                    for line in output.splitlines():
                        gpu, used = (item.strip() for item in line.split(','))
                        peak[gpu] = max(peak.get(gpu, 0), int(used))
                    if time.monotonic() - started > args.trial_timeout:
                        raise TimeoutError(f'Batch {batch} exceeded {args.trial_timeout} seconds')
                    time.sleep(1)
            except BaseException:
                stop_process_tree(process)
                raise
        metrics_path = directory / 'train/metrics.jsonl'
        metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()] if metrics_path.exists() else []
        log = (directory / 'train.log').read_text()
        status = 'passed' if process.returncode == 0 and len(metrics) == steps else (
            'oom' if 'torch.cuda.OutOfMemoryError' in log or 'CUDA out of memory' in log else 'error')
        parameter_file = directory / 'train/parameters.json'
        parameters = json.loads(parameter_file.read_text()) if parameter_file.exists() else None
        if status == 'passed' and (not parameters or parameters['frozen'] != 0
                                  or parameters['trainable'] != parameters['total']):
            status = 'error'
        result = dict(batch_size=batch, requested_steps=steps, status=status,
            elapsed_seconds=round(time.monotonic() - started, 2), returncode=process.returncode,
            peak_total_gpu_mib=peak, optimizer_steps=metrics, parameters=parameters,
            log_path=str(directory / 'train.log'))
        save(directory / 'result.json', result)
        report['trials'].append(result)
        save(root / 'summary.json', report)
        print(f'Batch {batch}: {status}; GPU peaks (MiB): {peak}', flush=True)
        if status == 'error':
            raise RuntimeError(f'Training failed for a reason other than CUDA OOM; inspect {directory / "train.log"}')
        return status == 'passed'

    try:
        lower, upper = 0, None
        batch = min(args.start_batch_size, args.max_batch_size)
        while True:
            if not trial(batch, args.steps):
                upper = batch
                break
            lower = batch
            if batch == args.max_batch_size:
                break
            batch = min(batch * 2, args.max_batch_size)
        if upper is not None and not args.powers_of_two_only:
            while upper - lower > 1:
                batch = (upper + lower) // 2
                if trial(batch, args.steps):
                    lower = batch
                else:
                    upper = batch
        while lower > 0 and not trial(lower, args.confirm_steps):
            upper = lower
            lower = lower // 2 if args.powers_of_two_only else lower - 1
            if lower < args.start_batch_size:
                lower = 0
        report.update(status='complete', largest_confirmed_batch=lower,
                      smallest_failed_batch=upper, reached_cap=lower == args.max_batch_size)
        save(root / 'summary.json', report)
        print('COMPLETE ' + json.dumps({k:v for k,v in report.items() if k != 'trials'}), flush=True)
    except KeyboardInterrupt:
        report.update(status='stopped_by_user', reason='Capacity test interrupted by user')
        save(root / 'summary.json', report)
        print('Capacity test stopped by user; worker processes released.', flush=True)
        raise SystemExit(130)
    except BaseException as error:
        report.update(status='error', error=str(error))
        save(root / 'summary.json', report)
        raise


if __name__ == '__main__':
    main()
