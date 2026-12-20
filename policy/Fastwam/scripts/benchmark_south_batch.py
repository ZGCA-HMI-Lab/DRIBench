"""Measure single-GPU south FastWAM training capacity with real optimizer steps.

Each batch size runs in a fresh process. The production trainer is reused;
only checkpoint writing is disabled and memory/finite-value probes are added.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def gpu_memory(gpu):
    output = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}",
        "--query-gpu=name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True).strip().split(",")
    return dict(name=output[0].strip(), total_mib=int(output[1]),
                used_mib=int(output[2]), free_mib=int(output[3]))


def worker(args):
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from fastwam.runtime import build_datasets
    from fastwam.trainer import Wan22Trainer
    from fastwam.utils import misc
    from fastwam.utils.logging_config import setup_logging
    from fastwam.utils.pytorch_utils import set_global_seed

    class ProbeTrainer(Wan22Trainer):
        def save_checkpoint(self):
            return {"weights_path": None, "state_path": None}

    trial = Path(args.trial_dir).resolve()
    trial.mkdir(parents=True, exist_ok=True)
    result = dict(batch_size=args.batch_size, requested_steps=args.steps,
                  status="running", phase="initialization", steps=[])
    started = time.perf_counter()
    try:
        setup_logging()
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Probe must see exactly one GPU")
        torch.cuda.set_device(0)
        free, total = torch.cuda.mem_get_info()
        result.update(gpu=torch.cuda.get_device_name(0), total_gib=total / GIB,
                      initial_free_gib=free / GIB)
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
            cfg = compose(config_name="train", overrides=[
                "task=robotwin_south", f"batch_size={args.batch_size}",
                f"output_dir={trial}", "num_workers=0", "max_steps=20000",
                "gradient_accumulation_steps=1", "save_every=0", "eval_every=0",
                "log_every=1", "resume=null", "wandb.enabled=false",
            ])
        misc.register_work_dir(trial)
        OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), trial / "config.yaml")
        set_global_seed(cfg.seed)
        result["phase"] = "model_loading"
        model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda:0")
        train_data, val_data = build_datasets(cfg.data)
        trainer = ProbeTrainer(model, train_data, val_data, cfg=cfg)
        if trainer.accelerator.num_processes != 1 or trainer.accelerator.state.deepspeed_plugin is not None:
            raise RuntimeError("This probe measures the native single-GPU training path")
        result["initialization_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
        result["initialization_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        # Preserve the real 20000-step scheduler (including warmup), but stop
        # this training run after the requested number of optimizer updates.
        trainer.max_steps = args.steps
        real_loss = trainer.model.training_loss
        real_clip = trainer.accelerator.clip_grad_norm_
        real_zero = trainer.optimizer.zero_grad
        step_state = {}

        def measured_loss(sample, *positional, **keywords):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            step_state.clear()
            step_state["start"] = time.perf_counter()
            result["phase"] = "forward"
            loss, metrics = real_loss(sample, *positional, **keywords)
            if not torch.isfinite(loss.detach()).all().item():
                raise FloatingPointError("Non-finite training loss")
            step_state["loss"] = float(loss.detach().float().item())
            result["phase"] = "backward"
            return loss, metrics

        def measured_clip(*positional, **keywords):
            result["phase"] = "gradient_clip"
            norm = real_clip(*positional, **keywords)
            norm_value = float(torch.as_tensor(norm).detach().float().item())
            if not __import__("math").isfinite(norm_value):
                raise FloatingPointError("Non-finite gradient norm")
            step_state["grad_norm"] = norm_value
            result["phase"] = "optimizer_update"
            return norm

        def measured_zero(*positional, **keywords):
            returned = real_zero(*positional, **keywords)
            torch.cuda.synchronize()
            free_now, _ = torch.cuda.mem_get_info()
            row = dict(step=len(result["steps"]) + 1,
                       compute_seconds=time.perf_counter() - step_state["start"],
                       loss=step_state["loss"], grad_norm=step_state["grad_norm"],
                       peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                       peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
                       device_free_after_step_gib=free_now / GIB)
            result["steps"].append(row)
            result["phase"] = "between_steps"
            save_json(trial / "result.json", result)
            print("BATCH_PROBE " + json.dumps(row), flush=True)
            return returned

        trainer.model.training_loss = measured_loss
        trainer.accelerator.clip_grad_norm_ = measured_clip
        trainer.optimizer.zero_grad = measured_zero
        trainer.train()
        if len(result["steps"]) != args.steps:
            raise RuntimeError("Trainer completed an unexpected number of updates")
        result.update(status="passed", phase="complete")
    except torch.cuda.OutOfMemoryError as exc:
        result.update(status="oom", error=str(exc))
        traceback.print_exc()
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if torch.cuda.is_initialized():
            result["last_phase_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
            result["last_phase_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        result["wall_seconds"] = time.perf_counter() - started
        result["peak_allocated_gib"] = max(
            [result.get("initialization_peak_allocated_gib", 0), result.get("last_phase_peak_allocated_gib", 0)]
            + [row["peak_allocated_gib"] for row in result["steps"]])
        result["peak_reserved_gib"] = max(
            [result.get("initialization_peak_reserved_gib", 0), result.get("last_phase_peak_reserved_gib", 0)]
            + [row["peak_reserved_gib"] for row in result["steps"]])
        save_json(trial / "result.json", result)
    return 0 if result["status"] == "passed" else 2 if result["status"] == "oom" else 1


def controller(args):
    if not 1 <= args.max_batch_size <= 32 or args.steps < 2 or args.confirm_steps < args.steps:
        raise ValueError("Use max batch <=32, >=2 trial steps, and >=trial steps for confirmation")
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new benchmark directory: {output}")
    initial_gpu = gpu_memory(args.gpu)
    if initial_gpu["used_mib"] > 2048:
        raise RuntimeError(f"GPU is occupied; a capacity measurement requires a free GPU: {initial_gpu}")
    output.mkdir(parents=True)
    summary = dict(started_at=datetime.now().astimezone().isoformat(), gpu=initial_gpu,
                   mode="native_single_gpu_bf16_adamw", gradient_checkpointing=True,
                   image_shape=[3, 9, 384, 320], action_shape=[32, 14],
                   max_batch_size=args.max_batch_size, probe_steps=args.steps,
                   confirmation_steps=args.confirm_steps, trials=[], status="running")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED="1")
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "ACCELERATE_USE_DEEPSPEED",
                "ACCELERATE_USE_FSDP", "ACCELERATE_MIXED_PRECISION", "DEEPSPEED_CONFIG_FILE"):
        env.pop(key, None)

    def trial(batch, steps, label):
        path = output / f"{len(summary['trials']) + 1:02d}_bs{batch}_{label}"
        print(f"START batch_size={batch} optimizer_steps={steps} log={path / 'train.log'}", flush=True)
        path.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--batch-size", str(batch),
                   "--steps", str(steps), "--trial-dir", str(path)]
        with (path / "train.log").open("w") as log:
            completed = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        result_path = path / "result.json"
        data = json.loads(result_path.read_text()) if result_path.exists() else dict(
            batch_size=batch, requested_steps=steps, status="error",
            error=f"Worker exited {completed.returncode} without result.json")
        data.update(label=label, trial_dir=str(path), returncode=completed.returncode)
        summary["trials"].append(data)
        save_json(output / "summary.json", summary)
        print(f"RESULT batch_size={batch} status={data['status']} peak_allocated_gib="
              f"{data.get('peak_allocated_gib')} completed_steps={len(data.get('steps', []))}", flush=True)
        if data["status"] not in ("passed", "oom"):
            raise RuntimeError(f"Unexpected probe failure: {data.get('error')}; inspect {path / 'train.log'}")
        return data

    try:
        grid = sorted({batch for batch in (1, 2, 4, 8, 16, 32, args.max_batch_size)
                       if batch <= args.max_batch_size})
        for batch in grid:
            trial(batch, args.steps, "grid")
        passed = [item["batch_size"] for item in summary["trials"] if item["status"] == "passed"]
        if not passed:
            raise RuntimeError("Even batch size 1 failed; no supported batch size found")
        low = max(passed)
        failed_above = [item["batch_size"] for item in summary["trials"]
                        if item["status"] == "oom" and item["batch_size"] > low]
        high = min(failed_above) if failed_above else args.max_batch_size + 1
        while high - low > 1:
            middle = (low + high) // 2
            result = trial(middle, args.steps, "boundary")
            if result["status"] == "passed":
                low = middle
            else:
                high = middle
        summary["largest_short_probe_batch_size"] = low
        while low >= 1:
            result = trial(low, args.confirm_steps, "confirmation")
            if result["status"] == "passed":
                summary["largest_confirmed_batch_size"] = low
                break
            low -= 1
        if low < 1:
            raise RuntimeError("No batch size passed the longer confirmation")
        summary.update(status="complete", finished_at=datetime.now().astimezone().isoformat())
    except BaseException as exc:
        summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(output / "summary.json", summary)
    print(f"CONFIRMED maximum batch size <= {args.max_batch_size}: {low}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--confirm-steps", type=int, default=20)
    parser.add_argument("--output-dir", default=f"runs/batch_capacity_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--trial-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(worker(args))
    controller(args)


if __name__ == "__main__":
    main()
