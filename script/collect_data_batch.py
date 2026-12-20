"""Schedule independent collection processes across GPUs without changing task logic."""

import argparse
import collections
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    def interrupted_signal(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted_signal)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", default=["demo_hard"],
                        help="One or more configuration names, without .yml.")
    parser.add_argument("--task-list", type=Path, default=ROOT / "envs/task/task_list.txt")
    parser.add_argument("--tasks", nargs="+", help="Use these tasks instead of the task list.")
    parser.add_argument("--gpus", nargs="+", default=["0"], help="nvidia-smi GPU indices.")
    parser.add_argument("--workers-per-gpu", type=positive, default=5,
                        help="Maximum concurrent collection processes per GPU (default: 5).")
    parser.add_argument("--episodes", type=positive)
    parser.add_argument("--save-path", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--job-timeout", type=positive, help="Optional per-task time limit in seconds.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tasks = args.tasks or [line.strip() for line in args.task_list.read_text().splitlines()
                           if line.strip() and not line.lstrip().startswith("#")]
    if not tasks or len(set(tasks)) != len(tasks):
        parser.error("provide a nonempty list of unique task names")
    task_groups = {}
    for group in ("independent", "sequential", "collaborative"):
        path = ROOT / "envs/task" / f"{group}_task.txt"
        if not path.is_file():
            parser.error(f"missing task classification file: {path}")
        task_groups[group] = {line.strip() for line in path.read_text().splitlines()
                              if line.strip() and not line.lstrip().startswith("#")}
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be unique")
    if len(set(args.config)) != len(args.config):
        parser.error("configuration names must be unique")
    import yaml
    configs = {}
    for name in args.config:
        path = ROOT / "task_config" / f"{name}.yml"
        if Path(name).name != name or not path.is_file():
            parser.error(f"unknown configuration: {name}")
        config = yaml.safe_load(path.read_text())
        save_root = args.save_path or Path(config["save_path"])
        if not save_root.is_absolute():
            save_root = ROOT / save_root
        configs[name] = {"episodes": args.episodes or config["episode_num"],
                         "save_root": save_root.resolve()}
    if args.dry_run:
        gpu_uuids = dict.fromkeys(args.gpus)
    else:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        gpu_uuids = dict(tuple(part.strip() for part in line.split(","))
                         for line in query.stdout.splitlines())
    for gpu in args.gpus:
        if gpu not in gpu_uuids:
            parser.error(f"GPU {gpu} is unavailable; available indices: {list(gpu_uuids)}")
    jobs = {}
    skipped = []
    for task in tasks:
        groups = [group for group, members in task_groups.items() if task in members]
        error = None
        if not groups:
            error = "task is absent from all three classification files"
        elif len(groups) > 1:
            error = f"task appears in multiple classification files: {groups}"
        elif Path(task).name != task or not (ROOT / "envs/task" / f"{task}.py").is_file():
            error = "task module does not exist or task name is invalid"
        for name, config in configs.items():
            if error:
                skipped.append({"task": task, "config": name, "status": "skipped",
                                "error": error})
                continue
            parallel_replay = groups[0] == "independent"
            command = [sys.executable, "script/collect_data.py", task, name,
                       "--episodes", str(config["episodes"]),
                       "--save-path", str(config["save_root"]),
                       "--render-device", "cuda:0"]
            command.append("--parallel-replay" if parallel_replay else "--no-parallel-replay")
            jobs[f"{task}/{name}"] = {
                "task": task, "config": name, "episodes": config["episodes"],
                "group": groups[0], "parallel_replay": parallel_replay,
                "output": config["save_root"] / task / name, "command": command,
            }
    if args.dry_run:
        print(json.dumps({"gpus": args.gpus, "workers_per_gpu": args.workers_per_gpu,
                          "configs": args.config, "job_count": len(jobs),
                          "skipped": skipped,
                          "commands": {key: job["command"] for key, job in jobs.items()}}, indent=2))
        return
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = args.log_dir or next(iter(configs.values()))["save_root"] / ".collection_logs" / stamp
    log_dir.mkdir(parents=True, exist_ok=False)
    pending = collections.deque(jobs)
    active = []
    results = list(skipped)
    if skipped:
        (log_dir / "errors.json").write_text(json.dumps(skipped, indent=2))
        for item in skipped:
            print(f"ERROR SKIP {item['task']}/{item['config']}: {item['error']}",
                  file=sys.stderr, flush=True)
    (log_dir / "summary.json").write_text(json.dumps(
        {"gpus": args.gpus, "configs": args.config, "workers_per_gpu": args.workers_per_gpu,
         "pending": list(pending), "active": [], "results": results}, indent=2))
    started = time.monotonic()
    interrupted = False
    try:
        while pending or active:
            for gpu in args.gpus:
                while pending and sum(job["gpu"] == gpu for job in active) < args.workers_per_gpu:
                    job_id = pending.popleft()
                    spec = jobs[job_id]
                    task, name, output = spec["task"], spec["config"], spec["output"]
                    output.mkdir(parents=True, exist_ok=True)
                    lock = open(output / ".collection.lock", "a")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        results.append({"task": task, "config": name, "gpu": gpu, "status": "locked",
                                        "error": "another batch owns this output directory"})
                        continue
                    log_path = log_dir / name / f"{task}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = open(log_path, "w")
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=gpu_uuids[gpu], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                               PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
                    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
                    try:
                        process = subprocess.Popen(spec["command"], cwd=ROOT, env=env,
                                                   stdout=log, stderr=subprocess.STDOUT,
                                                   start_new_session=True)
                    except BaseException:
                        log.close()
                        lock.close()
                        raise
                    active.append({"task": task, "config": name, "id": job_id,
                                   "group": spec["group"], "parallel_replay": spec["parallel_replay"],
                                   "episodes": spec["episodes"], "log_path": log_path,
                                   "gpu": gpu, "process": process,
                                   "log": log, "lock": lock, "start": time.monotonic(),
                                   "output": output})
                    print(f"START GPU {gpu}: {job_id}, PID {process.pid}", flush=True)
            for job in list(active):
                process = job["process"]
                timed_out = args.job_timeout and time.monotonic() - job["start"] > args.job_timeout
                if timed_out and process.poll() is None:
                    stop_process(process)
                code = process.poll()
                if code is None:
                    continue
                job["log"].close()
                job["lock"].close()
                output = job["output"]
                episodes = job["episodes"]
                data_count = sum((output / "data" / f"episode{i}.hdf5").is_file()
                                 for i in range(episodes))
                language_count = sum((output / "instructions" / f"episode{i}.json").is_file()
                                     for i in range(episodes))
                success = code == 0 and data_count == language_count == episodes
                result = {"task": job["task"], "config": job["config"],
                          "group": job["group"], "parallel_replay": job["parallel_replay"],
                          "episodes": episodes, "gpu": job["gpu"], "exit_code": code,
                          "status": "success" if success else "failed", "timed_out": bool(timed_out),
                          "elapsed_seconds": round(time.monotonic() - job["start"], 2),
                          "data_episodes": data_count, "language_episodes": language_count,
                          "output": str(output), "log": str(job["log_path"])}
                results.append(result)
                active.remove(job)
                print(f"{result['status'].upper()} GPU {job['gpu']}: {job['id']} "
                      f"({result['elapsed_seconds']}s)", flush=True)
            (log_dir / "summary.json").write_text(json.dumps(
                {"gpus": args.gpus, "configs": args.config, "workers_per_gpu": args.workers_per_gpu,
                 "elapsed_seconds": round(time.monotonic() - started, 2),
                 "pending": list(pending), "active": [job['id'] for job in active],
                 "results": results}, indent=2))
            if pending or active:
                time.sleep(1)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        for job in active:
            stop_process(job["process"])
            job["log"].close()
            job["lock"].close()
            results.append({"task": job["task"], "config": job["config"],
                            "gpu": job["gpu"], "status": "cancelled"})
        if active or interrupted:
            (log_dir / "summary.json").write_text(json.dumps(
                {"gpus": args.gpus, "configs": args.config, "workers_per_gpu": args.workers_per_gpu,
                 "interrupted": interrupted, "pending": list(pending),
                 "active": [], "results": results}, indent=2))
        print(f"Logs and results: {log_dir}", flush=True)
    if interrupted:
        sys.exit(130)
    if any(result["status"] != "success" for result in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
