"""Run one tmux session per GPU and monitor evaluation in the foreground."""

import argparse
import csv
from datetime import datetime
import json
import re
import shlex
import shutil
import signal
import subprocess
import time

from eval_single_gpu import ROOT, add_common_arguments, check_port, conda_command, gpu_devices, load_settings, selected_settings, summarize, timing_progress, write_report


def assign_tasks(tasks, gpus, costs=None):
    queues = {gpu: [] for gpu in gpus}
    if costs and len(gpus) > 1:
        loads = dict.fromkeys(gpus, 0)
        for task in sorted(tasks, key=costs.__getitem__, reverse=True):
            gpu = min(gpus, key=loads.get)
            queues[gpu].append(task)
            loads[gpu] += costs[task]
    else:
        for index, task in enumerate(tasks):
            queues[gpus[index % len(gpus)]].append(task)
    return {gpu: queue for gpu, queue in queues.items() if queue}


def monitor(directory, sessions):
    plan = json.loads((directory / 'plan.json').read_text())
    previous = None
    while True:
        reports, results, snapshots = [], [], []
        for gpu in plan['assignments']:
            path = directory / f'gpu_{gpu}' / 'summary.json'
            report = json.loads(path.read_text()) if path.exists() else {}
            pane = subprocess.run(['tmux', 'display-message', '-p', '-t', f'{sessions[gpu]}:eval',
                                   '#{pane_dead}|#{pane_dead_status}|#{pane_dead_signal}'],
                                  capture_output=True, text=True)
            status = report.get('status', 'starting')
            values = pane.stdout.strip().split('|')
            dead = values[0] == '1'
            if pane.returncode:
                status = 'error'
            elif not dead:
                # A saved complete report can belong to the previous run.
                # Wait for this worker to exit, including resume and cleanup.
                status = 'running'
            elif values[1:] != ['0', ''] or status != 'complete':
                status = 'error'
            reports.append(dict(gpu=gpu, status=status, active_tasks=report.get('active_tasks', [])))
            results.extend(report.get('results', []))
            snapshots.extend(report.get('active_results', []))
        state = 'running' if any(row['status'] in ('starting', 'running') for row in reports) else (
            'complete' if all(row['status'] == 'complete' for row in reports) else 'error')
        summary = summarize(results, snapshots, len(plan['tasks']) * len(plan['settings']), plan['episodes'], state, policy=plan['policy'], gpus=reports, sessions=sessions)
        write_report(directory, summary)
        progress = (summary['tasks_completed'], summary['episodes_completed'], state)
        if progress != previous:
            line = (f'Task-scenes {summary["tasks_completed"]}/{summary["tasks_total"]} | '
                    f'episodes {summary["episodes_completed"]}/{summary["episodes_total"]} | '
                    f'success {summary["episodes_success"]} | failed {summary["episodes_failed"]} | '
                    f'errors {summary["episodes_errors"]}' + timing_progress(summary) + f' | {state}')
            print(line, flush=True)
            with (directory / 'monitor.log').open('a') as log:
                log.write(line + '\n')
            previous = progress
        if state != 'running':
            return state
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.set_defaults(episodes=50)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--port-base', type=int, default=19000)
    parser.add_argument('--session', help='Prefix for per-GPU tmux session names')
    args = parser.parse_args()
    config, runtime, tasks = load_settings(args)
    gpus = args.gpus.split(',')
    if len(set(gpus)) != len(gpus) or any(not gpu.isdigit() for gpu in gpus):
        raise ValueError('--gpus requires unique integer GPU indices')
    costs = None
    if runtime.get('backend') == 'fast_rua':
        with (ROOT / 'policy/FastRUA/task_seconds.csv').open() as handle:
            costs = {row['task']: int(row['seconds']) for row in csv.DictReader(handle)}
        if set(tasks) - costs.keys():
            costs = None
    assignments = assign_tasks(tasks, gpus, costs)
    if args.resume and args.run_dir and (args.run_dir / 'recovery_assignments.json').exists():
        assignments = json.loads((args.run_dir / 'recovery_assignments.json').read_text())
        if list(assignments) != gpus or sorted(sum(assignments.values(), [])) != sorted(tasks):
            raise ValueError('Recovery must assign every task exactly once')
    ports_per_gpu = 2 if runtime.get('backend') == 'fast_rua' else 1
    session = args.session or f'{args.policy}_eval_{datetime.now().strftime("%m%d_%H%M%S")}'
    if not re.fullmatch(r'[A-Za-z0-9_-]+', session):
        raise ValueError('Session name may only contain letters, numbers, underscore and hyphen')
    sessions = {gpu: f'{session}_gpu_{gpu}' for gpu in assignments}
    directory = (args.run_dir or ROOT / 'eval_result' / args.policy / datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    plan = dict(policy=args.policy, config=config, runtime=runtime, tasks=tasks, assignments=assignments,
                settings=selected_settings(args.setting),
                episodes=args.episodes, workers_per_gpu=args.workers, seed=args.seed,
                memory_fraction=args.memory_fraction, port_base=args.port_base, sim_env=args.sim_env,
                task_timeout=args.task_timeout)
    commands = {}
    for index, (gpu, selected) in enumerate(assignments.items()):
        gpu_dir = directory / f'gpu_{gpu}'
        command = [ROOT / 'script/eval_single_gpu.py', '--policy', args.policy, '--tasks', *selected,
                   '--gpu', gpu, '--port', str(args.port_base + index * ports_per_gpu), '--setting', args.setting,
                   '--episodes', str(args.episodes), '--workers', str(args.workers), '--seed', str(args.seed),
                   '--model-env', runtime['model_env'], '--sim-env', args.sim_env,
                   '--conda-base', args.conda_base, '--memory-fraction', str(args.memory_fraction), '--run-dir', gpu_dir]
        if args.config:
            command += ['--config', args.config.resolve()]
        if args.task_timeout is not None:
            command += ['--task-timeout', str(args.task_timeout)]
        for value in args.set:
            command += ['--set', value]
        # All model servers must evaluate the checkpoint selected by the
        # parent, even while training publishes newer checkpoints.
        for key in runtime.get('pin_config_keys', []):
            command += ['--set', f'{key}={json.dumps(config[key])}']
        if args.resume and (gpu_dir / 'plan.json').exists():
            command += ['--resume']
        commands[gpu] = conda_command(args.conda_base, args.sim_env, *command)
        if runtime.get('backend') == 'fast_rua':
            # tmux may have inherited a different environment from an older session.
            commands[gpu] = ['env', f"FAST_RUA_ROOT={runtime['harness_root']}/..",
                             f"RUA_WEIGHTS={runtime['weights']}", *commands[gpu]]
    if args.dry_run:
        print(json.dumps(dict(plan, sessions=sessions, directory=str(directory),
                              commands={gpu: shlex.join(command) for gpu, command in commands.items()}), ensure_ascii=False, indent=2))
        return
    if shutil.which('tmux') is None:
        raise RuntimeError('tmux is not installed')
    if not (args.conda_base / 'etc/profile.d/conda.sh').is_file():
        raise FileNotFoundError(f'Invalid Conda base: {args.conda_base}')
    missing = set(assignments) - gpu_devices().keys()
    if missing:
        raise ValueError(f'Unavailable GPUs: {sorted(missing)}')
    for index in range(len(assignments) * ports_per_gpu):
        check_port(args.port_base + index)
    for name in sessions.values():
        if subprocess.run(['tmux', 'has-session', '-t', '='+name], capture_output=True).returncode == 0:
            raise ValueError(f'tmux session already exists: {name}')
    if args.resume:
        if json.loads((directory / 'plan.json').read_text()) != plan:
            raise ValueError('Resume configuration or task assignments differ from saved plan')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    def interrupted(signum, frame):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    created = []
    try:
        for gpu, command in commands.items():
            name = sessions[gpu]
            shell = f'exec > >(tee -a {shlex.quote(str(directory / ("gpu_"+gpu+".log")))}) 2>&1; exec {shlex.join(command)}'
            subprocess.run(['tmux', 'new-session', '-d', '-s', name, '-n', 'eval', '-c', str(ROOT)], check=True)
            created.append(name)
            subprocess.run(['tmux', 'set-window-option', '-t', f'{name}:eval', 'remain-on-exit', 'on'], check=True)
            subprocess.run(['tmux', 'respawn-pane', '-k', '-t', f'{name}:eval',
                            shlex.join(['bash', '--noprofile', '--norc', '-c', shell])], check=True)
            print(f'GPU {gpu}: tmux attach -t {name}', flush=True)
        print(f'Results: {directory}\n'
              f'{len(tasks)} tasks x {len(plan["settings"])} scenes x {args.episodes} episodes; '
              f'{len(assignments)} GPUs x {args.workers} concurrent tasks\n'
              'Waiting in foreground until all GPU evaluations finish.', flush=True)
        state = monitor(directory, sessions)
    except BaseException:
        for name in created:
            subprocess.run(['tmux', 'kill-session', '-t', '='+name], capture_output=True)
        path = directory / 'summary.json'
        if path.exists():
            summary = json.loads(path.read_text())
            summary['status'] = 'interrupted'
            write_report(directory, summary)
        raise
    if state != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
