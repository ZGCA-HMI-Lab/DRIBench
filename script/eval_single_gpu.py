"""Evaluate selected tasks on one GPU, sharing one model server."""

import argparse
from collections import deque
import csv
import importlib.util
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL_TASKS = frozenset((ROOT / 'envs/task/sequential_task.txt').read_text().split())
INDEPENDENT_TASKS = frozenset((ROOT / 'envs/task/independent_task.txt').read_text().split())
COLLABORATIVE_TASKS = frozenset((ROOT / 'envs/task/collaborative_task.txt').read_text().split())


def sequential_metrics(episodes):
    eligible = [row for row in episodes if row['task'] in SEQUENTIAL_TASKS
                and row['status'] in ('success', 'failed')]
    measured = [row for row in eligible if isinstance(row.get('early_start'), bool)]
    early = sum(row['early_start'] for row in measured)
    late_measured = [row for row in eligible if isinstance(row.get('late_start'), bool)]
    late = sum(row['late_start'] for row in late_measured)
    return dict(sequential_episodes=len(eligible), early_start_measured_episodes=len(measured),
                early_start_missing_episodes=len(eligible) - len(measured), early_start_episodes=early,
                early_start_rate=early / len(measured) if measured else None,
                late_start_measured_episodes=len(late_measured),
                late_start_missing_episodes=len(eligible) - len(late_measured),
                late_start_episodes=late,
                late_start_rate=late / len(late_measured) if late_measured else None)


def interference_metrics(episodes):
    independent = [row for row in episodes if row['task'] in INDEPENDENT_TASKS]
    eligible = [row for row in independent if row['status'] in ('success', 'failed')]
    measured = [row for row in eligible if isinstance(row.get('interference'), bool)]
    interfered = sum(row['interference'] for row in measured)
    return dict(independent_episodes=len(eligible), interference_measured_episodes=len(measured),
                interference_missing_episodes=len(eligible) - len(measured), interference_episodes=interfered,
                interference_incomplete_episodes=sum(row.get('interference_exclusion_reason') ==
                                                     'north_trace_incomplete' for row in eligible),
                interference_error_episodes=sum(row['status'] == 'error' for row in independent),
                interference_rate=interfered / len(measured) if measured else None)


def collaboration_metrics(episodes):
    rows = [row for row in episodes if row['task'] in COLLABORATIVE_TASKS]
    eligible = [row for row in rows if row['status'] in ('success', 'failed')]
    measured = [row for row in eligible if isinstance(row.get('interaction_failure'), bool)]
    failed = [row for row in eligible if row['status'] == 'failed']
    failures = sum(row.get('interaction_failure') is True for row in failed)
    own = sum(row.get('south_action_failure') is True
              or row.get('failure_subcategory') == 'south_action_failure' for row in failed)
    classified = sum(isinstance(row.get('interaction_failure'), bool) for row in failed)
    return dict(collaborative_episodes=len(eligible), interaction_failure_episodes=failures,
                collaborative_failed_episodes=len(failed),
                interaction_failure_measured_episodes=len(measured),
                interaction_failure_missing_episodes=len(eligible) - len(measured),
                collaboration_error_episodes=sum(row['status'] == 'error' for row in rows),
                interaction_failure_rate=failures / len(failed) if failed else None,
                south_action_failure_episodes=own,
                south_action_failure_rate=own / len(failed) if failed and classified else None,
                collaboration_classified_failure_episodes=classified,
                collaboration_unclassified_failure_episodes=len(failed) - classified)


def evaluation_metrics(episodes):
    return dict(**sequential_metrics(episodes), **interference_metrics(episodes), **collaboration_metrics(episodes))


def timing_progress(report):
    interference = ''
    if report['collaborative_episodes'] or report['collaboration_error_episodes']:
        rate = report['interaction_failure_rate']
        value = f'{rate:.1%}' if rate is not None else 'unavailable'
        interference = (f' | interaction_failure {report["interaction_failure_episodes"]}/'
                        f'{report["collaborative_failed_episodes"]} ({value}); '
                        f'unlocalized {report["interaction_failure_missing_episodes"]}; '
                        f'errors {report["collaboration_error_episodes"]}; '
                        f'own_action {report["south_action_failure_episodes"]}, '
                        f'unclassified_failures {report["collaboration_unclassified_failure_episodes"]}')
    if report['independent_episodes'] or report['interference_error_episodes']:
        rate = report['interference_rate']
        value = f'{rate:.1%}' if rate is not None else 'unavailable'
        interference += (f' | interference {report["interference_episodes"]}/'
                        f'{report["interference_measured_episodes"]} ({value}); '
                        f'missing {report["interference_missing_episodes"]}; '
                        f'incomplete {report["interference_incomplete_episodes"]}; '
                        f'errors {report["interference_error_episodes"]}')
    if not report['sequential_episodes']:
        return interference
    rate = report['early_start_rate']
    value = f'{rate:.1%}' if rate is not None else 'unavailable'
    late_rate = report['late_start_rate']
    late_value = f'{late_rate:.1%}' if late_rate is not None else 'unavailable'
    return (f' | early_start {report["early_start_episodes"]}/{report["early_start_measured_episodes"]} '
            f'({value}); missing {report["early_start_missing_episodes"]}'
            f' | late_start {report["late_start_episodes"]}/{report["late_start_measured_episodes"]}'
            f' ({late_value}); missing {report["late_start_missing_episodes"]}') + interference


def add_common_arguments(parser):
    parser.add_argument('--policy', default='pi05')
    parser.add_argument('--config', type=Path, help='Defaults to policy/<policy>/deploy_policy.yml')
    parser.add_argument('--tasks', nargs='+', default=['all'])
    parser.add_argument('--setting', required=True, choices=['demo_easy', 'demo_hard', 'all'],
                        help='Required scene selection; all evaluates both scenes')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--workers', type=int, default=2, help='Concurrent tasks per GPU')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--model-env', help='Conda environment; overrides eval_runtime.model_env')
    parser.add_argument('--sim-env', default='dribench')
    parser.add_argument('--conda-base', type=Path, default=Path(os.environ.get(
        'DRIBENCH_CONDA_BASE', Path(os.environ['CONDA_EXE']).resolve().parents[1] if os.environ.get('CONDA_EXE') else Path.home() / 'miniconda3')))
    parser.add_argument('--memory-fraction', type=float, default=.4)
    parser.add_argument('--task-timeout', type=float, help='Seconds per task; default 1200 * episodes')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='Policy config override; repeatable')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--resume', action='store_true', help='Keep completed tasks; restart incomplete/error tasks')
    parser.add_argument('--dry-run', action='store_true')


def selected_settings(setting):
    return ['demo_easy', 'demo_hard'] if setting == 'all' else [setting]


def load_settings(args):
    if args.episodes < 1 or args.workers < 1 or not 0 < args.memory_fraction < 1:
        raise ValueError('episodes/workers must be positive; memory-fraction must lie between 0 and 1')
    if args.task_timeout is not None and args.task_timeout <= 0:
        raise ValueError('task-timeout must be positive')
    if args.resume and args.run_dir is None:
        raise ValueError('--resume requires --run-dir')
    config_path = args.config or ROOT / 'policy' / args.policy / 'deploy_policy.yml'
    config = yaml.safe_load(config_path.read_text())
    if config['policy_name'] != args.policy:
        raise ValueError('policy_name in config differs from --policy')
    runtime = config.pop('eval_runtime', {})
    for override in args.set:
        key, sep, value = override.partition('=')
        if not sep or not key or key in ('policy_name', 'task_name', 'task_config', 'test_num', 'seed', 'port', 'eval_runtime'):
            raise ValueError(f'Invalid/reserved --set: {override}')
        config[key] = yaml.safe_load(value)
    config.update(task_config=selected_settings(args.setting)[0], test_num=args.episodes, seed=args.seed)
    model_env = args.model_env or runtime.get('model_env')
    if not model_env:
        raise ValueError('Provide --model-env or eval_runtime.model_env in the policy config')
    runtime['model_env'] = model_env
    if args.policy == 'Fastwam':
        for key, value in runtime['env'].items():
            if str(value).startswith(('policy/', 'data_lerobot/')):
                runtime['env'][key] = os.environ.get(key, str(ROOT / value))
    if runtime.get('backend') == 'fast_rua':
        rua = Path(os.environ.get('FAST_RUA_ROOT', ROOT / 'policy/FastRUA')).resolve()
        runtime['harness_root'] = str(rua / 'harness')
        runtime['weights'] = str(Path(os.environ.get('RUA_WEIGHTS', rua / 'pretrained_model')).resolve())
        if Path(runtime['weights']).name.lower() == 'fast-rua-27b-rl':
            config['harness']['model'] = 'fast-rua-27b-rl'
        turns = config.pop('max_turns', config['harness']['max_turns'])
        if type(turns) is not int or turns < 1 or config['harness'].get('script'):
            raise ValueError('Fast-RUA requires positive max_turns and model-driven evaluation')
        config['harness']['max_turns'] = turns
    if runtime.get('config_resolver'):
        # A policy can pin training artifacts before workers start. The
        # resolver must remain importable in the lightweight simulator env.
        if args.resume and args.run_dir:
            saved = json.loads((args.run_dir / 'plan.json').read_text())['config']
            overridden = {value.partition('=')[0] for value in args.set}
            for key in runtime.get('pin_config_keys', []):
                if key not in overridden:
                    config[key] = saved[key]
        path = ROOT / runtime['config_resolver']
        spec = importlib.util.spec_from_file_location('_eval_config_resolver', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = module.resolve_config(config, dry_run=args.dry_run)
    known = [line.strip() for line in (ROOT / 'envs/task/task_list.txt').read_text().splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    requested = known if args.tasks == ['all'] else args.tasks
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(known):
        raise ValueError('Select unique tasks from envs/task/task_list.txt, or use --tasks all')
    tasks = [task for task in known if task in requested]
    for setting in selected_settings(args.setting):
        if not (ROOT / 'task_config' / f'{setting}.yml').is_file():
            raise ValueError(f'Unknown setting: {setting}')
    return config, runtime, tasks


def gpu_devices():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                      '--format=csv,noheader,nounits'], text=True)
    return dict(tuple(part.strip() for part in line.split(',')) for line in output.splitlines())


def check_port(port):
    if not 1024 <= port <= 65535:
        raise ValueError(f'Invalid RPC port: {port}')
    with socket.socket() as sock:
        # Allow immediate resume after HTTP connections enter TIME_WAIT.
        # listen() still rejects ports owned by a running service.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('localhost', port))
        sock.listen()


def conda_command(base, environment, *arguments):
    prefix = Path(environment).expanduser()
    if prefix.is_absolute() and (prefix / "pyvenv.cfg").is_file():
        return [str(prefix / "bin/python"), "-u", *map(str, arguments)]
    return ['bash', '--noprofile', '--norc', '-c',
            'source "$1/etc/profile.d/conda.sh" && conda activate "$2" && shift 2 && exec python -u "$@"',
            'eval', str(base), environment, *map(str, arguments)]


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def write_report(directory, report):
    temporary = directory / 'summary.json.tmp'
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(directory / 'summary.json')
    for name, rows, fields in (
        ('summary', report['results'], ['gpu', 'setting', 'task', 'status', 'episodes_completed', 'episodes_success',
                                       'episodes_failed', 'episodes_errors', 'success_rate', 'error',
                                       'elapsed_seconds', 'episodes_path', 'log_path']),
        ('episodes', report['episode_results'], ['gpu', 'setting', 'task', 'episode_index', 'seed', 'status',
                                                'failure_reason', 'policy_steps', 'physics_steps', 'video_path', 'error']),
    ):
        fields = fields + (['sequential_episodes', 'early_start_measured_episodes', 'early_start_missing_episodes',
                            'early_start_episodes', 'early_start_rate',
                            'late_start_episodes', 'late_start_rate', 'late_start_measured_episodes',
                            'late_start_missing_episodes',
                            'independent_episodes', 'interference_measured_episodes', 'interference_missing_episodes',
                            'interference_episodes', 'interference_incomplete_episodes', 'interference_error_episodes',
                            'interference_rate', 'collaborative_episodes', 'collaborative_failed_episodes',
                            'interaction_failure_episodes',
                            'interaction_failure_measured_episodes', 'interaction_failure_missing_episodes',
                            'south_action_failure_episodes', 'collaboration_error_episodes',
                            'interaction_failure_rate', 'south_action_failure_rate',
                            'collaboration_classified_failure_episodes',
                            'collaboration_unclassified_failure_episodes'] if name == 'summary' else
                           ['late_start', 'late_start_threshold_policy_steps', 'late_start_threshold_physics_steps',
                            'late_start_threshold_seconds', 'late_start_deadline_step', 'policy_action_steps',
                            'early_start', 'south_start_step', 'south_start_seconds', 'north_completion_step',
                            'north_completion_seconds', 'timing_observed_physics_steps',
                            'timing_arm_threshold_radians', 'timing_gripper_threshold_meters', 'timing_stable_seconds',
                            'north_task_success', 'north_trace_completed', 'north_execution_end_step',
                            'interference', 'interference_exclusion_reason', 'interaction_failure',
                            'failure_category', 'failure_detail', 'termination_reason', 'collaboration_phase',
                            'interaction_stage', 'interaction_started', 'interaction_completed',
                            'interaction_direction', 'interaction_events', 'interaction_evidence',
                            'interaction_observed_physics_steps', 'interaction_lift_threshold_meters',
                            'interaction_stable_seconds', 'task_diagnostics', 'north_presentation',
                            'collaboration_metrics_version', 'south_action_failure',
                            'transition_observations', 'transition_position_threshold_meters',
                            'transition_angle_threshold_radians', 'transition_approach_threshold_meters',
                            'transition_approach_radius_meters', 'transition_min_observation_seconds'])
        if name == 'episodes' and report.get('policy') == 'FastRUA':
            fields += ['agent_turns', 'agent_seconds', 'policy_stop_reason', 'agent_trace']
        temporary = directory / f'{name}.csv.tmp'
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(directory / f'{name}.csv')


def inspect_task(task, job, gpu):
    config = job['config']
    parent = ROOT / 'eval_result' / task / config['policy_name'] / config['task_config'] / config['ckpt_setting']
    files = sorted(parent.glob('*/episodes.jsonl'), key=lambda path: path.stat().st_mtime)
    raw = []
    if files:
        lines = files[-1].read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                raw.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
    accepted = [row for row in raw if row['status'] in ('success', 'failed')]
    episodes = []
    for index, row in enumerate(accepted):
        error = row.get('error')
        waiting = bool(error and error.splitlines()[-1].startswith('TimeoutError: North timed out during '))
        planning = bool(task in COLLABORATIVE_TASKS and error and error.strip().splitlines()[-1].startswith(
            ('RuntimeError: North path planning failed during ', 'RuntimeError: North planning failed during ')))
        status = 'error' if error and not (waiting or planning) else row['status']
        video = files[-1].parent / f'episode{index}.mp4'
        episodes.append(dict(row, gpu=gpu, setting=config['task_config'], task=task, episode_index=index, status=status,
                             failure_reason='north_planning_failed' if planning else 'north_wait_timeout' if waiting else 'evaluation_error' if error else
                             'action_budget' if status == 'failed' else None,
                             video_path=str(video) if video.exists() else None))
        if config['policy_name'] == 'FastRUA' and status == 'failed' and not error:
            reason = row.get('policy_stop_reason')
            if reason and reason != 'episode_over':
                episodes[-1]['failure_reason'] = reason
        if task in COLLABORATIVE_TASKS:
            episode = episodes[-1]
            if planning:
                episode.update(interaction_failure=True, failure_category='interaction_failure',
                               failure_detail='north_planning_failed', termination_reason='north_planning_failed',
                               failure_subcategory='interaction_execution_failure',
                               interaction_execution_failure=True, interaction_transition_failure=False,
                               south_action_failure=False)
            elif status == 'failed' and not isinstance(episode.get('interaction_failure'), bool):
                # Apply the same exhaustive attribution policy if phase metadata
                # is absent in a normally completed task-failure record.
                own = episode.get('failure_category') == 'south_action_failure'
                episode.update(interaction_failure=not own, south_action_failure=own,
                               failure_category='south_action_failure' if own else 'interaction_failure',
                               failure_detail=episode.get('failure_detail') or 'interaction_phase_not_completed',
                               collaboration_metrics_version=4)
            elif 'interaction_failure' not in episode:
                episode.update(interaction_failure=False if status == 'success' else None,
                               south_action_failure=False if status == 'success' else None,
                               failure_category=None if status == 'success' else 'evaluation_error')
    counts = {status: sum(row['status'] == status for row in episodes) for status in ('success', 'failed', 'error')}
    code = job['process'].poll()
    status = 'running' if code is None else 'complete' if (
        code == 0 and len(episodes) == config['test_num'] and not counts['error']) else 'error'
    if job.get('timed_out'):
        status = 'timeout'
    error = next((row['error'] for row in episodes if row['status'] == 'error'), None)
    if status in ('error', 'timeout') and not error:
        error = f'Process exit={code}; completed {len(episodes)}/{config["test_num"]}; inspect {job["log_path"]}'
    return dict(gpu=gpu, setting=config['task_config'], task=task, status=status, returncode=code, error=error,
                episodes_completed=len(episodes), episodes_success=counts['success'],
                episodes_failed=counts['failed'], episodes_errors=counts['error'],
                success_rate=counts['success'] / len(episodes) if episodes else None,
                elapsed_seconds=round(time.monotonic() - job['started'], 1), expert_attempts=len(raw),
                episodes_path=str(files[-1]) if files else None, log_path=str(job['log_path']),
                episode_results=episodes, **evaluation_metrics(episodes))


def summarize(results, snapshots, total_tasks, episodes_per_task, status, **metadata):
    all_rows = list(results) + list(snapshots)
    episodes = [episode for row in all_rows for episode in row['episode_results']]
    counts = {name: sum(episode['status'] == name for episode in episodes) for name in ('success', 'failed', 'error')}
    return dict(metadata, status=status, tasks_total=total_tasks, tasks_completed=len(results),
                episodes_total=total_tasks * episodes_per_task, episodes_completed=len(episodes),
                episodes_success=counts['success'], episodes_failed=counts['failed'], episodes_errors=counts['error'],
                success_rate=counts['success'] / len(episodes) if episodes else None,
                **evaluation_metrics(episodes),
                active_tasks=[f'{row["setting"]}/{row["task"]}' for row in snapshots] if status == 'running' else [],
                task_progress=[dict({key: row[key] for key in ('setting', 'task', 'status', 'episodes_completed',
                                'episodes_success', 'episodes_failed', 'episodes_errors')},
                                **evaluation_metrics(row['episode_results'])) for row in all_rows],
                results=list(results), active_results=list(snapshots), episode_results=episodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--port', type=int, default=19000)
    args = parser.parse_args()
    config, runtime, tasks = load_settings(args)
    rua = runtime.get('backend') == 'fast_rua'
    settings = selected_settings(args.setting)
    jobs = [(setting, task) for setting in settings for task in tasks]
    plan = dict(config=config, runtime=runtime, tasks=tasks, gpu=args.gpu, port=args.port,
                settings=settings,
                workers=args.workers, memory_fraction=args.memory_fraction, sim_env=args.sim_env,
                task_timeout=args.task_timeout or (3600 if rua else 1200) * args.episodes)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    devices = gpu_devices()
    if args.gpu not in devices:
        raise ValueError(f'GPU {args.gpu} unavailable; available: {list(devices)}')
    if not (args.conda_base / 'etc/profile.d/conda.sh').is_file():
        raise FileNotFoundError(f'Invalid Conda base: {args.conda_base}')
    check_port(args.port)
    if rua:
        check_port(args.port + 1)
    directory = (args.run_dir or ROOT / 'eval_result' / args.policy / datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    results = {}
    previous = {}
    if args.resume:
        if json.loads((directory / 'plan.json').read_text()) != plan:
            raise ValueError('Resume configuration differs from saved plan')
        if (directory / 'summary.json').exists():
            previous = json.loads((directory / 'summary.json').read_text())
        results = {f'{row["setting"]}/{row["task"]}': row for row in previous.get('results', []) if row['status'] == 'complete'}
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    (directory / 'tasks').mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[args.gpu], CUDA_DEVICE_ORDER='PCI_BUS_ID',
               DRIBENCH_RENDER_DEVICE='cuda:0', XLA_PYTHON_CLIENT_MEM_FRACTION=str(args.memory_fraction),
               XLA_PYTHON_CLIENT_PREALLOCATE='true', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'))
    for name in runtime.get('unset_env', []):
        env.pop(name, None)
    env.update({key: str(value) for key, value in runtime.get('env', {}).items()})
    paths = [ROOT, ROOT / 'policy', ROOT / 'envs/curobo/src'] + [ROOT / path for path in runtime.get('python_paths', [])]
    env['PYTHONPATH'] = os.pathsep.join(map(str, paths)) + os.pathsep + env.get('PYTHONPATH', '')
    icd = '/etc/vulkan/icd.d/nvidia_icd.json'
    if Path(icd).is_file():
        env.setdefault('VK_ICD_FILENAMES', icd)
    if rua:
        harness = Path(runtime['harness_root'])
        weights = Path(runtime['weights'])
        tools = weights if (weights / 'grounding-dino-tiny').is_dir() else harness.parent / 'pretrained_model'
        # Keep worker settings independent of shell overrides from local smoke tests.
        env = {k: v for k, v in env.items() if not k.startswith('RUA_HARNESS_')}
        env.update(OPENAI_API_KEY='dummy', HF_HUB_OFFLINE='1',
                   RUA_HARNESS_API_BASE=f'http://127.0.0.1:{args.port}/v1',
                   RUA_HARNESS_SAM3_URL=f'http://127.0.0.1:{args.port + 1}',
                   PYTHONPATH=str(harness / 'src') + os.pathsep + env['PYTHONPATH'])
    # Keep partially completed tasks visible while services restart, including
    # if the launch is interrupted a second time before workers are ready.
    pending = {f'{row["setting"]}/{row["task"]}': row
               for row in previous.get('results', []) + previous.get('active_results', [])
               if row.get('episodes_path') and not row.get('episodes_errors')
               and (not rua or row.get('episodes_completed', 0) > 0)
               and row['status'] != 'complete'}
    active, servers, handles = {}, {}, []
    warp_cache = tempfile.TemporaryDirectory(prefix='fastrua-warp-') if rua else None
    state, failure, last_progress = 'running', None, None

    def update():
        nonlocal last_progress
        snapshots = list(pending.values()) + [inspect_task(job['task'], job, args.gpu) for job in active.values()]
        report = summarize(list(results.values()), snapshots, len(jobs), args.episodes, state,
                           gpu=args.gpu, policy=args.policy, plan=plan, error=failure)
        write_report(directory, report)
        progress = (report['tasks_completed'], report['episodes_completed'], state)
        if progress != last_progress:
            print(f'GPU {args.gpu} | task-scenes {report["tasks_completed"]}/{len(jobs)} | '
                  f'episodes {report["episodes_completed"]}/{report["episodes_total"]} | '
                  f'success {report["episodes_success"]} | failed {report["episodes_failed"]} | '
                  f'errors {report["episodes_errors"]}' + timing_progress(report) + f' | {state}', flush=True)
            last_progress = progress

    def interrupted(signum, frame):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    print(f'Results: {directory}', flush=True)
    try:
        update()
        queue = deque((setting, task) for setting, task in jobs if f'{setting}/{task}' not in results)
        recovery = rua and (directory.parent / 'recovery_assignments.json').exists()
        restarted = set()
        if queue:
            if rua:
                services = [
                    ('model', args.port, [ROOT / 'policy/FastRUA/local_model.py', '--path', weights]),
                    ('sam', args.port + 1, [harness / 'services/sam3_server.py',
                                          '--grounding-dino', tools / 'grounding-dino-tiny',
                                          '--sam2', tools / 'sam2.1-hiera-small']),
                ]
            else:
                server_config = directory / 'server.json'
                server_config.write_text(json.dumps(dict(config, task_name=tasks[0])))
                services = [('server', args.port, [ROOT / 'script/policy_model_server.py',
                                                   '--config', server_config])]
            for name, port, command in services:
                log = (directory / f'{name}.log').open('a')
                handles.append(log)
                servers[name] = subprocess.Popen(
                    conda_command(args.conda_base, runtime['model_env'], *command, '--port', port),
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 900
            for name, port, _ in services:
                while True:
                    if servers[name].poll() is not None:
                        raise RuntimeError(f'{name} exited; inspect {directory}/{name}.log')
                    try:
                        with socket.create_connection(('127.0.0.1', port), timeout=1):
                            break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f'{name} startup exceeded 900 seconds')
                        time.sleep(1)
        while queue or active:
            for name, server in servers.items():
                if server.poll() is not None:
                    raise RuntimeError(f'{name} exited during evaluation')
            while queue and len(active) < args.workers:
                setting, task = queue[0]
                if active and any(job['config']['task_config'] != setting for job in active.values()):
                    break
                queue.popleft()
                key = f'{setting}/{task}'
                tag = f'{directory.parent.name}_{directory.name}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
                selected = dict(config, task_name=task, task_config=setting, ckpt_setting=f'{config["ckpt_setting"]}_eval_{tag}')
                path = directory / 'tasks' / setting / f'{task}.json'
                if rua:
                    selected['harness'] = dict(config['harness'], api_base=env['RUA_HARNESS_API_BASE'],
                                               sam3_url=env['RUA_HARNESS_SAM3_URL'])
                if key in pending:
                    saved_path = Path(pending[key]['episodes_path'])
                    if not saved_path.is_file() or not path.is_file():
                        raise FileNotFoundError(f'Missing resume data for {key}: {saved_path} or {path}')
                    selected['ckpt_setting'] = json.loads(path.read_text())['ckpt_setting']
                    selected['resume_episode_dir'] = str(saved_path.parent)
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(selected, indent=2))
                log_path = path.with_suffix('.log')
                log = log_path.open('a')
                handles.append(log)
                client = ([ROOT / 'script/eval_policy.py'] if rua else
                          [ROOT / 'script/eval_policy_client.py', '--port', args.port])
                # Concurrent NVRTC compilations can delete each other's PCH files.
                used = {job['slot'] for job in active.values()}
                slot = next(i for i in range(args.workers) if i not in used)
                client_env = dict(env, WARP_CACHE_PATH=f'{warp_cache.name}/{slot}') if rua else env
                process = subprocess.Popen(conda_command(args.conda_base, args.sim_env, *client, '--config', path),
                    cwd=ROOT, env=client_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                active[key] = dict(task=task, slot=slot, process=process, config=selected, started=time.monotonic(), log_path=log_path)
                pending.pop(key, None)
                print(f'GPU {args.gpu} START {key}', flush=True)
            for key, job in list(active.items()):
                # Recover a wedged simulator once, keeping every committed episode.
                if recovery and key not in restarted and job['process'].poll() is None:
                    snapshot = inspect_task(job['task'], job, args.gpu)
                    count = snapshot['expert_attempts']
                    if job.get('last_count') != count:
                        job.update(last_count=count, last_commit=time.monotonic())
                    if time.monotonic() - job['last_commit'] > 3600 and not snapshot['episodes_errors']:
                        stop_process(job['process'])
                        snapshot = inspect_task(job['task'], job, args.gpu)
                        if snapshot['episodes_completed'] < args.episodes and not snapshot['episodes_errors']:
                            if snapshot['episodes_path']:
                                pending[key] = snapshot
                            restarted.add(key)
                            queue.appendleft((snapshot['setting'], job['task']))
                            del active[key]
                            print(f'Restarting {key} after one hour without a saved attempt', flush=True)
                            continue
                if job['process'].poll() is None and time.monotonic() - job['started'] > plan['task_timeout']:
                    job['timed_out'] = True
                    stop_process(job['process'])
                if job['process'].poll() is not None:
                    results[key] = inspect_task(job['task'], job, args.gpu)
                    del active[key]
            update()
            if queue or active:
                time.sleep(2)
        state = 'complete' if all(row['status'] == 'complete' for row in results.values()) else 'error'
    except BaseException as exc:
        state = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error'
        failure = traceback.format_exc()
        raise
    finally:
        for job in active.values():
            stop_process(job['process'])
        for server in servers.values():
            stop_process(server)
        if warp_cache:
            warp_cache.cleanup()
        update()
        for handle in handles:
            handle.close()
    if state != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
