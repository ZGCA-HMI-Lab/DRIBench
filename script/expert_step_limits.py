"""Derive evaluation budgets from trusted local expert pickles (Conda dribench)."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import re

import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
EXTRA_ACTION_STEPS = 50  # Shared evaluation-budget extension for all policies.


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def budget(south, north, group, action_steps=15):
    physical = max(south, north) if group == "independent" else south + north
    steps = ceil_div(physical, action_steps)
    return physical, steps, ceil_div(steps, 100) * 100 + 100 + EXTRA_ACTION_STEPS


def last_change(values):
    values = np.asarray(values)
    changed = values[1:] != values[:-1]
    if changed.ndim > 1:
        changed = np.any(changed, axis=tuple(range(1, changed.ndim)))
    indices = np.flatnonzero(changed)
    return int(indices[-1] + 2) if len(indices) else 0


def recover_legacy_length(data, side):
    """Locate complete planner segments and the final 100-tick gripper hold.

    Historical files erased pre-padding lengths. Interior holds are retained by
    matching segment offsets. A completely stationary terminal command cannot
    be distinguished from padding; expose this limitation in every report.
    """
    path = data[f"{side}_action_path"]
    if not isinstance(path, dict):
        raise ValueError("expected expanded action paths")
    padded = int(path["num_steps"])
    cursor, arm_end = 0, 0
    previous_arm, previous_start, previous_was_dual = None, None, False
    for plan in data[f"{side}_robot"]:
        if plan.get("status") != "Success":
            raise ValueError("failed arm plan in expert trajectory")
        positions, velocities = np.asarray(plan["position"]), np.asarray(plan["velocity"])
        size = len(positions)
        if not size:
            continue
        matches = []
        for arm in ("left", "right"):
            saved_p, saved_v = np.asarray(path[f"{arm}_arm"]), np.asarray(path[f"{arm}_velocity"])
            candidates = np.flatnonzero(np.all(saved_p[cursor:padded-size+1] == positions[0], axis=1)) + cursor
            if arm == "right" and previous_arm == "left" and not previous_was_dual:
                candidates = np.concatenate(([previous_start], candidates))
            for start in candidates:
                if (np.array_equal(saved_p[start:start+size], positions)
                        and np.array_equal(saved_v[start:start+size], velocities)):
                    matches.append((int(start), arm))
                    break
        if not matches:
            raise ValueError(f"cannot locate {side} arm plan of length {size}")
        # Two arms of a dual_arm segment start at the same offset.
        start, arm = min(matches)
        previous_was_dual = start < cursor
        previous_arm, previous_start = arm, start
        arm_end = max(arm_end, start + size)
        cursor = arm_end
    gripper_end = max(last_change(path[f"{arm}_gripper"]) for arm in ("left", "right"))
    # planner.py: 200 interpolation ticks; Base_Task.set_gripper: +100 hold.
    recovered = max(arm_end, gripper_end + 100 if gripper_end else 0)
    if not 0 < recovered <= padded:
        raise ValueError(f"invalid recovered length: {recovered}/{padded}")
    return recovered, padded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--configs", nargs="+", default=["demo_easy", "demo_hard"])
    parser.add_argument("--output", type=Path, default=ROOT / "eval_result/expert_step_stats")
    parser.add_argument("--action-steps", type=int, default=15)
    parser.add_argument("--apply", action="store_true", help="Back up and update evaluation YAML after all statistics validate")
    args = parser.parse_args()
    if args.action_steps <= 0:
        parser.error("--action-steps must be positive")
    groups = {}
    for group in ("independent", "sequential", "collaborative"):
        for line in (ROOT / f"envs/task/{group}_task.txt").read_text().splitlines():
            task = line.strip()
            if not task or task.startswith("#"):
                continue
            if task in groups:
                raise ValueError(f"duplicate classification: {task}")
            groups[task] = group
    limit_path = ROOT / "task_config/_eval_step_limit.yml"
    previous_text = limit_path.read_text()
    previous = yaml.safe_load(previous_text)
    jobs = []
    for task, group in groups.items():
        if task not in previous:
            raise ValueError(f"no existing budget for {task}")
        for config in args.configs:
            config_data = yaml.safe_load((ROOT / f"task_config/{config}.yml").read_text())
            if int(config_data["save_freq"]) != args.action_steps:
                raise ValueError(f"{config}: save_freq differs from action-steps")
            paths = sorted((args.data_root / task / config / "_traj_data").glob("episode*.pkl"))
            if len(paths) != int(config_data["episode_num"]):
                raise ValueError(f"{task}/{config}: expected {config_data['episode_num']} trajectories, found {len(paths)}")
            jobs.extend((task, group, config, path) for path in paths)
    episodes = []
    for task, group, config, path in tqdm(jobs, desc="Expert trajectories", unit="episode"):
        with path.open("rb") as handle:
            data = pickle.load(handle)
        lengths, padded_lengths = {}, {}
        metadata = data.get("trajectory_num_steps")
        for side in ("south", "north"):
            if metadata is not None:
                lengths[side] = int(metadata[side])
                padded_lengths[side] = int(data[f"{side}_action_path"]["num_steps"])
                if not 0 < lengths[side] <= padded_lengths[side]:
                    raise ValueError(f"invalid trajectory_num_steps: {path}")
            else:
                lengths[side], padded_lengths[side] = recover_legacy_length(data, side)
        # Independent timing is exact even when original per-side lengths were
        # erased: the stored common length is precisely max(south, north).
        physical, steps, limit = budget(lengths["south"], lengths["north"], group, args.action_steps)
        if group == "independent":
            physical = max(padded_lengths.values())
            steps = ceil_div(physical, args.action_steps)
            limit = ceil_div(steps, 100) * 100 + 100 + EXTRA_ACTION_STEPS
        episodes.append(dict(task=task, group=group, config=config, episode=path.stem,
                             south_physics_steps=lengths["south"], north_physics_steps=lengths["north"],
                             combined_physics_steps=physical, policy_steps=steps, suggested_limit=limit,
                             common_padded_steps=max(padded_lengths.values()),
                             source="recorded" if metadata else "legacy_reconstructed",
                             source_path=str(path.resolve())))
    tasks = []
    for task, group in groups.items():
        rows = [row for row in episodes if row["task"] == task]
        longest = max(rows, key=lambda row: row["combined_physics_steps"])
        tasks.append(dict(task=task, group=group, episodes=len(rows),
                          max_south_physics_steps=max(row["south_physics_steps"] for row in rows),
                          max_north_physics_steps=max(row["north_physics_steps"] for row in rows),
                          max_combined_physics_steps=longest["combined_physics_steps"],
                          max_policy_steps=longest["policy_steps"],
                          old_limit=int(previous[task]), new_limit=longest["suggested_limit"],
                          longest_episode=longest["source_path"]))
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(created_at=datetime.now(timezone.utc).isoformat(), action_steps=args.action_steps,
                  configs=args.configs, total_episodes=len(episodes),
                  aggregation="maximum episode duration over all configurations; combine sides within each episode first",
                  formula="ceil(ceil(physical_steps / action_steps) / 100) * 100 + 100 + 50",
                  legacy_caveat="Independent combined duration is exact. Historical sequential/collaborative durations are reconstructed from complete arm plans and gripper interpolation plus 100-tick holds. Entirely stationary terminal commands are indistinguishable from padding and may be omitted. New trajectories record original per-side lengths.",
                  original_config_sha256=hashlib.sha256(previous_text.encode()).hexdigest(),
                  applied=args.apply, tasks=tasks, episodes=episodes)
    backup = None
    updated_text = previous_text
    if args.apply:
        for row in tasks:
            updated_text, count = re.subn(rf"(?m)^({re.escape(row['task'])}:\s*)\d+(\s*(?:#.*)?)$",
                                         lambda match: f"{match[1]}{row['new_limit']}{match[2]}", updated_text)
            if count != 1:
                raise ValueError(f"expected one YAML entry: {row['task']}")
        parsed = yaml.safe_load(updated_text)
        expected = dict(previous, **{row["task"]: row["new_limit"] for row in tasks})
        if parsed != expected:
            raise ValueError("unexpected YAML mutation")
        if updated_text != previous_text:
            backup = args.output / f"eval_step_limit.before_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.yml"
            backup.write_text(previous_text)
    report["backup"] = str(backup.resolve()) if backup else None
    (args.output / "stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name, rows in (("tasks", tasks), ("episodes", episodes)):
        with (args.output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# 专家轨迹评测步数", "", f"共 {len(tasks)} 个任务、{len(episodes)} 条轨迹，每个 policy step = {args.action_steps} 个物理步。", "",
             "独立任务取 max(南, 北)，顺序/协作任务取南+北；先逐 episode 合并，再取所有场景、样本中的最大值，向上取整百后加 100，再统一增加 50 个模型动作步。", "",
             "旧文件丢失补齐前长度：独立任务总时长准确；其他任务从完整规划段和夹爪插值（含末尾100物理步保持）恢复。无法区分末尾完全静止的额外指令与补齐，因此这部分属于恢复估计。新采集数据会记录原始长度。", "",
             "| 任务 | 类型 | 轨迹数 | 最长 policy steps | 原上限 | 新上限 |", "|---|---|---:|---:|---:|---:|"]
    for row in tasks:
        lines.append(f"| {row['task']} | {row['group']} | {row['episodes']} | {row['max_policy_steps']} | {row['old_limit']} | {row['new_limit']} |")
    (args.output / "README.md").write_text("\n".join(lines) + "\n")
    if args.apply and updated_text != previous_text:
        temp = limit_path.with_suffix(".yml.tmp")
        temp.write_text(updated_text)
        temp.replace(limit_path)
    print(json.dumps(dict(tasks=len(tasks), episodes=len(episodes), applied=args.apply,
                          output=str(args.output.resolve()), limits={r['task']: r['new_limit'] for r in tasks}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
