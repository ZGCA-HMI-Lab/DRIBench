import sys
import os
import subprocess
import gc
import json
import random
from copy import deepcopy
from dataclasses import dataclass

sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import numpy as np
from pathlib import Path
from collections import deque
import traceback

import yaml
from datetime import datetime
import importlib
import argparse
import ast
import pdb

from generate_episode_instructions import *

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.task.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(parent_directory, "../task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    # checkpoint_num = usr_args['checkpoint_num']
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    save_dir = None
    video_save_dir = None
    video_size = None

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    for key in ("north_control_mode", "policy_action_steps", "max_seed_attempts", "north_wait_timeout_seconds", "eval_video_log",
                "eval_defer_render", "eval_cache_contacts", "eval_observation_cameras"):
        if key in usr_args:
            args[key] = usr_args[key]

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise ValueError("No embodiment files")
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{current_time}")
    if usr_args.get("resume_episode_dir"):
        save_dir = Path(usr_args["resume_episode_dir"]).resolve()
        args["resume_episode_dir"] = str(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    args["eval_save_dir"] = str(save_dir)

    if args["eval_video_log"]:
        video_save_dir = save_dir
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])
        video_save_dir.mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = video_save_dir

    # output camera config
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]

    st_seed = 100000 * (1 + seed)
    suc_nums = []
    test_num = int(usr_args.get("test_num", 100))
    topk = 1

    model = get_model(usr_args)
    st_seed, suc_num = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=test_num,
                                   video_size=video_size,
                                   instruction_type=instruction_type)
    suc_nums.append(suc_num)

    topk_success_rate = sorted(suc_nums, reverse=True)[:topk]

    file_path = os.path.join(save_dir, f"_result.txt")
    with open(file_path, "w") as file:
        file.write(f"Timestamp: {current_time}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        # file.write(str(task_reward) + '\n')
        file.write("\n".join(map(str, np.array(suc_nums) / test_num)))

    print(f"Data has been saved to {file_path}")
    # return task_reward


class NorthController:
    """North commands consumed on the same physics clock as south actions."""

    @property
    def timestep(self):
        raise NotImplementedError

    def action_at(self, physics_step, observation=None):
        raise NotImplementedError

    def gripper_targets_at(self, physics_step):
        return None

    def close(self):
        pass

    def after_step(self):
        pass

@dataclass
class NorthTrace:
    action: np.ndarray
    velocity: np.ndarray
    timestep: float
    gripper_position: np.ndarray = None
    gripper_velocity: np.ndarray = None
    presentation_pose: np.ndarray = None
    start_delay_steps: int = 0
    timeline: str = "expert_full"
    execution_end_step: int = None

    def save(self, path):
        values = dict(action=self.action, velocity=self.velocity,
                      timestep=np.asarray(self.timestep),
                      start_delay_steps=np.asarray(self.start_delay_steps), timeline=np.asarray(self.timeline))
        if self.gripper_position is not None:
            values.update(gripper_position=self.gripper_position,
                          gripper_velocity=self.gripper_velocity)
        if self.presentation_pose is not None:
            values["presentation_pose"] = self.presentation_pose
        if self.execution_end_step is not None:
            values["execution_end_step"] = np.asarray(self.execution_end_step)
        np.savez_compressed(path, **values)

class FixedNorthController(NorthController):
    def __init__(self, trace):
        if not np.isfinite(trace.timestep) or trace.timestep <= 0:
            raise ValueError("North trace timestep must be positive and finite")
        if trace.action.ndim != 2 or trace.action.shape[1:] != (14,) or not len(trace.action):
            raise ValueError("North trace must contain at least one 14-dimensional action")
        if trace.velocity.shape != (len(trace.action), 12):
            raise ValueError("North trace velocities must have shape (steps, 12)")
        if not np.isfinite(trace.action).all() or not np.isfinite(trace.velocity).all():
            raise ValueError("North trace contains non-finite values")
        if trace.gripper_position is not None:
            if (trace.gripper_velocity is None
                    or trace.gripper_position.ndim != 2
                    or trace.gripper_position.shape[0] != len(trace.action)
                    or trace.gripper_velocity.shape != trace.gripper_position.shape
                    or not np.isfinite(trace.gripper_position).all()
                    or not np.isfinite(trace.gripper_velocity).all()):
                raise ValueError("Invalid physical gripper drive trace")
        self.trace = trace

    @property
    def timestep(self):
        return self.trace.timestep

    def action_at(self, physics_step, observation=None):
        if physics_step < len(self.trace.action):
            return self.trace.action[physics_step], self.trace.velocity[physics_step]
        return self.trace.action[-1], np.zeros(12, dtype=np.float32)

    def gripper_targets_at(self, physics_step):
        if self.trace.gripper_position is None:
            return None
        index = min(physics_step, len(self.trace.action) - 1)
        velocity = (self.trace.gripper_velocity[index] if physics_step < len(self.trace.action)
                    else np.zeros_like(self.trace.gripper_velocity[index]))
        return self.trace.gripper_position[index], velocity

SOUTH_FIRST_TASKS = frozenset({"scan_box", "stamp_box", "hanging_mug"})
SEQUENTIAL_TASKS = frozenset((Path(__file__).resolve().parents[1]
                            / "envs/task/sequential_task.txt").read_text().split())
INDEPENDENT_TASKS = frozenset((Path(__file__).resolve().parents[1]
                             / "envs/task/independent_task.txt").read_text().split())
COLLABORATIVE_TASKS = frozenset((Path(__file__).resolve().parents[1]
                               / "envs/task/collaborative_task.txt").read_text().split())

def resolve_north_mode(task_name, mode="fixed"):
    if mode not in ("fixed", "reactive"):
        raise ValueError("north_control_mode must be 'fixed' or 'reactive'")
    if task_name in SOUTH_FIRST_TASKS:
        return "reactive"
    if mode != "fixed":
        raise ValueError("Reactive north control is only supported for scan_box, stamp_box and hanging_mug")
    return "fixed"


def make_north_controller(task_name, trace, mode="fixed", env=None, wait_timeout=20.0):
    if resolve_north_mode(task_name, mode) == "reactive":
        if env is None:
            raise ValueError("Reactive north control requires the current evaluation environment")
        return ReactiveNorthController(env, trace, wait_timeout)
    return FixedNorthController(trace)


class ReactiveNorthController(NorthController):
    """Only the three south-first tasks use live, stage-by-stage north planning.

    Generators yield one joint command per physics step. Planning helpers never
    call move(), take_dense_action() or any other function that steps the scene.
    """

    requires_completion = True
    PRESENTATION_POSITION_SPAN = 0.005  # metres, maximum pairwise distance
    PRESENTATION_ANGLE_SPAN = np.deg2rad(3.0)  # maximum pairwise rotation
    PRESENTATION_STABLE_SECONDS = 0.2

    def __init__(self, env, trace, wait_timeout=20.0):
        if env.task_name not in SOUTH_FIRST_TASKS:
            raise ValueError("Unsupported reactive task")
        if not np.isfinite(wait_timeout) or wait_timeout <= 0:
            raise ValueError("north_wait_timeout_seconds must be positive and finite")
        self.env, self.robot = env, env.north_robot
        self.trace = trace
        self.timeout_steps = max(1, round(wait_timeout / self.timestep))
        self.action = robot_targets(self.robot)[0]
        self.origin_pose = np.asarray(env.get_arm_pose(env.north_arm, robot=self.robot)).copy()
        self.phase, self.done = "initial", False
        self.physics_step = 0
        self.presentation_ready = None
        self.program = getattr(self, "_" + env.task_name)()
        if env.task_name == "scan_box":
            env.scanner_start_pose = deepcopy(env.scanner.get_pose())

    @property
    def timestep(self):
        return self.trace.timestep

    def action_at(self, physics_step, observation=None):
        self.physics_step = physics_step
        if not self.env.plan_success:
            raise RuntimeError(f"North planning failed during {self.phase}")
        if not self.done:
            try:
                return next(self.program)
            except StopIteration:
                self.done, self.phase = True, "done"
        return self.action.copy(), np.zeros(12, dtype=np.float32)

    def close(self):
        self.program.close()
        self.env = self.robot = None

    def after_step(self):
        # Accept the final physical event on this step, including the last step
        # of the policy budget, rather than requiring an extra model action.
        if self.env.task_name == "scan_box":
            return  # Its native success predicate does not require north return.
        final_phase = {"stamp_box": "wait_settled",
                       "hanging_mug": "wait_hanging_success"}[self.env.task_name]
        if self.phase == final_phase:
            if self.env.check_success():
                self.program.close()
                self.done, self.phase = True, "done"

    def _hold(self, steps):
        for _ in range(steps):
            yield self.action.copy(), np.zeros(12, dtype=np.float32)

    def _wait(self, phase, predicate, stable_steps=1):
        self.phase = phase
        consecutive = 0
        for _ in range(self.timeout_steps):
            consecutive = consecutive + 1 if predicate() else 0
            if consecutive >= stable_steps:
                return
            yield from self._hold(1)
        raise TimeoutError(f"North timed out during {phase}")

    def _move(self, group):
        """Plan one original Base_Task action at a time, without executing it."""
        if not self.env.plan_success or group is None:
            raise RuntimeError(f"North planning failed during {self.phase}")
        if group[0] is not self.robot:
            raise RuntimeError(f"Invalid north action during {self.phase}")
        side = str(group[1])
        if side not in ("left", "right"):
            raise ValueError("North action must select a left or right arm")
        arm_start, velocity_start, grip_index = (0, 0, 6) if side == "left" else (7, 6, 13)
        for action in group[2]:
            if action.action == "move":
                planner = self.env.left_move_to_pose if side == "left" else self.env.right_move_to_pose
                result = planner(pose=action.target_pose, robot=self.robot,
                                 constraint_pose=action.args.get("constraint_pose"),
                                 use_point_cloud=action.args.get("use_point_cloud", False),
                                 use_attach=action.args.get("use_attach", False))
                if result is None or result.get("status") != "Success" or not self.env.plan_success:
                    raise RuntimeError(f"North path planning failed during {self.phase}")
                position = np.asarray(result["position"], dtype=np.float32)
                velocity = np.asarray(result["velocity"], dtype=np.float32)
                if (position.ndim != 2 or position.shape[1:] != (6,)
                        or velocity.shape != position.shape or not len(position)
                        or not np.isfinite(position).all() or not np.isfinite(velocity).all()):
                    raise RuntimeError(f"Invalid north path during {self.phase}")
                for target, speed in zip(position, velocity):
                    self.action[arm_start:arm_start + 6] = target
                    speeds = np.zeros(12, dtype=np.float32)
                    speeds[velocity_start:velocity_start + 6] = speed
                    yield self.action.copy(), speeds
            elif action.action in ("open", "close", "gripper"):
                kwargs = {"left_pos" if side == "left" else "right_pos": action.target_gripper_pos}
                result = self.env.set_gripper(set_tag=side, robot=self.robot, **kwargs)
                values = np.asarray(result["result"], dtype=np.float32)
                if len(values) != result["num_step"] or not np.isfinite(values).all():
                    raise RuntimeError(f"Invalid north gripper path during {self.phase}")
                for value in values:
                    self.action[grip_index] = value
                    yield from self._hold(1)
            else:
                raise ValueError(f"Unsupported north action: {action.action}")

    def _contact(self, actor, robot):
        # Both robots use identical link names; compare physical identities.
        fingers = {joint.child_link for joint, *_ in robot.left_gripper + robot.right_gripper}
        contacts = (self.env.get_step_contacts() if hasattr(self.env, "get_step_contacts")
                    else self.env.scene.get_contacts())
        return any(contact.points and any(contact.bodies[index].entity == actor.actor
                   and contact.bodies[1 - index] in fingers for index in (0, 1))
                   for contact in contacts)

    def _grasp_actor(self, *args, **kwargs):
        try:
            return self.env.grasp_actor(*args, **kwargs)
        except AssertionError as exc:
            # A failed grasp-pose search produces a missing Action move target.
            if str(exc) != "target_pose cannot be None for move action.":
                raise
            self.env.plan_success = False
            raise RuntimeError(f"North planning failed during {self.phase}") from exc

    def _stable(self, actor, linear=0.02, angular=0.2):
        # Preserve the existing post-placement check for hanging_mug;
        # presentation gating uses the pose window below.
        import sapien
        body = actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        return bool(np.linalg.norm(body.linear_velocity) < linear
                    and np.linalg.norm(body.angular_velocity) < angular)

    def _wait_presentation(self, phase="wait_presentation"):
        # Use pose variation across the full window, not instantaneous contact
        # velocities or only the endpoints (which would miss oscillations).
        history = deque()
        required = max(1, int(np.ceil(self.PRESENTATION_STABLE_SECONDS / self.timestep)))
        actor = self.env.mug if self.env.task_name == "hanging_mug" else self.env.tea_box

        def ready():
            pose = actor.get_pose()
            eligible = self._ready()
            if not eligible:
                history.clear()
            else:
                q = np.asarray(pose.q, dtype=float)
                q = q / np.linalg.norm(q)
                history.append((self.physics_step, np.asarray(pose.p).copy(), q))
                while len(history) > 1 and history[1][0] <= self.physics_step - required:
                    history.popleft()
            duration = (history[-1][0] - history[0][0]) * self.timestep if history else 0.0
            position_span = angle_span = None
            if history:
                positions = np.asarray([x[1] for x in history])
                quaternions = np.asarray([x[2] for x in history])
                position_span = float(np.max(np.linalg.norm(
                    positions[:, None, :] - positions[None, :, :], axis=-1)))
                # q and -q encode the same rotation.
                angle_span = float(2 * np.arccos(np.clip(
                    np.min(np.abs(quaternions @ quaternions.T)), 0.0, 1.0)))
            stable = bool(history and history[-1][0] - history[0][0] >= required
                          and position_span <= self.PRESENTATION_POSITION_SPAN
                          and angle_span <= self.PRESENTATION_ANGLE_SPAN)
            metrics = dict(method="pose_window", phase=phase, physics_step=int(self.physics_step),
                eligible=bool(eligible), stable=stable, stable_seconds=float(duration),
                stable_seconds_required=self.PRESENTATION_STABLE_SECONDS,
                position_span=position_span, angle_span_radians=angle_span,
                position_span_limit=self.PRESENTATION_POSITION_SPAN,
                angle_span_limit_radians=float(self.PRESENTATION_ANGLE_SPAN))
            self.env._eval_presentation_stability = metrics
            if stable and phase == "wait_presentation":
                self.presentation_ready = dict(metrics, position=pose.p.tolist())
                print(f"North presentation ready: {self.env.task_name} "
                      f"physics_step={self.physics_step}, stable_for={duration:.3f}s, "
                      f"position_span={position_span:.5f}m, angle_span={np.rad2deg(angle_span):.2f}deg",
                      flush=True)
            return stable

        yield from self._wait(phase, ready)

    def _ready(self):
        env = self.env
        actor = env.mug if env.task_name == "hanging_mug" else env.tea_box
        if env.task_name == "hanging_mug":
            held = env.check_success(probe="south_grip") and env.check_success(probe="airborne")
            # The native shared-grasp event uses this middle strip.
            return bool(held and abs(actor.get_pose().p[1]) < 0.12)
        elif env.task_name == "stamp_box":
            held = env.airborne and any(env.tea_grips["south"].values())
            # Use the native region and actual motion, without an expert pose
            # or an orientation target. _wait_presentation checks pose stability.
            return bool(held and np.all(np.abs(actor.get_pose().p[:2]) < [0.22, 0.12]))
        else:
            table_z = round(float(env.table.get_pose().p[2] - env.table_z_bias), 6) + 0.001
            held = (self._contact(actor, env.south_robot)
                    and actor.get_pose().p[2] > table_z + 0.12)
        reference = self.trace.presentation_pose
        if reference is None:
            raise RuntimeError("Successful expert trial did not record its presentation pose")
        pose = actor.get_pose()
        near = np.all(np.abs(np.asarray(pose.p) - reference[:3]) < [0.06, 0.06, 0.05])
        orientation = abs(float(np.asarray(pose.q) @ reference[3:])) > np.cos(np.deg2rad(22.5))
        return bool(held and near and orientation)

    def _south_clear(self, actor):
        if self._contact(actor, self.env.south_robot):
            return False
        return all(np.linalg.norm(np.asarray(self.env.get_arm_pose(side,
                       robot=self.env.south_robot)[:3]) - actor.get_pose().p) > 0.12
                   for side in ("left", "right"))

    def _scan_box(self):
        env, north, arm = self.env, self.robot, self.env.north_arm
        yield from self._wait_presentation()
        self.phase = "scanner_grasp"
        yield from self._move(self._grasp_actor(env.scanner, arm, pre_grasp_dis=0.08,
                                              grasp_dis=0.0, contact_point_id=0, robot=north))
        grasp_pose = np.asarray(env.get_arm_pose(arm, robot=north)).copy()
        self.phase = "scanner_lift"
        yield from self._move(env.move_by_displacement(arm, z=0.14, move_axis="world",
                              constraint_pose=env.TRANSLATION_CONSTRAINT, robot=north))
        yield from self._wait_presentation("wait_scan_target")
        self.phase = "scan_align"
        yield from self._move(env.place_actor(env.scanner, arm,
            target_pose=env.tea_box.get_functional_point(1), functional_point_id=0,
            pre_dis=0.06, dis=0.06, pre_dis_axis="fp", constrain="free", is_open=False, robot=north))
        yield from self._wait("wait_scan", lambda: env.check_success(probe="scan"))
        # The event is observed from this rollout, never copied from the expert.
        env.scan_completed = True
        self.phase = "scanner_return"
        raised = grasp_pose.copy()
        raised[2] += 0.14
        yield from self._move(env.move_to_pose(arm, target_pose=raised, robot=north))
        yield from self._move(env.move_by_displacement(arm,
            z=float(grasp_pose[2] - env.get_arm_pose(arm, robot=north)[2]), move_axis="world",
            constraint_pose=env.TRANSLATION_CONSTRAINT, robot=north))
        yield from self._move(env.open_gripper(arm, robot=north))
        yield from self._move(env.move_by_displacement(arm, z=0.1, move_axis="world",
                              constraint_pose=env.TRANSLATION_CONSTRAINT, robot=north))
        yield from self._move(env.back_to_origin(arm, robot=north))
        env.scanner_returned = bool(env.check_success(probe="returned"))

    def _stamp_box(self):
        env, north, arm = self.env, self.robot, self.env.north_arm
        options = env.options
        yield from self._wait_presentation()
        self.phase = "north_grasp"
        group = self._grasp_actor(env.tea_box, arm, contact_point_id=8,
            pre_grasp_dis=0.07, grasp_dis=options.get("north_grasp_dis", 0.0), robot=north)
        yield from self._move(group)
        # Shared grasp is an event: South may have released during _move.
        yield from self._wait("wait_shared_grasp", lambda: env.events["shared_grasp"]
            and env.airborne and env.tea_grips["north"][arm])
        yield from self._wait("wait_south_release", lambda: env.events["north_only"]
            and env.airborne and env.tea_grips["north"][arm] and self._south_clear(env.tea_box))
        self.phase = "north_present_face"
        yield from self._move(env.move_by_displacement(arm,
            y=options.get("north_handover_retreat", 0.05), move_axis="world",
            constraint_pose=[1, 1, 1, 0, 0, 0], robot=north))
        face = env.tea_box.get_functional_point(2, "pose")
        yield from self._move(env.place_actor(env.tea_box, arm,
            target_pose=face.p.tolist() + [0.70710678, 0.70710678, 0, 0], functional_point_id=2,
            pre_dis=0, dis=0, is_open=False, constrain="align", actor_axis=[0, 1, 0],
            align_axis=[0, 0, 1], robot=north))
        yield from self._wait("wait_stamp_withdrawn", lambda: env.events["stamp_withdrawn"]
            and env.airborne and env.tea_grips["north"][arm] and self._south_clear(env.tea_box))
        self.phase = "north_place"
        p = env.tea_box.get_pose().p
        face_z = env.tea_box.get_functional_point(2, "pose").p[2]
        place_z = env.table.get_pose().p[2] + 0.061
        yield from self._move(env.place_actor(env.tea_box, arm,
            target_pose=[float(p[0]), float(p[1]), float((face_z + place_z) / 2),
                         0.3826834324, 0.9238795325, 0, 0], functional_point_id=2,
            pre_dis=0, dis=0, is_open=False, constrain="free", robot=north))
        p = env.tea_box.get_pose().p
        yield from self._move(env.place_actor(env.tea_box, arm,
            target_pose=[float(p[0]), float(p[1]), place_z, 0, 1, 0, 0], functional_point_id=2,
            pre_dis=0, dis=0, is_open=False, constrain="align", actor_axis=[0, 1, 0],
            align_axis=[0, -1, 0], robot=north))
        p, target = env.tea_world_corners.mean(axis=0), env.target.get_pose().p
        yield from self._move(env.move_by_displacement(arm,
            x=float(target[0] - p[0]), y=float(target[1] - p[1]), robot=north))
        yield from self._move(env.move_by_displacement(arm,
            z=float(target[2] + 0.007 - env.tea_world_corners[:, 2].min()), robot=north))
        yield from self._move(env.open_gripper(arm, robot=north))
        yield from self._move(env.move_by_displacement(arm, y=0.1, robot=north))
        yield from self._wait("wait_settled", lambda: env.check_success())

    def _hanging_mug(self):
        import sapien
        env, north, arm = self.env, self.robot, self.env.north_arm
        options = env.options
        self.phase = "north_clear"
        yield from self._move(env.move_by_displacement(arm, z=0.15, robot=north))
        yield from self._wait_presentation()
        self.phase = "north_grasp"
        distance = options.get("north_grasp_dis", -0.025)
        group = self._grasp_actor(env.mug, arm, contact_point_id=env.north_contact_ids,
                               pre_grasp_dis=0.06, grasp_dis=distance, robot=north)
        if not env.plan_success or group is None:
            raise RuntimeError(f"North planning failed during {self.phase}")
        yield from self._move((north, arm, group[2][:-1]))
        yield from self._hold(25)
        yield from self._move(self._grasp_actor(env.mug, arm, contact_point_id=env.north_contact_ids,
                               pre_grasp_dis=distance, grasp_dis=distance, robot=north))
        # Native receipt already records South pickup followed by North grip.
        # Do not require the earlier shared-contact interval to still be active.
        yield from self._wait("wait_shared_grasp", lambda: env.events["north_received"]
            and env.check_success(probe="airborne") and env.check_success(probe="north_grip"))
        yield from self._wait("wait_south_release", lambda: env.events["north_received"]
            and env.check_success(probe="north_grip") and self._south_clear(env.mug))
        self.phase = "north_hang"
        target = env.rack.get_functional_point(0, "pose")
        pre_axis = "fp"
        if options.get("hang_reverse_normal", env.side_sign > 0):
            target = target * sapien.Pose(q=[0, 0, 1, 0])
            pre_axis = [0.0, 0.0, -1.0]
        align = options.get("hang_align_axis", [float(env.side_sign), 0.0, 2.0])
        constrain = options.get("hang_constraint", "align")
        transport = options.get("hang_transport_constraint", "free")
        approach = options.get("hang_pre_dis", 0.09)
        orient = min(0.04, approach)
        yield from self._move(env.move_by_displacement(arm, z=0.05,
                              constraint_pose=[1, 1, 1, 0, 0, 0], robot=north))
        orient_target = sapien.Pose(target.p + np.array([0.18 * env.side_sign, 0, 0]), target.q)
        kwargs = dict(functional_point_id=0, actor_axis=[0, 1, 0], align_axis=align,
                      pre_dis_axis=pre_axis, is_open=False, robot=north)
        yield from self._move(env.place_actor(env.mug, arm, target_pose=orient_target,
            constrain=constrain, pre_dis=orient, dis=orient, **kwargs))
        yield from self._hold(40)
        shaft = env.rack.get_functional_point(0, "matrix")[:3, 2]
        clearance = -(approach - orient) * shaft
        yield from self._move(env.move_by_displacement(arm,
            x=float(clearance[0]), y=float(clearance[1]), z=float(clearance[2]),
            constraint_pose=[1, 1, 1, 0, 0, 0], robot=north))
        yield from self._move(env.place_actor(env.mug, arm, target_pose=target,
            constrain=transport, pre_dis=approach, dis=approach, **kwargs))
        yield from self._hold(40)
        yield from self._move(env.place_actor(env.mug, arm, target_pose=target,
            constrain=transport, pre_dis=0.04, dis=options.get("hang_dis", -0.035), **kwargs))
        yield from self._wait("wait_hang_stable", lambda: self._stable(env.mug, 0.015, 0.15))
        yield from self._move(env.open_gripper(arm, pos=options.get("north_release_pos", 0.6), robot=north))
        yield from self._move(env.move_by_displacement(arm,
            z=options.get("north_retreat_distance", 0.03), move_axis="arm", robot=north))
        yield from self._move(env.open_gripper(arm, robot=north))
        yield from self._wait("wait_hanging_success", lambda: env.check_success())

def robot_targets(robot):
    action = np.asarray(robot.get_left_arm_jointState()
                        + robot.get_right_arm_jointState(), dtype=np.float32)
    velocity = np.asarray([float(joint.get_drive_velocity_target()[0])
                           for joint in robot.left_arm_joints + robot.right_arm_joints],
                          dtype=np.float32)
    grippers = [joint for joint, *_ in robot.left_gripper + robot.right_gripper]
    grip_position = np.asarray([float(joint.get_drive_target()[0]) for joint in grippers])
    grip_velocity = np.asarray([float(joint.get_drive_velocity_target()[0]) for joint in grippers])
    return action.copy(), velocity, grip_position, grip_velocity

class _RecordingMixin:
    __slots__ = ()

    def move(self, actions_by_arm1, actions_by_arm2=None, save_freq=-1, robot=None):
        previous = getattr(self, "_eval_recording_robot", None)
        self._eval_recording_robot = robot
        try:
            return self._eval_original_move(self, actions_by_arm1, actions_by_arm2,
                                            save_freq=save_freq, robot=robot)
        finally:
            self._eval_recording_robot = previous

    def _robot_delay(self, robot, delay_time, save_freq=None):
        previous = getattr(self, "_eval_recording_robot", None)
        self._eval_recording_robot = robot
        try:
            return self._eval_original_robot_delay(self, robot, delay_time, save_freq=save_freq)
        finally:
            self._eval_recording_robot = previous

    def grasp_actor(self, *args, **kwargs):
        # Capture the demonstrated presentation before north's first interaction.
        # The snapshot is a readiness reference, not a target copied into the scene.
        if (getattr(self, "_eval_north_frames", None) is not None
                and getattr(self, "task_name", None) in SOUTH_FIRST_TASKS
                and kwargs.get("robot") is self.north_robot
                and not hasattr(self, "_eval_presentation_pose")):
            actor = self.mug if self.task_name == "hanging_mug" else self.tea_box
            pose = actor.get_pose()
            self._eval_presentation_pose = np.r_[pose.p, pose.q].copy()
        return self._eval_original_grasp_actor(self, *args, **kwargs)

    def _step_simulation(self):
        gripper_targets = getattr(self, "_eval_north_gripper_targets", None)
        if gripper_targets is not None:
            position, velocity = gripper_targets
            grippers = [joint for joint, *_ in self.north_robot.left_gripper + self.north_robot.right_gripper]
            if len(grippers) != len(position):
                raise RuntimeError("North gripper embodiment differs from the expert trace")
            # set_gripper rate-limits opening. Restore the exact expert drive
            # targets so repeated hold frames do not change that opening profile.
            for joint, target, speed in zip(grippers, position, velocity):
                joint.set_drive_target(float(target))
                joint.set_drive_velocity_target(float(speed))
        frames = getattr(self, "_eval_north_frames", None)
        if frames is not None and (not getattr(self, "_eval_north_independent", False)
                                   or getattr(self, "_eval_recording_robot", None) is self.north_robot):
            # Capture commands BEFORE stepping, including unchanged targets in waits.
            frames.append(robot_targets(self.north_robot))
            if getattr(self, "_eval_recording_robot", None) is self.north_robot:
                self._eval_north_execution_end_step = len(frames)
        self._eval_original_step_simulation(self)
        observer = getattr(self, "_eval_task_observer", None)
        if observer is not None:
            observer.update()

_RECORDING_CLASSES = {}

_RENDERER = None

def enable_recording(env):
    original = type(env)
    if getattr(original, "_eval_recording_enabled", False):
        return
    if original not in _RECORDING_CLASSES:
        # Keep a single base and unchanged instance layout. Multiple inheritance
        # with a mixin is incompatible with actual Gym task __class__ assignment.
        _RECORDING_CLASSES[original] = type(
            original.__name__ + "Evaluation", (original,), {
                "__slots__": (),
                "_eval_recording_enabled": True,
                "_step_simulation": _RecordingMixin._step_simulation,
                "grasp_actor": _RecordingMixin.grasp_actor,
                "move": _RecordingMixin.move,
                "_robot_delay": _RecordingMixin._robot_delay,
                "_eval_original_step_simulation": staticmethod(original._step_simulation),
                "_eval_original_grasp_actor": staticmethod(getattr(original, "grasp_actor", None)),
                "_eval_original_move": staticmethod(original.move),
                "_eval_original_robot_delay": staticmethod(original._robot_delay),
            })
    env.__class__ = _RECORDING_CLASSES[original]


def start_north_recording(env):
    tasks = (Path(__file__).resolve().parents[1] / "envs/task/independent_task.txt").read_text().split()
    env._eval_north_independent = env.task_name in tasks
    env._eval_north_initial_targets = robot_targets(env.north_robot)
    env._eval_north_frames = []
    env._eval_north_execution_end_step = 0


def finish_north_recording(env, timestep, seed):
    frames = env._eval_north_frames
    if not frames:
        raise RuntimeError("Expert trial recorded no north physics steps")
    independent = env._eval_north_independent
    # A separate seeded generator keeps the delay reproducible without changing
    # scene randomization or instruction sampling. Preserve all north-local holds.
    delay = int(round(float(np.random.default_rng(seed).uniform(0.0, 0.5)) / timestep)) if independent else 0
    initial = env._eval_north_initial_targets
    hold = (initial[0], np.zeros_like(initial[1]), initial[2], np.zeros_like(initial[3]))
    frames = [hold] * delay + frames
    return NorthTrace(
        np.stack([frame[0] for frame in frames]), np.stack([frame[1] for frame in frames]), timestep,
        np.stack([frame[2] for frame in frames]), np.stack([frame[3] for frame in frames]),
        presentation_pose=getattr(env, "_eval_presentation_pose", None), start_delay_steps=delay,
        timeline="north_local" if independent else "expert_full",
        execution_end_step=env._eval_north_execution_end_step + delay)

def release_env(env, clear_cache=False):
    """Release scene references; keep the renderer context alive across episodes."""
    global _RENDERER
    counters = {name: getattr(env, name) for name in ("suc", "test_num") if hasattr(env, name)}
    if _RENDERER is None:
        _RENDERER = getattr(env, "renderer", None)
    try:
        viewer = getattr(env, "viewer", None)
        if viewer is not None:
            viewer.close()
        env.close_env(clear_cache=False)
    finally:
        scene = getattr(env, "scene", None)
        try:
            if scene is not None:
                scene.clear()
        finally:
            env.__dict__.clear()
            env.__dict__.update(counters)
            del scene
            gc.collect()
            if clear_cache:
                from sapien.render import clear_cache as clear_render_cache
                clear_render_cache()

def scene_signature(env):
    """Check physical reset consistency, without rendering or sampling RNG."""
    result = {}

    def visit(name, value, depth=0):
        if hasattr(value, "get_pose"):
            pose = value.get_pose()
            result[name + ".pose"] = np.r_[pose.p, pose.q].copy()
            if hasattr(value, "get_qpos"):
                result[name + ".qpos"] = np.asarray(value.get_qpos()).copy()
        elif depth < 2 and isinstance(value, dict):
            for key, item in value.items():
                visit(f"{name}.{key}", item, depth + 1)
        elif depth < 2 and isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(f"{name}.{index}", item, depth + 1)

    for name, value in vars(env).items():
        if not name.startswith("_"):
            visit(name, value)
    for side in ("south", "north"):
        robot = getattr(env, side + "_robot")
        result[side + ".qpos"] = np.asarray(robot.left_entity.get_qpos()).copy()
        pose = robot.left_entity.get_root_pose()
        result[side + ".root"] = np.r_[pose.p, pose.q]
    return result

def verify_reset(expected, actual, atol=1e-5):
    if expected.keys() != actual.keys():
        raise RuntimeError("Expert/policy reset produced different actors")
    for name, value in expected.items():
        if value.shape != actual[name].shape or not np.allclose(
                value, actual[name], atol=atol, rtol=0):
            raise RuntimeError(f"Expert/policy initial state mismatch: {name}")

class SouthPolicyEnv:
    """Policy adapter: 14D south actions in, synchronized 28D controls out."""

    def __init__(self, env, controller, action_steps):
        if isinstance(action_steps, bool) or int(action_steps) != action_steps or action_steps < 1:
            raise ValueError("policy_action_steps must be a positive integer")
        self.env = env
        self.controller = controller
        self.action_steps = int(action_steps)
        self.step_lim = env.step_lim
        self.take_action_cnt = 0
        self.physics_step = 0
        self.gpt_policy_stop_reason = None
        # Base take_action counts physics steps; the original budget counts model actions.
        env.step_lim = self.step_lim * self.action_steps
        if not np.isclose(env.scene.get_timestep(), controller.timestep):
            raise ValueError("Expert and policy simulation timesteps differ")

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_obs(self):
        observation = self.env.get_obs()
        # Retain current south camera names and support existing deployment adapters.
        cameras = {key: value for key, value in observation["observation"].items()
                   if not key.startswith("north_")}
        for alias, source in (("head_camera", "south_head_camera"),
                              ("left_camera", "south_fl_wrist_camera"),
                              ("right_camera", "south_fr_wrist_camera")):
            if source in cameras:
                cameras[alias] = cameras[source]
        observation["observation"] = cameras
        for field in ("joint_action", "joint_state"):
            values = observation.get(field, {})
            if "south_robot" in values:
                south = values["south_robot"]
                observation[field] = {
                    "south_robot": south,
                    "left_arm": list(south["fl_arm"]),
                    "left_gripper": south["fl_gripper"],
                    "right_arm": list(south["fr_arm"]),
                    "right_gripper": south["fr_gripper"],
                    "vector": np.asarray(list(south["fl_arm"]) + [south["fl_gripper"]]
                                         + list(south["fr_arm"]) + [south["fr_gripper"]]),
                }
        endpose = observation.get("endpose", {})
        if "south_robot" in endpose:
            observation["endpose"] = {"south_robot": endpose["south_robot"]}
        return observation

    def take_action(self, action, action_type="qpos"):
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_type != "qpos" or values.size != 14 or not np.isfinite(values).all():
            raise ValueError("South policy must output one finite 14D qpos action")
        if self.env.eval_success or self.take_action_cnt >= self.step_lim:
            return False
        self.take_action_cnt += 1
        for _ in range(self.action_steps):
            north_action, north_velocity = self.controller.action_at(self.physics_step)
            self.env._eval_north_gripper_targets = self.controller.gripper_targets_at(self.physics_step)
            executed = self.env.take_action(np.concatenate((values, north_action)),
                                            north_velocity=north_velocity)
            if not executed:
                break
            self.physics_step += 1
            self.controller.after_step()
            if (getattr(self.controller, "requires_completion", False)
                    and self.env.task_name != "scan_box"
                    and not self.controller.done):
                # Other reactive tasks still finish their native event sequence.
                self.env.eval_success = False
            if self.env.eval_success:
                break
        return True

    def request_policy_stop(self, reason):
        self.gpt_policy_stop_reason = str(reason)[:500]

    def apply_gpt_eef_edit(self, edit, state):
        from scipy.spatial.transform import Rotation
        arm = edit["arm"]
        current = np.asarray(self.env.get_arm_pose(arm, robot=self.env.south_robot), dtype=np.float64)
        position = current[:3] + np.asarray(edit["delta_position"], dtype=np.float64)
        old = Rotation.from_quat(current[3:][[1, 2, 3, 0]])
        delta = Rotation.from_rotvec(np.asarray(edit["delta_rotation_vector"], dtype=np.float64))
        q = (delta * old).as_quat()
        quaternion_wxyz = q[[3, 0, 1, 2]]
        gripper = edit["gripper"]
        if gripper == "keep":
            idx = 6 if arm == "left" else 13
            grip = float(np.asarray(state, dtype=np.float32)[idx])
        else:
            grip = 1.0 if gripper == "open" else 0.0
        return dict(arm=arm, position=position.tolist(), quaternion_wxyz=quaternion_wxyz.tolist(),
                    gripper_closed=bool(grip < .5))

    def execute_gpt_eef(self, target, *, max_physics_steps):
        """Plan a bounded EEF correction and execute it with synchronized north motion."""
        if self.eval_success or self.take_action_cnt >= self.step_lim:
            return False
        arm = target["arm"]
        robot = self.env.south_robot
        pose = np.asarray(target["position"] + target["quaternion_wxyz"], dtype=np.float64)
        current = np.asarray(self.env.get_arm_pose(arm, robot=robot), dtype=np.float64)
        if np.linalg.norm(pose[:3] - current[:3]) > .050001:
            raise ValueError("EEF correction exceeded simulator-side 5cm limit")
        from scipy.spatial.transform import Rotation
        old = Rotation.from_quat(current[3:][[1, 2, 3, 0]])
        new = Rotation.from_quat(pose[3:][[1, 2, 3, 0]])
        if (new * old.inv()).magnitude() > .350001:
            raise ValueError("EEF correction exceeded simulator-side 0.35rad limit")
        plan = robot.left_plan_path(pose) if arm == "left" else robot.right_plan_path(pose)
        if not plan or plan.get("status") != "Success":
            return False
        positions = np.asarray(plan.get("position", []), dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 6 or not len(positions) or not np.isfinite(positions).all():
            return False
        velocities = np.asarray(plan.get("velocity", np.zeros_like(positions)), dtype=np.float32)
        if velocities.shape != positions.shape or not np.isfinite(velocities).all():
            return False
        limit = max(1, int(max_physics_steps))
        if len(positions) > limit:
            indices = np.linspace(0, len(positions)-1, num=limit, dtype=int)
            positions, velocities = positions[indices], velocities[indices]
        left_now = np.asarray(robot.get_left_arm_jointState(), dtype=np.float32)
        right_now = np.asarray(robot.get_right_arm_jointState(), dtype=np.float32)
        gripper_index = 6 if arm == "left" else 13
        left_arm = left_now[:6].copy()
        right_arm = right_now[:6].copy()
        left_grip = float(left_now[6])
        right_grip = float(right_now[6])
        grip_value = 0.0 if target["gripper_closed"] else 1.0
        executed = 0
        for q, vel in zip(positions, velocities):
            if arm == "left":
                left_arm = q
                left_grip = grip_value
                south = np.r_[left_arm, left_grip, right_arm, right_grip]
                north_vel = np.zeros(12, dtype=np.float32)
                north_action, north_vel = self.controller.action_at(self.physics_step)
                self.env._eval_north_gripper_targets = self.controller.gripper_targets_at(self.physics_step)
                action = np.r_[south, north_action]
                if not self.env.take_action(action, north_velocity=north_vel):
                    break
            else:
                right_arm = q
                right_grip = grip_value
                south = np.r_[left_arm, left_grip, right_arm, right_grip]
                north_action, north_vel = self.controller.action_at(self.physics_step)
                self.env._eval_north_gripper_targets = self.controller.gripper_targets_at(self.physics_step)
                if not self.env.take_action(np.r_[south, north_action], north_velocity=north_vel):
                    break
            self.physics_step += 1
            executed += 1
            self.controller.after_step()
            if self.eval_success:
                break
        # EEF execution is capped in physics ticks; convert consumption to the
        # evaluator's policy-action budget accounting.
        self.take_action_cnt += max(1, int(np.ceil(executed / self.action_steps)))
        return executed > 0

def _setup(env, args, episode, seed):
    # setup_demo seeds NumPy/Torch; scene creation also uses Python's RNG.
    random.seed(seed)
    env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **deepcopy(args))


def configure_policy_evaluation(env, args):
    """Enable fast observations only after the policy reset; experts stay intact."""
    env._eval_defer_render = bool(args.get("eval_defer_render", True))
    env._eval_cache_contacts = bool(args.get("eval_cache_contacts", True))
    names = args.get("eval_observation_cameras")
    # RGB-only policies can omit unused cameras and third-view capture. Other
    # observation modalities retain the complete legacy camera path.
    if names is not None and not any(env.data_type.get(key, False) for key in
            ("depth", "pointcloud", "mesh_segmentation", "actor_segmentation")):
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError("eval_observation_cameras must be a nonempty list of names")
        selected = set(names)
        available = set(env.cameras.static_camera_name) | set(env.cameras.wrist_cameras)
        if env.eval_video_path is not None:
            # SouthPolicyEnv maps the video's head_camera alias to south head.
            selected.add("south_head_camera" if "south_head_camera" in available else "head_camera")
        if selected - available:
            raise ValueError(f"Unknown evaluation cameras: {sorted(selected - available)}")
        env._eval_camera_names = frozenset(selected)


def start_eval_video(path, width, height):
    return subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", "10", "-i", "-", "-an", "-pix_fmt", "yuv420p",
        "-vcodec", "libx264", "-preset", "veryfast", "-threads", "1", "-crf", "23",
        str(path)], stdin=subprocess.PIPE)

def sequential_late_start(south_start, north_end, observed_steps, action_steps, stable_steps,
                          threshold=5):
    deadline = north_end + threshold * action_steps
    if south_start is not None:
        return south_start > deadline
    # Wait for physical movement confirmation at the boundary.
    return True if observed_steps >= deadline + stable_steps else None


class SequentialTimingObserver:
    """Observe physical south motion; never delay or modify either robot."""

    ARM_THRESHOLD = 0.05  # radians, relative to the reset pose
    GRIPPER_THRESHOLD = 0.005  # metres of physical finger joint displacement
    STABLE_SECONDS = 0.02
    LATE_START_POLICY_STEPS = 5

    def __init__(self, env, trace, action_steps=15):
        if trace.execution_end_step is None or not 0 < trace.execution_end_step <= len(trace.action):
            raise ValueError("Sequential evaluation requires the expert north execution boundary")
        if isinstance(action_steps, bool) or not isinstance(action_steps, int) or action_steps < 1:
            raise ValueError("policy_action_steps must be a positive integer")
        self.action_steps = action_steps
        self.north_end = int(trace.execution_end_step)
        self.timestep = float(trace.timestep)
        self.stable_steps = max(1, round(self.STABLE_SECONDS / self.timestep))
        robot = env.south_robot
        self.groups = []
        for entity, arms, grippers in (
                (robot.left_entity, robot.left_arm_joints, robot.left_gripper),
                (robot.right_entity, robot.right_arm_joints, robot.right_gripper)):
            active = list(entity.get_active_joints())
            self.groups.append((entity, [active.index(joint) for joint in arms],
                                [active.index(joint) for joint, *_ in grippers]))
        self.initial_arms, self.initial_grippers = self.positions()
        self.steps, self.consecutive, self.south_start = 0, 0, None

    def positions(self):
        arms, grippers = [], []
        for entity, arm_indices, gripper_indices in self.groups:
            qpos = np.asarray(entity.get_qpos())
            arms.extend(qpos[arm_indices])
            grippers.extend(qpos[gripper_indices])
        return np.asarray(arms), np.asarray(grippers)

    def update(self):
        self.steps += 1
        if self.south_start is not None:
            return
        arms, grippers = self.positions()
        moved = (np.any(np.abs(arms - self.initial_arms) >= self.ARM_THRESHOLD)
                 or np.any(np.abs(grippers - self.initial_grippers) >= self.GRIPPER_THRESHOLD))
        self.consecutive = self.consecutive + 1 if moved else 0
        if self.consecutive >= self.stable_steps:
            # Zero-based start of the first interval with confirmed movement.
            self.south_start = self.steps - self.consecutive

    def metrics(self):
        deadline = self.north_end + self.LATE_START_POLICY_STEPS * self.action_steps
        late = sequential_late_start(self.south_start, self.north_end, self.steps,
                                     self.action_steps, self.stable_steps, self.LATE_START_POLICY_STEPS)
        return dict(early_start=self.south_start is not None and self.south_start < self.north_end,
                    late_start=late,
                    late_start_threshold_policy_steps=self.LATE_START_POLICY_STEPS,
                    late_start_threshold_physics_steps=self.LATE_START_POLICY_STEPS * self.action_steps,
                    late_start_threshold_seconds=self.LATE_START_POLICY_STEPS * self.action_steps * self.timestep,
                    late_start_deadline_step=deadline,
                    south_start_step=self.south_start,
                    south_start_seconds=self.south_start * self.timestep if self.south_start is not None else None,
                    north_completion_step=self.north_end, north_completion_seconds=self.north_end * self.timestep,
                    timing_observed_physics_steps=self.steps,
                    timing_arm_threshold_radians=self.ARM_THRESHOLD,
                    timing_gripper_threshold_meters=self.GRIPPER_THRESHOLD,
                    timing_stable_seconds=self.STABLE_SECONDS)


class IndependentInterferenceObserver:
    """North failure is the agreed interference proxy for accepted expert seeds."""

    def __init__(self, env, trace):
        self.env = env
        self.north_end = trace.execution_end_step
        if self.north_end is None or not 0 < self.north_end <= len(trace.action):
            raise ValueError("Independent evaluation requires the north execution boundary")
        self.steps = 0

    def update(self):
        self.steps += 1

    def north_success(self):
        # Use exactly the north-side terms of each task's check_success().
        # Never infer this from overall success: south may fail independently.
        env, task = self.env, self.env.task_name
        if task == "click_alarmclock":
            return bool(env.mouse_clicked)
        if task == "click_bell":
            return bool(env.north_clicked)
        if task == "lift_pot":
            return bool(env.north_bell_clicked)
        if task == "shake_bottle":
            return bool(env.north_mouse_clicked)
        if task == "stamp_seal":
            return bool(env.check_actors_contact(env.north_stamp.get_name(), env.north_paper.get_name()))
        if task == "pick_bottle":
            return bool(env.mouse.get_pose().p[2] > env.mouse_start_z + 0.08)
        if task == "rotate_qrcode":
            return not env.check_actors_contact(env.bottle.get_name(), "table")
        if task == "stack_blocks":
            lower = env.blocks["north_red_1"].get_pose().p
            upper = env.blocks["north_red_2"].get_pose().p
            marker = env.position_markers["north_position_marker"].get_pose().p
            return bool(np.linalg.norm(lower[:2] - marker[:2]) < 0.06
                        and np.linalg.norm(upper[:2] - marker[:2]) < 0.06
                        and abs(upper[2] - lower[2] - 0.05) < 0.03)
        if task == "place_mouse_pad":
            pose = env.north_mouse.get_pose()
            q = np.abs(np.asarray(pose.q))
            aligned = abs(q[2] * q[3] - 0.49) < 0.02 or abs(q[0] * q[1] - 0.49) < 0.02
            centered = np.all(np.abs(pose.p[:2] - env.north_pad.get_pose().p[:2]) < [0.025, 0.020])
            return bool(aligned and centered and env.north_robot.is_left_gripper_open())
        if task == "place_empty_cup":
            cup = np.asarray(env.north_cup.get_functional_point(0, "pose").p)
            coaster = np.asarray(env.north_coaster.get_functional_point(0, "pose").p)
            return bool(np.linalg.norm(cup[:2] - coaster[:2]) < 0.035
                        and abs(cup[2] - coaster[2]) < 0.015
                        and env.north_robot.is_left_gripper_open())
        raise ValueError(f"Unsupported independent task: {task}")

    def metrics(self, evaluation_error=None):
        complete = self.steps >= self.north_end
        north_success = bool(self.north_success()) if not evaluation_error else None
        # Early overall success already proves the north objective, even when
        # its terminal hold frames have not all played. An unfinished failure
        # provides no evidence of interference and must remain unmeasured.
        reason = ('evaluation_error' if evaluation_error else
                  'north_trace_incomplete' if not complete and not north_success else None)
        return dict(north_task_success=north_success, north_trace_completed=complete,
                    north_execution_end_step=int(self.north_end),
                    interference=None if reason else not north_success,
                    interference_exclusion_reason=reason)


def interaction_timing_failure_reason(termination, phase, detail):
    """Attribute missed interaction deadlines under the benchmark timing rule."""
    if termination not in ('action_budget', 'north_wait_timeout'):
        return None
    if detail == 'transition_observation_too_short':
        return 'interaction_preparation_too_late'
    if phase == 'north_post_interaction':
        return 'insufficient_time_for_north_completion'
    return None


class CollaborativeInteractionObserver:
    """Attribute failure from physical milestones, independently of termination."""

    TRANSITION_POSITION_THRESHOLD = 0.02  # metres of held-object motion
    TRANSITION_ANGLE_THRESHOLD = np.deg2rad(10.0)
    TRANSITION_APPROACH_THRESHOLD = 0.03  # metres closer to next object
    TRANSITION_APPROACH_RADIUS = 0.15
    TRANSITION_MIN_OBSERVATION_SECONDS = 0.5
    METRICS_VERSION = 4

    def __init__(self, env, trace):
        self.env, self.task = env, env.task_name
        self.steps, self.events, self.counts, self.evidence = 0, {}, {}, {}
        self.transitions = {}
        self.entry_transition = None
        self.presentation_reference = getattr(trace, 'presentation_pose', None)
        self.transition_arm = getattr(env, 'south_arm', None)
        if self.transition_arm is None:
            # Some tasks assign roles only inside play_once(), bypassed by eval.
            own = {'pass_blocks': 'block', 'stack_mouse_block': 'block',
                   'put_mouse_basket': 'mouse', 'hit_block_hammer': 'hammer'}.get(self.task)
            if own:
                self.transition_arm = 'left' if getattr(env, own).get_pose().p[0] < 0 else 'right'
        self.timestep = float(trace.timestep)
        self.contact_cache = {}
        self.stable_steps = max(1, round(0.04 / trace.timestep))
        self.lift_threshold = {'stack_mouse_block': 0.05, 'put_mouse_basket': 0.03}.get(self.task, 0.04)
        self.initial_z = {name: float(getattr(env, name).get_pose().p[2])
                          for name in ('tea_box', 'mug', 'mouse', 'block', 'hammer', 'bottle', 'stamp')
                          if hasattr(env, name)}
        self.phase = 'unlocalized'
        self.direction = ('south_to_north' if self.task in SOUTH_FIRST_TASKS else
                          'north_to_south' if self.task in ('pass_mouse', 'pass_blocks',
                                                          'handover_bottle', 'reorient_bottle') else 'joint_operation')

    def contact(self, actor, robot):
        key = (id(actor), id(robot))
        if key not in self.contact_cache:
            fingers = {joint.child_link for joint, *_ in robot.left_gripper + robot.right_gripper}
            self.contact_cache[key] = any(
                contact.points and any(contact.bodies[index].entity == actor.actor
                                       and contact.bodies[1 - index] in fingers for index in (0, 1))
                for contact in (self.env.get_step_contacts() if hasattr(self.env, "get_step_contacts")
                                else self.env.scene.get_contacts()))
        return bool(self.contact_cache[key])

    def lifted(self, name):
        actor = getattr(self.env, name)
        return (actor.get_pose().p[2] > self.initial_z[name] + self.lift_threshold
                and self.contact(actor, self.env.south_robot))

    def latch(self, name, condition, stable=True):
        self.evidence[name] = bool(condition)
        self.counts[name] = self.counts.get(name, 0) + 1 if condition else 0
        if name not in self.events and self.counts[name] >= (self.stable_steps if stable else 1):
            self.events[name] = self.steps
        return name in self.events

    def south_clear(self, actor):
        env = self.env
        return (not self.contact(actor, env.south_robot)
                and all(np.linalg.norm(np.asarray(env.get_arm_pose(arm, robot=env.south_robot)[:3])
                                       - actor.get_pose().p) > 0.12 for arm in ('left', 'right')))

    def observe_transition(self, name, actor_name, pickup=False, target_xy=None, region_bounds=None, goal_radius=0.05, prerequisite_ready=True):
        """Record an attempted next primitive, not its success or model intent.

        Only an observed preceding milestone opens a transition. Incidental
        motion of the other arm and contact jitter cannot count as initiation.
        """
        env = self.env
        actor = getattr(env, actor_name)
        pose = actor.get_pose()
        position = np.asarray(pose.p, dtype=float)
        quaternion = np.asarray(pose.q, dtype=float)
        quaternion = quaternion / np.linalg.norm(quaternion)
        arm = env.stamp_arm if actor_name == 'stamp' else self.transition_arm or env.south_arm
        ee_pose = np.asarray(env.get_arm_pose(arm, robot=env.south_robot), dtype=float)
        ee = ee_pose[:3]
        ee_quaternion = ee_pose[3:] / np.linalg.norm(ee_pose[3:])
        distance = float(np.linalg.norm(ee - position))
        held = self.contact(actor, env.south_robot)
        record = self.transitions.setdefault(name, dict(
            boundary_step=self.steps, actor=actor_name, kind='post_interaction',
            primitive='pickup' if pickup else 'move_held_object',
            position=position.tolist(), quaternion=quaternion.tolist(), approach_distance=distance,
            ee_position=ee.tolist(), ee_quaternion=ee_quaternion.tolist(),
            held_at_boundary=bool(held), started=False, start_step=None))
        displacement = float(np.linalg.norm(position - record['position']))
        angle = float(2 * np.arccos(np.clip(abs(quaternion @ np.asarray(record['quaternion'])), 0, 1)))
        approach = record['approach_distance'] - distance
        ee_displacement = float(np.linalg.norm(ee - record['ee_position']))
        ee_angle = float(2 * np.arccos(np.clip(abs(
            ee_quaternion @ np.asarray(record['ee_quaternion'])), 0, 1)))
        active_motion = ee_displacement >= 0.01 or ee_angle >= np.deg2rad(5.0)
        attempted = ((held or (approach >= self.TRANSITION_APPROACH_THRESHOLD
                               and distance <= self.TRANSITION_APPROACH_RADIUS)) if pickup else
                     held and active_motion and (displacement >= self.TRANSITION_POSITION_THRESHOLD
                               or angle >= self.TRANSITION_ANGLE_THRESHOLD))
        if target_xy is not None or region_bounds is not None:
            # Entry into interaction requires motion toward the interaction
            # target, not merely continuing to lift or waving elsewhere.
            if 'interaction_target_xy' not in record:
                record.update(kind='pre_interaction', goal_radius=float(goal_radius),
                              interaction_target_xy=np.asarray(target_xy).tolist() if target_xy is not None else None,
                              interaction_region_bounds=[float(x) if np.isfinite(x) else None for x in region_bounds] if region_bounds is not None else None)
            if record['interaction_target_xy'] is not None:
                target = np.asarray(record['interaction_target_xy'])
                goal_distance = float(np.linalg.norm(position[:2] - target))
                initial_distance = float(np.linalg.norm(np.asarray(record['position'])[:2] - target))
                reached = goal_distance <= record['goal_radius']
            else:
                bounds = np.asarray([np.inf if x is None else x for x in record['interaction_region_bounds']])
                goal_distance = float(np.linalg.norm(np.maximum(np.abs(position[:2]) - bounds, 0)))
                initial_distance = float(np.linalg.norm(np.maximum(np.abs(np.asarray(record['position'])[:2]) - bounds, 0)))
                reached = goal_distance <= 1e-6
            progress = initial_distance - goal_distance
            attempted = held and (reached or (active_motion
                and displacement >= self.TRANSITION_POSITION_THRESHOLD
                and progress >= self.TRANSITION_POSITION_THRESHOLD))
            ready_step = record.setdefault('prerequisite_ready_step', None)
            if prerequisite_ready and ready_step is None:
                ready_step = record['prerequisite_ready_step'] = self.steps
            record.update(goal_distance=goal_distance, goal_progress=progress,
                          interaction_region_reached=bool(reached),
                          prerequisite_ready=bool(prerequisite_ready),
                          ready_observed_seconds=(self.steps - ready_step) * self.timestep if ready_step is not None else 0.0)
        started = self.latch(name + '_started', attempted)
        if started and not record['started']:
            record.update(started=True, start_step=self.events[name + '_started'])
        # Losing a received object is an execution failure, rather than proof
        # that the model simply never switched stages.
        lost = (not pickup and record['held_at_boundary'] and not held
                and position[2] < record['position'][2] - 0.03)
        self.latch(name + '_object_lost', lost)
        record.update(position_displacement=displacement, angle_change_radians=angle,
                      approach_progress=approach, ee_displacement=ee_displacement,
                      ee_angle_change_radians=ee_angle,
                      observed_seconds=(self.steps - record['boundary_step']) * self.timestep,
                      current_contact=bool(held),
                      object_lost=name + '_object_lost' in self.events)

    def update(self):
        self.steps += 1
        self.contact_cache.clear()
        env, task = self.env, self.task
        if task in ('scan_box', 'stamp_box', 'hanging_mug'):
            if task == 'scan_box':
                prepared = self.latch('south_prepared', self.lifted('tea_box'))
                completed = self.latch('interaction_completed', env.scan_completed, stable=False)
                self.phase = 'south_post_interaction' if completed else 'interaction' if prepared else 'south_pre_interaction'
            elif task == 'stamp_box':
                prepared = self.latch('south_prepared', env.airborne and any(env.tea_grips['south'].values()))
                received = self.latch('handover_completed', env.events['north_only']
                                      and self.south_clear(env.tea_box), stable=False)
                stamp_ready = self.latch('stamp_prepared', self.lifted('stamp'))
                completed = self.latch('interaction_completed', env.events['stamp_withdrawn'], stable=False)
                self.phase = ('north_post_interaction' if completed else
                              'interaction' if prepared and (not received or stamp_ready) else
                              'south_post_interaction' if received else 'south_pre_interaction')
            else:
                prepared = self.latch('south_prepared', env.events['south_lifted'], stable=False)
                completed = self.latch('interaction_completed', env.events['north_received']
                                       and env.check_success(probe='north_grip') and self.south_clear(env.mug))
                self.phase = 'north_post_interaction' if completed else 'interaction' if prepared else 'south_pre_interaction'
        elif task in ('pass_mouse', 'pass_blocks'):
            name = 'mouse' if task == 'pass_mouse' else 'block'
            actor = getattr(env, name)
            north_lifted = self.latch('north_lifted', actor.get_pose().p[2] > self.initial_z[name] + 0.08
                                      and self.contact(actor, env.north_robot))
            delivered = self.latch('north_delivered', north_lifted
                                   and env.check_actors_contact(actor.get_name(), 'table')
                                   and np.linalg.norm(actor.get_pose().p[:2] - env.handover_xy) < 0.05
                                   and not self.contact(actor, env.north_robot))
            received = self.latch('interaction_completed', delivered and self.contact(actor, env.south_robot)
                                  and (task == 'pass_mouse' or actor.get_pose().p[2] > self.initial_z[name] + 0.05
                                       and not self.contact(actor, env.north_robot)))
            self.phase = 'south_post_interaction' if received else 'interaction' if delivered else 'north_pre_interaction'
        elif task in ('handover_bottle', 'reorient_bottle'):
            if task == 'handover_bottle':
                north_holds = env.check_success(milestone='north_lifted')
                south_holds = env.check_success(milestone='south_supported')
            else:
                airborne = env.check_success(probe='airborne')
                north_holds = airborne and env.check_success(env.north_robot, probe='contact')
                south_holds = airborne and env.check_success(env.south_robot, probe='contact')
            near = np.all(np.abs(env.bottle.get_pose().p - np.asarray(env.bottle_middle_pose[:3])) < [0.06, 0.06, 0.08])
            delivered = self.latch('north_delivered', north_holds and near)
            shared = self.latch('shared_grasp', delivered and self.contact(env.bottle, env.south_robot)
                                and self.contact(env.bottle, env.north_robot))
            received = self.latch('interaction_completed', delivered and south_holds
                                  and not self.contact(env.bottle, env.north_robot))
            self.phase = 'south_post_interaction' if received else 'interaction' if delivered or shared else 'north_pre_interaction'
        else:
            name = {'stack_mouse_block': 'block', 'put_mouse_basket': 'mouse', 'hit_block_hammer': 'hammer'}[task]
            prepared = self.latch('south_prepared', self.lifted(name))
            if task == 'stack_mouse_block':
                delivered = env.mouse_placed
            elif task == 'hit_block_hammer':
                delivered = env.north_place_success
            else:
                delivered = (env.check_actors_contact('basket', 'table')
                             and np.linalg.norm(env.basket.get_pose().p[:2] - env.basket_center) < 0.06
                             and not self.contact(env.basket, env.north_robot))
            self.latch('north_delivered', delivered, stable=False)
            # Here south picks its own object, not the object north delivered.
            self.phase = 'interaction' if prepared else 'south_pre_interaction'

        self.entry_transition = None
        if self.phase == 'interaction':
            if task in ('scan_box', 'stamp_box', 'hanging_mug'):
                receipt = ('handover_completed' in self.events if task == 'stamp_box' else
                           bool(env.events.get('north_received')) if task == 'hanging_mug' else
                           'interaction_completed' in self.events)
                if task == 'stamp_box' and receipt and 'stamp_prepared' in self.events:
                    if not env.events.get('stamped', False):
                        self.entry_transition = 'stamp_pickup_to_stamping'
                        self.observe_transition(self.entry_transition, 'stamp', target_xy=env.tea_box.get_pose().p[:2])
                elif not receipt:
                    self.entry_transition = 'pickup_to_presentation'
                    actor = 'mug' if task == 'hanging_mug' else 'tea_box'
                    if task == 'scan_box':
                        if self.presentation_reference is not None:
                            self.observe_transition(self.entry_transition, actor, target_xy=self.presentation_reference[:2])
                    else:
                        bounds = [0.22, 0.12] if task == 'stamp_box' else [np.inf, 0.12]
                        self.observe_transition(self.entry_transition, actor, region_bounds=bounds)
            elif task in ('stack_mouse_block', 'put_mouse_basket', 'hit_block_hammer'):
                self.entry_transition = 'pickup_to_joint_operation'
                # Observe anticipatory South motion as soon as its own object
                # is prepared, but only time missing switches after North delivery.
                own = {'stack_mouse_block': 'block', 'put_mouse_basket': 'mouse',
                       'hit_block_hammer': 'hammer'}[task]
                radius = 0.05
                if task == 'stack_mouse_block':
                    target_xy = env.mouse_center
                    radius = env.MAX_MOUSE_BLOCK_DISTANCE
                elif task == 'hit_block_hammer':
                    target_xy = env.centre_xy
                else:
                    ee = np.asarray(env.get_arm_pose(self.transition_arm, robot=env.south_robot)[:2])
                    # Project the native basket opening to its delivery centre;
                    # it may still be carried by North when observation begins.
                    offset = env.basket_center - env.basket.get_pose().p[:2]
                    openings = [np.asarray(env.basket.get_functional_point(i, 'list'))[:2] + offset for i in (0, 1)]
                    target_xy = min(openings, key=lambda xy: np.linalg.norm(xy - ee))
                self.observe_transition(self.entry_transition, own, target_xy=target_xy, goal_radius=radius,
                                        prerequisite_ready='north_delivered' in self.events)

        if task == 'stamp_box' and 'handover_completed' in self.events:
            self.observe_transition('handover_to_stamp_pickup', 'stamp', pickup=True)
        elif task == 'scan_box' and 'interaction_completed' in self.events:
            self.observe_transition('scan_to_place', 'tea_box')
        elif task in ('pass_blocks', 'handover_bottle', 'reorient_bottle') and 'interaction_completed' in self.events:
            name = 'block' if task == 'pass_blocks' else 'bottle'
            if task == 'reorient_bottle' and env.inspection_completed:
                self.observe_transition('inspection_to_place', name)
            else:
                self.observe_transition('receipt_to_inspection' if task == 'reorient_bottle'
                                        else 'receipt_to_place', name)

    def metrics(self, success=False, evaluation_error=None, north_phase=None, policy_stopped=False):
        tail = (evaluation_error or '').strip().splitlines()
        tail = tail[-1] if tail else ''
        planning = tail.startswith(('RuntimeError: North path planning failed during ',
                                    'RuntimeError: North planning failed during '))
        waiting = tail.startswith('TimeoutError: North timed out during ')
        termination = ('north_planning_failed' if planning else 'north_wait_timeout' if waiting else
                       'evaluation_error' if evaluation_error else None if success else
                       'policy_stop' if policy_stopped else 'action_budget')
        phase = self.phase
        if self.task == 'scan_box' and self.env.scan_completed:
            phase = 'south_post_interaction'
        if phase == 'south_pre_interaction':
            stage = 'south_pickup_own_object'
        elif phase == 'north_pre_interaction':
            stage = 'north_delivery_not_observed'
        elif phase == 'north_post_interaction':
            stage = 'north_completion_not_observed'
        elif phase == 'unlocalized':
            stage = 'physical_events_unavailable'
        elif phase == 'south_post_interaction':
            stage = 'south_stamp_pickup' if self.task == 'stamp_box' else 'south_independent_operation'
        elif self.task == 'scan_box':
            stage = {'wait_presentation': 'south_presentation', 'wait_scan_target': 'scan_target_presentation',
                     'wait_scan': 'scan_contact'}.get(north_phase, 'joint_scanning')
        elif self.task in ('stamp_box', 'hanging_mug'):
            stage = ('joint_stamping' if 'stamp_prepared' in self.events and self.task == 'stamp_box' else
                     'release_and_retreat' if self.env.events.get('shared_grasp', False)
                     or self.env.events.get('north_received', False) else 'presentation_or_receipt')
        elif self.task in ('pass_mouse', 'pass_blocks'):
            stage = 'south_click_delivered_mouse' if self.task == 'pass_mouse' else 'south_pickup_from_middle'
        elif self.task in ('handover_bottle', 'reorient_bottle'):
            stage = 'release_and_support' if 'shared_grasp' in self.events else 'airborne_receipt'
        else:
            stage = 'joint_target_operation' if 'north_delivered' in self.events else 'waiting_north_delivery'
        if success:
            category, detail, failed = None, None, False
        elif evaluation_error and not (planning or waiting):
            category, detail, failed = 'evaluation_error', 'unexpected_exception', None
        elif planning:
            category, detail, failed = 'interaction_failure', 'north_planning_failed', True
        elif phase == 'interaction':
            category, detail, failed = 'interaction_failure', stage, True
        elif phase in ('south_pre_interaction', 'south_post_interaction'):
            category, detail, failed = 'south_action_failure', stage, False
        else:
            category, detail, failed = 'unlocalized', phase, None
        subtype = ('interaction_execution_failure' if category == 'interaction_failure' else
                   'south_action_failure' if category == 'south_action_failure' else None)
        transition = None
        entry_name = getattr(self, 'entry_transition', None)
        if not success and not planning and category == 'interaction_failure' and entry_name:
            transition = getattr(self, 'transitions', {}).get(entry_name)
            if transition is None:
                category, detail, failed, subtype = 'unlocalized', 'interaction_entry_evidence_unavailable', None, None
            elif not transition.get('prerequisite_ready', True):
                category, detail, failed, subtype = 'unlocalized', 'waiting_north_delivery', None, None
            elif transition.get('object_lost'):
                detail = 'own_object_lost_before_interaction'
            elif not transition['started']:
                if transition.get('ready_observed_seconds', transition['observed_seconds']) < self.TRANSITION_MIN_OBSERVATION_SECONDS:
                    category, detail, failed, subtype = 'unlocalized', 'transition_observation_too_short', None, None
                else:
                    detail, subtype = entry_name, 'interaction_transition_failure'
        if not success and category == 'south_action_failure'  and phase == 'south_post_interaction':
            names = {'stamp_box': 'handover_to_stamp_pickup', 'scan_box': 'scan_to_place',
                     'pass_blocks': 'receipt_to_place', 'handover_bottle': 'receipt_to_place',
                     'reorient_bottle': 'inspection_to_place' if getattr(self.env, 'inspection_completed', False)
                                       else 'receipt_to_inspection'}
            transition = getattr(self, 'transitions', {}).get(names.get(self.task))
            if self.task not in names:
                pass  # No further South primitive is defined for this task.
            elif transition is None:
                # Missing observations must not become a positive transition diagnosis.
                category, detail, failed, subtype = 'unlocalized', 'transition_evidence_unavailable', None, None
            elif transition.get('object_lost') and not transition['started']:
                category, detail, failed, subtype = ('interaction_failure', 'received_object_lost', True,
                                                     'interaction_execution_failure')
            elif not transition['started'] and transition['observed_seconds'] < self.TRANSITION_MIN_OBSERVATION_SECONDS:
                category, detail, failed, subtype = 'unlocalized', 'transition_observation_too_short', None, None
            elif not transition['started']:
                category, detail, failed, subtype = ('interaction_failure', names[self.task], True,
                                                     'interaction_transition_failure')
        timing_failure = interaction_timing_failure_reason(termination, phase, detail)
        if not success and timing_failure:
            category, detail, failed, subtype = ('interaction_failure', timing_failure, True,
                                                 'interaction_execution_failure')
        # Benchmark attribution rule: unresolved normal task failures belong to
        # interaction coordination. Unexpected exceptions remain evaluation errors.
        if not success and termination != 'evaluation_error' and failed is None:
            category, failed, subtype = ('interaction_failure', True, 'interaction_execution_failure')
        if subtype == 'interaction_transition_failure':
            stage = detail
        interaction_started = phase in ('interaction', 'south_post_interaction', 'north_post_interaction')
        if entry_name in ('pickup_to_presentation', 'pickup_to_joint_operation'):
            entry = getattr(self, 'transitions', {}).get(entry_name)
            interaction_started = bool(entry and entry['started'])
        return dict(interaction_failure=failed, failure_category=category, failure_subcategory=subtype,
                    interaction_execution_failure=False if success else subtype == 'interaction_execution_failure'
                        if subtype else None,
                    interaction_transition_failure=False if success else subtype == 'interaction_transition_failure'
                        if subtype else None,
                    south_action_failure=False if success else subtype == 'south_action_failure' if subtype else None,
                    collaboration_metrics_version=self.METRICS_VERSION,
                    transition_observations=getattr(self, 'transitions', {}),
                    transition_position_threshold_meters=self.TRANSITION_POSITION_THRESHOLD,
                    transition_angle_threshold_radians=float(self.TRANSITION_ANGLE_THRESHOLD),
                    transition_approach_threshold_meters=self.TRANSITION_APPROACH_THRESHOLD,
                    transition_approach_radius_meters=self.TRANSITION_APPROACH_RADIUS,
                    transition_min_observation_seconds=self.TRANSITION_MIN_OBSERVATION_SECONDS,
                    failure_detail=detail, termination_reason=termination, collaboration_phase=phase,
                    interaction_stage=stage, interaction_started=interaction_started,
                    interaction_completed=success or 'interaction_completed' in self.events,
                    interaction_direction=self.direction, interaction_events=dict(self.events),
                    interaction_evidence=dict(self.evidence),
                    interaction_observed_physics_steps=self.steps,
                    interaction_lift_threshold_meters=self.lift_threshold, interaction_stable_seconds=0.04)


class TaskObserver:
    def __init__(self, env, north_trace=None, action_steps=15):
        self.env = env
        self.task = env.task_name
        self.state = {}
        self.trace = north_trace
        self.steps = 0
        self.diagnostics = {'samples': 0, 'passing_conditions': {}, 'first_native_placement': None}
        self.timing = (SequentialTimingObserver(env, north_trace, action_steps)
                       if north_trace is not None and self.task in SEQUENTIAL_TASKS else None)
        self.interference = (IndependentInterferenceObserver(env, north_trace)
                             if north_trace is not None and self.task in INDEPENDENT_TASKS else None)
        self.collaboration = (CollaborativeInteractionObserver(env, north_trace)
                              if north_trace is not None and self.task in COLLABORATIVE_TASKS else None)
        if self.task == "shake_bottle":
            env.south_start_z = float(env.south_bottle.get_pose().p[2])
        elif self.task == "put_phone":
            # play_once() normally sets these from the initial layout. Policy
            # resets bypass it, but the native phone probe needs south_arm.
            if not hasattr(env, "south_arm"):
                env.south_arm = "left" if env.phone.get_pose().p[0] < 0 else "right"
            if not hasattr(env, "north_arm"):
                env.north_arm = "right" if env.alarmclock.get_pose().p[0] < 0 else "left"

    def contact(self, actor, robot):
        return bool(self.env.get_gripper_actor_contact_position(actor.get_name(), robot=robot))

    def home(self):
        env = self.env
        robot = env.north_robot
        side = str(env.north_arm)
        current = np.asarray(robot.get_left_ee_pose() if side == "left" else robot.get_right_ee_pose())
        target = np.asarray(robot.left_original_pose if side == "left" else robot.right_original_pose)
        return np.linalg.norm(current[:3] - target[:3]) < 0.04 and abs(current[3:] @ target[3:]) > 0.98

    def update(self):
        self.steps += 1
        if self.timing is not None:
            self.timing.update()
        if self.interference is not None:
            self.interference.update()
        env, task = self.env, self.task
        if task in ("press_stapler", "put_bread_skillet", "turn_switch"):
            probe = {"press_stapler": "laptop", "put_bread_skillet": "switch", "turn_switch": "fan"}[task]
            completed = env.check_success(probe=probe)
            self.state["north_done"] = self.state.get("north_done", False) or completed
            if task == "put_bread_skillet":
                if self.state["north_done"] and self.home():
                    env.north_reset = True
            elif (self.trace is not None and self.trace.execution_end_step is not None
                  and self.steps >= self.trace.execution_end_step
                  and not self.state.get("north_reset_checked", False)):
                # Native tasks mark reset after the recorded return motion;
                # they impose no additional measured home-pose tolerance.
                env.north_reset = bool(env.plan_success and
                    (completed if task == "turn_switch" else True))
                self.state["north_reset_checked"] = True
        elif task == "put_phone":
            # Replay bypasses play_once(), so latch the real north contact here
            # before retreat removes it. Phone placement remains a live check.
            env.alarm_clicked = bool(env.alarm_clicked or env.check_success(probe="alarm"))
        elif task == "table_setting":
            env.cup_placed = bool(np.linalg.norm(env.cup.get_pose().p[:2] - env.cup_target[:2]) < 0.04)
            env.tea_box_placed = bool(np.linalg.norm(env.tea_box.get_pose().p[:2] - env.tea_target[:2]) < 0.1)
        elif task in ("pass_mouse", "pass_blocks", "hit_block_hammer"):
            actor = env.mouse if task == "pass_mouse" else env.block
            start_z = env.mouse_start_z if task == "pass_mouse" else env.block_start_z
            lifted = actor.get_pose().p[2] > start_z + 0.08
            env.north_lift_success |= bool(lifted)
            target = env.centre_xy if task == "hit_block_hammer" else env.handover_xy
            placed = env.north_lift_success and env.check_actors_contact(actor.get_name(), "table")
            placed = placed and np.linalg.norm(actor.get_pose().p[:2] - target) < 0.05
            env.north_place_success |= bool(placed)
            if task == "pass_mouse":
                env.south_clicked |= bool(env.north_place_success and self.contact(actor, env.south_robot))
            elif task == "pass_blocks":
                env.south_lift_success |= bool(env.north_place_success
                    and actor.get_pose().p[2] > start_z + 0.05)
                env.south_place_success = bool(env.south_lift_success
                    and env.check_actors_contact(actor.get_name(), "table")
                    and np.linalg.norm(actor.get_pose().p[:2] - env.south_target_xy) < 0.05)
            else:
                env.hammer_lifted |= bool(env.hammer.get_pose().p[2] > env.hammer_start_z + 0.04)
        elif task == "stack_mouse_block":
            env.mouse_placed |= bool(env.check_actors_contact("mouse", "table")
                and np.linalg.norm(env.mouse.get_pose().p[:2] - env.mouse_center) < 0.06)
            env.block_lifted |= bool(env.block.get_pose().p[2] > env.block_start_z + 0.05)
            distance = np.linalg.norm(env.block.get_pose().p[:2] - env.mouse.get_pose().p[:2])
            env.block_placed = bool(env.block_lifted and env.check_actors_contact("block", "table")
                and env.MIN_MOUSE_BLOCK_DISTANCE <= distance <= env.MAX_MOUSE_BLOCK_DISTANCE)
        elif task == "reorient_bottle":
            inspecting = (env.bottle.get_pose().to_transformation_matrix()[2, 1] < -np.cos(np.deg2rad(10))
                and env.check_success(probe="airborne")
                and env.check_success(env.south_robot, probe="contact")
                and not env.check_success(env.north_robot, probe="contact", require_both=False))
            # Match the native inspection snapshot; no continuous-hold gate.
            env.inspection_completed |= bool(inspecting)
        elif task == "shake_bottle":
            z = float(env.south_bottle.get_pose().p[2])
            held = z > env.south_start_z + 0.07 and self.contact(env.south_bottle, env.south_robot)
            if not held:
                self.state.clear()
            else:
                # Count actual alternating vertical strokes, not elapsed expert time.
                anchor = self.state.setdefault("anchor", z)
                direction = self.state.get("direction", 0)
                delta = z - anchor
                threshold = 0.015  # Evaluation tolerance: 1.5 cm per alternating stroke.
                new_direction = 1 if delta >= threshold else -1 if delta <= -threshold else 0
                if new_direction and new_direction != direction:
                    self.state["strokes"] = self.state.get("strokes", 0) + 1
                    self.state["direction"] = new_direction
                    self.state["anchor"] = z
                elif direction and (z - anchor) * direction > 0:
                    self.state["anchor"] = z
                env.south_shake_completed |= self.state.get("strokes", 0) >= 2 * env.SHAKE_CYCLES
        if self.collaboration is not None:
            self.collaboration.update()
            if self.task in ('pass_blocks', 'stamp_box') and self.collaboration.steps % 25 == 0:
                snapshot = self.diagnostic_state()
                self.diagnostics['samples'] += 1
                for name, passed in snapshot['conditions'].items():
                    self.diagnostics['passing_conditions'][name] = (
                        self.diagnostics['passing_conditions'].get(name, 0) + int(passed))
                if snapshot.get('native_placement') and self.diagnostics['first_native_placement'] is None:
                    self.diagnostics['first_native_placement'] = snapshot
                best = self.diagnostics.get('closest_to_target')
                if best is None or snapshot['target_error'] < best['target_error']:
                    self.diagnostics['closest_to_target'] = snapshot

    def diagnostic_state(self):
        env = self.env
        if self.task == 'pass_blocks':
            p = env.block.get_pose().p
            distance = float(np.linalg.norm(p[:2] - env.south_target_xy))
            table_contact = bool(env.check_actors_contact('block', 'table'))
            generic_contact = self.contact(env.block, env.south_robot)
            physical_contact = self.collaboration.contact(env.block, env.south_robot)
            native = bool(env.south_lift_success and table_contact and distance < 0.05)
            return dict(physics_step=self.collaboration.steps, block_position=p.tolist(),
                        south_target_xy=np.asarray(env.south_target_xy).tolist(),
                        handover_xy=np.asarray(env.handover_xy).tolist(), target_error=distance,
                        flags={name: bool(getattr(env, name)) for name in ('north_lift_success',
                               'north_place_success', 'south_lift_success', 'south_place_success')},
                        generic_south_contact=generic_contact, physical_south_contact=physical_contact,
                        south_grippers=dict(left_open=bool(env.south_robot.is_left_gripper_open()),
                                            right_open=bool(env.south_robot.is_right_gripper_open()),
                                            left_value=float(env.south_robot.get_left_gripper_val()),
                                            right_value=float(env.south_robot.get_right_gripper_val())),
                        native_placement=native, eval_placement=native,
                        conditions=dict(table_contact=table_contact, within_target=distance < 0.05,
                                        released_by_generic_query=not generic_contact,
                                        released_by_physical_query=not physical_contact))
        import sapien
        p = env.tea_box.get_pose()
        body = env.tea_box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        linear = float(np.linalg.norm(body.linear_velocity))
        angular = float(np.linalg.norm(body.angular_velocity))
        conditions = dict(held=bool(env.airborne and any(env.tea_grips['south'].values())),
                          in_interaction_region=bool(np.all(np.abs(np.asarray(p.p)[:2]) < [0.22, 0.12])),
                          stable=bool(getattr(env, "_eval_presentation_stability", {}).get("stable", False)))
        return dict(physics_step=self.collaboration.steps, actual_position=p.p.tolist(),
                    actual_quaternion=p.q.tolist(),
                    linear_speed=linear, angular_speed=angular,
                    target_error=float(np.linalg.norm(np.asarray(p.p)[:2])), conditions=conditions,
                    stable_seconds_required=ReactiveNorthController.PRESENTATION_STABLE_SECONDS,
                    presentation_stability=deepcopy(getattr(env, "_eval_presentation_stability", {})),
                    readiness=all(conditions.values()), native_events=dict(env.events))

    def metrics(self, evaluation_error=None, success=False, north_phase=None, policy_stopped=False):
        if self.collaboration is not None:
            result = self.collaboration.metrics(success, evaluation_error, north_phase, policy_stopped)
            if self.task in ('pass_blocks', 'stamp_box'):
                self.diagnostics['final'] = self.diagnostic_state()
                result['task_diagnostics'] = self.diagnostics
            return result
        if self.interference is not None:
            return self.interference.metrics(evaluation_error)
        return self.timing.metrics() if self.timing is not None else {}

def eval_policy(task_name, TASK_ENV, args, model, st_seed, test_num=100,
                video_size=None, instruction_type=None):
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    # Only these three tasks select live north planning; all others keep replay.
    mode = resolve_north_mode(task_name, args.get("north_control_mode", "fixed"))
    if instruction_type not in ("seen", "unseen"):
        raise ValueError("instruction_type must be 'seen' or 'unseen'")
    if not isinstance(test_num, int) or test_num < 1:
        raise ValueError("test_num must be a positive integer")
    action_steps = args.get("policy_action_steps", args.get("save_freq", 15))
    if isinstance(action_steps, bool) or not isinstance(action_steps, int) or action_steps < 1:
        raise ValueError("policy_action_steps must be a positive integer")

    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0
    now_id = 0
    succ_seed = 0
    suc_test_seed_list = []
    policy_name = args["policy_name"]
    eval_func = eval_function_decorator(policy_name, "eval")
    reset_func = eval_function_decorator(policy_name, "reset_model")
    now_seed = st_seed
    clear_cache_freq = max(1, args.get("clear_cache_freq", 1))
    max_attempts = args.get("max_seed_attempts", max(100, test_num * 100))
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_seed_attempts must be a positive integer")
    attempts = 0
    save_dir = Path(args["eval_save_dir"])
    recorded_seeds = set()
    if args.get("resume_episode_dir"):
        records = [json.loads(line) for line in (save_dir / "episodes.jsonl").read_text().splitlines() if line.strip()]
        completed = [row for row in records if row["status"] in ("success", "failed")]
        recovery = (save_dir / "retry_missing_seeds").exists()
        recorded_seeds = {r["seed"] for r in records}
        if (len(completed) > test_num or len(recorded_seeds) != len(records)
                or any(s < st_seed for s in recorded_seeds)
                or (not recovery and any(r["seed"] != st_seed + i for i, r in enumerate(records)))):
            raise ValueError("Saved episodes do not match the requested count or starting seed")
        succ_seed = now_id = TASK_ENV.test_num = len(completed)
        TASK_ENV.suc = sum(row["status"] == "success" for row in completed)
        suc_test_seed_list = [row["seed"] for row in completed]
        while now_seed in recorded_seeds:
            now_seed += 1
        print(f"Resuming {len(completed)}/{test_num} completed episodes; next seed={now_seed}", flush=True)
    trace_dir = save_dir / "north_expert"
    trace_dir.mkdir(parents=True, exist_ok=True)
    enable_recording(TASK_ENV)

    # Evaluation never writes collection frames. Read the policy interval above
    # before disabling the collection save frequency.
    args = dict(args, eval_mode=True, need_plan=True, save_data=False, save_freq=None)
    for source, target in (("left_robot_file", "south_robot_file"),
                           ("right_robot_file", "north_robot_file"),
                           ("left_embodiment_config", "south_embodiment_config"),
                           ("right_embodiment_config", "north_embodiment_config")):
        if source in args:
            args.setdefault(target, args[source])

    def log_episode(record):
        with (save_dir / "episodes.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    while succ_seed < test_num:
        while now_seed in recorded_seeds:
            now_seed += 1
        if attempts >= max_attempts:
            raise RuntimeError(f"Only {succ_seed}/{test_num} expert seeds succeeded after {attempts} attempts")
        attempts += 1
        render_freq = args["render_freq"]
        args["render_freq"] = 0
        north_trace = None
        expert_error = None

        # Filter seeds with the complete expert run. Independent tasks record
        # north-local commands; other tasks retain the complete physics timeline.
        try:
            _setup(TASK_ENV, args, now_id, now_seed)
            if TASK_ENV.check_success():
                log_episode(dict(seed=now_seed, status="invalid_initial_success", error=None))
                now_seed += 1
                continue
            initial_state = scene_signature(TASK_ENV)
            timestep = float(TASK_ENV.scene.get_timestep())
            start_north_recording(TASK_ENV)
            episode_info = TASK_ENV.play_once()
            if TASK_ENV.plan_success and TASK_ENV.check_success():
                north_trace = finish_north_recording(TASK_ENV, timestep, now_seed)
        except Exception:
            expert_error = traceback.format_exc()
            print(expert_error)
        finally:
            release_env(TASK_ENV)
            args["render_freq"] = render_freq

        if north_trace is None:
            log_episode(dict(seed=now_seed, status="expert_error" if expert_error else "expert_failed",
                             error=expert_error))
            now_seed += 1
            continue
        succ_seed += 1
        suc_test_seed_list.append(now_seed)
        trace_path = trace_dir / f"seed_{now_seed}.npz"
        north_trace.save(trace_path)

        # Original same-seed reset and model evaluation. The policy-facing
        # adapter combines each south action with the saved north commands.
        succ = False
        error = None
        ffmpeg = None
        policy_env = None
        north_controller = None
        instruction = None
        timing_metrics = {}
        try:
            _setup(TASK_ENV, args, now_id, now_seed)
            configure_policy_evaluation(TASK_ENV, args)
            verify_reset(initial_state, scene_signature(TASK_ENV))
            TASK_ENV._eval_task_observer = TaskObserver(TASK_ENV, north_trace, action_steps)
            north_controller = make_north_controller(
                task_name, north_trace, mode, env=TASK_ENV,
                wait_timeout=args.get("north_wait_timeout_seconds", 20.0))
            policy_env = SouthPolicyEnv(TASK_ENV, north_controller, action_steps)
            policy_env.episode_seed = now_seed
            policy_env.eval_save_dir = save_dir
            episode_info_list = [episode_info["info"]]
            results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
            instruction = str(np.random.choice(results[0][instruction_type]))
            TASK_ENV.set_instruction(instruction=instruction)

            if TASK_ENV.eval_video_path is not None:
                frame = policy_env.get_obs()["observation"]["head_camera"]["rgb"]
                height, width = frame.shape[:2]
                ffmpeg = start_eval_video(
                    Path(TASK_ENV.eval_video_path) / f"episode{TASK_ENV.test_num}.mp4", width, height)
                TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

            reset_func(model)
            while policy_env.take_action_cnt < policy_env.step_lim:
                before = policy_env.take_action_cnt
                observation = policy_env.get_obs()
                if ffmpeg is not None:
                    frame = observation["observation"]["head_camera"]["rgb"]
                    ffmpeg.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
                eval_func(policy_env, model, observation)
                if TASK_ENV.eval_success:
                    succ = True
                    break
                if policy_env.gpt_policy_stop_reason is not None:
                    break
                if policy_env.take_action_cnt == before:
                    raise RuntimeError("Policy eval() returned without executing an action")
        except Exception:
            # The expert already accepted this seed: model errors count as failures.
            error = traceback.format_exc()
            print(error)
        finally:
            if ffmpeg is not None:
                try:
                    ffmpeg.stdin.close()
                except (BrokenPipeError, OSError) as exc:
                    succ = False
                    error = (error or "") + f"\nVideo pipe error: {exc}"
                if ffmpeg.wait() != 0:
                    succ = False
                    error = (error or "") + "\nEvaluation video encoding failed"
            policy_steps = policy_env.take_action_cnt if policy_env is not None else 0
            physics_steps = policy_env.physics_step if policy_env is not None else 0
            north_phase = getattr(north_controller, "phase", None)
            observer = getattr(TASK_ENV, "_eval_task_observer", None)
            stop_reason = getattr(policy_env, "gpt_policy_stop_reason", None)
            early_stop = stop_reason is not None and policy_steps < policy_env.step_lim
            if observer is not None:
                timing_metrics = observer.metrics(evaluation_error=error, success=succ, north_phase=north_phase,
                                                  policy_stopped=early_stop)
            if policy_env is not None:
                timing_metrics.update(vars(policy_env).get("agent_metrics", {}))
            if stop_reason is not None:
                timing_metrics["policy_stop_reason"] = stop_reason
                if early_stop and not succ and not error:
                    timing_metrics.setdefault("termination_reason", "policy_stop")
            if getattr(north_controller, "presentation_ready", None) is not None:
                timing_metrics["north_presentation"] = north_controller.presentation_ready
            policy_env = None
            if north_controller is not None:
                north_controller.close()
            north_controller = None
            release_env(TASK_ENV, clear_cache=succ_seed % clear_cache_freq == 0)

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")
        now_id += 1
        TASK_ENV.test_num += 1
        log_episode(dict(seed=now_seed, status="success" if succ else "failed", error=error,
                         instruction=instruction, policy_steps=policy_steps, physics_steps=physics_steps,
                         north_trace=str(trace_path), north_control_mode=mode,
                         policy_action_steps=action_steps, expert_physics_steps=len(north_trace.action),
                         timestep=north_trace.timestep, north_phase=north_phase,
                         north_timeline=north_trace.timeline, north_start_delay_steps=north_trace.start_delay_steps,
                         **timing_metrics))
        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | "
            f"\033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: {TASK_ENV.suc}/{TASK_ENV.test_num} => "
            f"{TASK_ENV.suc / TASK_ENV.test_num:.1%}, current seed: {now_seed}\n")
        now_seed += 1

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        if len(pairs) % 2:
            parser.error("--overrides requires --key value pairs")
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    return config


if __name__ == "__main__":
    usr_args = parse_args_and_config()

    main(usr_args)
