import sys
import os
import subprocess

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
import importlib.util
import argparse
import pdb
import ast

from generate_episode_instructions import *


import sys
import os
import subprocess
import socket
import json
import threading
import time
import random
import traceback
import yaml
from datetime import datetime
import importlib
import argparse
from pathlib import Path
from collections import deque

import numpy as np
import json
from typing import Any

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)

import numpy as np
import json
from typing import Any
import base64

class NumpyEncoder(json.JSONEncoder):
    """Enhanced json encoder for numpy types with array reconstruction info"""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            if obj.dtype == np.float32:
                dtype = 'float32'
            elif obj.dtype == np.float64:
                dtype = 'float64'
            elif obj.dtype == np.int32:
                dtype = 'int32'
            elif obj.dtype == np.int64:
                dtype = 'int64'
            else:
                dtype = str(obj.dtype)
            
            return {
                '__numpy_array__': True,
                'data': base64.b64encode(obj.tobytes()).decode('ascii'),
                'dtype': dtype,
                'shape': obj.shape
            }
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

def numpy_to_json(data: Any) -> str:
    """Convert numpy-containing data to JSON string with reconstruction info"""
    return json.dumps(data, cls=NumpyEncoder)

def json_to_numpy(json_str: str) -> Any:
    """Convert JSON string back to Python objects with numpy arrays"""
    def object_hook(dct):
        if '__numpy_array__' in dct:
            data = base64.b64decode(dct['data'])
            return np.frombuffer(data, dtype=dct['dtype']).reshape(dct['shape'])
        return dct
    
    return json.loads(json_str, object_hook=object_hook)

def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.task.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name, conda_env=None):
    # Load the RPC adapter directly, without importing the policy package's
    # __init__ (which can require libraries only installed in the model env).
    adapter_path = Path(parent_directory).parent / "policy" / policy_name / "deploy_policy_double_env.py"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Remote policy adapter is missing: {adapter_path}")
    spec = importlib.util.spec_from_file_location(f"_dribench_remote_{policy_name}", adapter_path)
    policy_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy_model)
    return getattr(policy_model, model_name)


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

class ModelClient:
    def __init__(self, host='localhost', port=9999, timeout=30):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock = None
        self._connect()

    def _connect(self):
        attempts = 0
        max_attempts = 1000
        retry_delay = 5
        
        while attempts < max_attempts:
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(self.timeout)
                self.sock.connect((self.host, self.port))
                print(f"🔗 Connected to model server at {self.host}:{self.port}")
                return
            except Exception as e:
                attempts += 1
                if self.sock:
                    self.sock.close()
                if attempts < max_attempts:
                    print(f"⚠️ Connection attempt {attempts} failed: {str(e)}")
                    print(f"🔄 Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    raise ConnectionError(
                        f"Failed to connect to server after {max_attempts} attempts: {str(e)}"
                    )

    def _send_recv(self, data):
        """Send request and receive response with numpy array support"""
        try:
            # Serialize with numpy support
            json_data = numpy_to_json(data).encode('utf-8')
            
            # Send data length and data
            self.sock.sendall(len(json_data).to_bytes(4, 'big'))
            self.sock.sendall(json_data)
            
            # Receive and deserialize response
            response = self._recv_response()
            return response
            
        except Exception as e:
            self.close()
            raise ConnectionError(f"Communication error: {str(e)}")

    def _recv_response(self):
        """Receive response with numpy array reconstruction"""
        size = int.from_bytes(self._recv_exact(4), 'big')
        return json_to_numpy(self._recv_exact(size).decode('utf-8'))

    def _recv_exact(self, size):
        chunks = []
        while size:
            chunk = self.sock.recv(min(size, 65536))
            if not chunk:
                raise ConnectionError("Connection closed during a response")
            chunks.append(chunk)
            size -= len(chunk)
        return b''.join(chunks)

    def call(self, func_name=None, obs=None):
        response = self._send_recv({"cmd": func_name, "obs": obs})
        if "error" in response:
            raise RuntimeError(response.get("traceback") or response["error"])
        return response['res']

    def close(self):
        """Close the connection"""
        if self.sock:
            try:
                self.sock.close()
            except:
                pass
            finally:
                self.sock = None
                print("🔌 Connection closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    # checkpoint_num = usr_args['checkpoint_num']
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    port = usr_args["port"]
    save_dir = None
    video_save_dir = None
    video_size = None

    policy_conda_env = usr_args.get("policy_conda_env", None)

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

    save_dir = Path(usr_args["resume_episode_dir"]) if usr_args.get("resume_episode_dir") else Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{current_time}")
    save_dir.mkdir(parents=True, exist_ok=True)
    args["eval_save_dir"] = str(save_dir)
    if usr_args.get("resume_episode_dir"):
        args["resume_episode_dir"] = str(save_dir)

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

    # model = get_model(usr_args)
    model = ModelClient(port=port, timeout=float(usr_args.get("rpc_timeout", 30)))
    try:
        st_seed, suc_num = eval_policy(task_name,
                                       TASK_ENV,
                                       args,
                                       model,
                                       st_seed,
                                       test_num=test_num,
                                       video_size=video_size,
                                       instruction_type=instruction_type,
                                       policy_conda_env=policy_conda_env)
    finally:
        model.close()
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


def eval_policy(task_name, TASK_ENV, args, model, st_seed, test_num=100,
                video_size=None, instruction_type=None, policy_conda_env=None):
    from script.eval_policy import (
        SOUTH_FIRST_TASKS, NorthTrace, TaskObserver, SouthPolicyEnv,
        enable_recording, release_env, scene_signature, verify_reset,
        make_north_controller, resolve_north_mode, _setup, start_north_recording, finish_north_recording,
        configure_policy_evaluation, start_eval_video,
    )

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
    eval_func = eval_function_decorator(policy_name, "eval", conda_env=policy_conda_env)
    now_seed = st_seed
    clear_cache_freq = max(1, args.get("clear_cache_freq", 1))
    max_attempts = args.get("max_seed_attempts", max(100, test_num * 100))
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_seed_attempts must be a positive integer")
    attempts = 0
    save_dir = Path(args["eval_save_dir"])
    # Explicit resume retains finished episodes; the interrupted seed restarts.
    if args.get("resume_episode_dir"):
        records_path = save_dir / "episodes.jsonl"
        records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
        completed = [row for row in records if row["status"] in ("success", "failed")]
        if len(completed) > test_num:
            raise ValueError("Saved episode count exceeds requested total")
        succ_seed = now_id = TASK_ENV.test_num = len(completed)
        TASK_ENV.suc = sum(row["status"] == "success" for row in completed)
        suc_test_seed_list = [row["seed"] for row in completed]
        now_seed = max((row["seed"] for row in records), default=st_seed-1) + 1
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
        policy_stop_reason = None
        try:
            _setup(TASK_ENV, args, now_id, now_seed)
            configure_policy_evaluation(TASK_ENV, args)
            verify_reset(initial_state, scene_signature(TASK_ENV))
            TASK_ENV._eval_task_observer = TaskObserver(TASK_ENV, north_trace, action_steps)
            north_controller = make_north_controller(
                task_name, north_trace, mode, env=TASK_ENV,
                wait_timeout=args.get("north_wait_timeout_seconds", 20.0))
            policy_env = SouthPolicyEnv(TASK_ENV, north_controller, action_steps)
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

            model.call(func_name="reset_model")
            while policy_env.take_action_cnt < policy_env.step_lim:
                before = policy_env.take_action_cnt
                observation = policy_env.get_obs()
                if ffmpeg is not None:
                    frame = observation["observation"]["head_camera"]["rgb"]
                    ffmpeg.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
                eval_func(policy_env, model, observation)
                policy_stop_reason = getattr(policy_env, "gpt_policy_stop_reason", None)
                if policy_stop_reason:
                    print(f"GPT policy stopped episode: {policy_stop_reason}", flush=True)
                    break
                if TASK_ENV.eval_success:
                    succ = True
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
            if observer is not None:
                timing_metrics = observer.metrics(evaluation_error=error, success=succ, north_phase=north_phase)
            if hasattr(TASK_ENV, "agentic_short_actions"):
                timing_metrics["agentic_short_actions"] = int(TASK_ENV.agentic_short_actions)
                timing_metrics["agentic_reference_actions"] = int(TASK_ENV.agentic_reference_actions)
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
                         gpt_policy_stop_reason=policy_stop_reason,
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
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--policy_conda_env", type=str)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config['port'] = args.port
    if args.policy_conda_env is not None:
        config['policy_conda_env'] = args.policy_conda_env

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
