"""Collect reviewed tasks with the proven v2 argument and replay adapters."""

import sys
import gc

sys.path.append("./")

from envs._GLOBAL_CONFIGS import CONFIGS_PATH
from envs.task.base_task import Base_Task
from envs.utils.create_actor import UnStableError
import yaml
import importlib
import json
import os
import time
import subprocess
from argparse import ArgumentParser


_COLLECTION_RENDERER = None


def _release_task_env(env, clear_cache=True):
    """Release an episode while keeping its process-wide Vulkan context alive."""
    global _COLLECTION_RENDERER
    if env is None:
        return
    if _COLLECTION_RENDERER is None:
        _COLLECTION_RENDERER = getattr(env, "renderer", None)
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
            # Cameras, robots and planners can retain the scene even after
            # close_env().  None of them may carry over into the next episode.
            env.__dict__.clear()
            del scene
            gc.collect()
            if clear_cache:
                import sapien
                sapien.render.clear_cache()


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def _collect_main(task_name=None, task_config=None):

    task = class_decorator(task_name)
    config_path = f"./task_config/{task_config}.yml"

    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args.update(_COLLECTION_OVERRIDES)

    args['task_name'] = task_name

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "missing embodiment files"
        return robot_file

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
        raise "number of embodiment config parameters should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    # show config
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

    args["embodiment_name"] = embodiment_name
    args['task_config'] = task_config
    args["save_path"] = os.path.join(args["save_path"], str(args["task_name"]), args["task_config"])
    run(task, args)


def _collect_run(TASK_ENV, args):
    epid, suc_num, fail_num, seed_list = 0, 0, 0, []

    print(f"Task Name: \033[34m{args['task_name']}\033[0m")

    # =========== Collect Seed ===========
    os.makedirs(args["save_path"], exist_ok=True)

    if not args["use_seed"]:
        print("\033[93m" + "[Start Seed and Pre Motion Data Collection]" + "\033[0m")
        args["need_plan"] = True

        if os.path.exists(os.path.join(args["save_path"], "seed.txt")):
            with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
                seed_list = file.read().split()
                if len(seed_list) != 0:
                    seed_list = [int(i) for i in seed_list]
                    suc_num = len(seed_list)
                    epid = max(seed_list) + 1
            print(f"Exist seed file, Start from: {epid} / {suc_num}")

        while suc_num < args["episode_num"]:
            # Recreate the task for every seed.  Reusing one TASK_ENV after
            # close_env() can leave SAPIEN/PhysX actors, planners, or renderer
            # state attached to the next episode and make an otherwise
            # identical initialization fail the stability check.
            TASK_ENV = class_decorator(args["task_name"])
            try:
                print(f"[seed {epid}] 开始进行初始化", flush=True)
                TASK_ENV.setup_demo(now_ep_num=suc_num, seed=epid, **args)
                print(f"[seed {epid}] 初始化完成", flush=True)
                print(f"[seed {epid}] 开始进行规划", flush=True)
                TASK_ENV.play_once()
                print(f"[seed {epid}] 规划完成", flush=True)

                print(f"[seed {epid}] 开始进行成功检验", flush=True)
                success = TASK_ENV.plan_success and TASK_ENV.check_success()
                print(f"[seed {epid}] 成功检验完成", flush=True)
                if success:
                    print(f"simulate data episode {suc_num} success! (seed = {epid})")
                    seed_list.append(epid)
                    TASK_ENV.save_traj_data(suc_num)
                    suc_num += 1
                else:
                    print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                    fail_num += 1

            except UnStableError as e:
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", e)
                print(" -------------")
                fail_num += 1
                time.sleep(0.3)
            except Exception as e:
                # stack_trace = traceback.format_exc()
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", e)
                print(" -------------")
                fail_num += 1
                time.sleep(1)
            finally:
                _release_task_env(TASK_ENV)
                TASK_ENV = None

            epid += 1

            with open(os.path.join(args["save_path"], "seed.txt"), "w") as file:
                for sed in seed_list:
                    file.write("%s " % sed)

        print(f"\nComplete simulation, failed \033[91m{fail_num}\033[0m times / {epid} tries \n")
    else:
        print("\033[93m" + "Use Saved Seeds List".center(30, "-") + "\033[0m")
        with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
            seed_list = file.read().split()
            seed_list = [int(i) for i in seed_list]

    # =========== Collect Data ===========

    if args["collect_data"]:
        print("\033[93m" + "[Start Data Collection]" + "\033[0m")

        args["need_plan"] = False
        args["render_freq"] = 0
        args["save_data"] = True

        clear_cache_freq = args["clear_cache_freq"]

        st_idx = 0

        def exist_hdf5(idx):
            file_path = os.path.join(args["save_path"], 'data', f'episode{idx}.hdf5')
            return os.path.exists(file_path)

        while exist_hdf5(st_idx):
            st_idx += 1

        for episode_idx in range(st_idx, args["episode_num"]):
            print(f"\033[34mTask name: {args['task_name']}\033[0m")

            # The seed-search phase closes its environment.  Recreate the
            # task for recording instead of reusing its scene/robot/planner
            # objects, which can leave stale PhysX state in the next setup.
            TASK_ENV = class_decorator(args["task_name"])
            try:
                TASK_ENV.setup_demo(now_ep_num=episode_idx, seed=seed_list[episode_idx], **args)

                traj_data = TASK_ENV.load_tran_data(episode_idx)
                args["left_joint_path"] = traj_data["left_joint_path"]
                args["right_joint_path"] = traj_data["right_joint_path"]
                TASK_ENV.set_path_lst(args)

                info_file_path = os.path.join(args["save_path"], "scene_info.json")

                if not os.path.exists(info_file_path):
                    with open(info_file_path, "w", encoding="utf-8") as file:
                        json.dump({}, file, ensure_ascii=False)

                with open(info_file_path, "r", encoding="utf-8") as file:
                    info_db = json.load(file)

                info = TASK_ENV.play_once()
                info_db[f"episode_{episode_idx}"] = info

                with open(info_file_path, "w", encoding="utf-8") as file:
                    json.dump(info_db, file, ensure_ascii=False, indent=4)

                # Parallel replay is an export-only mode: replay the complete
                # saved trajectory and write its video without evaluating the
                # task's terminal success predicate.
                final_success = (
                    True
                    if args.get("parallel_replay", False)
                    else TASK_ENV.check_success()
                )
                # Keep failed replays out of the expert video dataset.  Their
                # planning metadata is still available from the simulation phase,
                # but a video is an expert demonstration only after physical
                # contact and lift have both been validated.
                if final_success:
                    TASK_ENV.merge_pkl_to_hdf5_video()
                TASK_ENV.remove_data_cache()
                assert final_success, "Collect Error"
            finally:
                _release_task_env(TASK_ENV, clear_cache=((episode_idx + 1) % clear_cache_freq == 0))
                TASK_ENV = None

        subprocess.run(
            [sys.executable, "description/utils/generate_episode_instructions.py",
             args['task_name'], args['task_config'], str(args['language_num']),
             "--save-path", os.path.dirname(os.path.dirname(args['save_path']))],
            check=True,
        )




_FORCE_PARALLEL_REPLAY = False
_COLLECTION_OVERRIDES = {}


def _normalize_args(args):
    """Add base_task-compatible aliases without removing existing keys."""
    aliases = {
        "left_robot_file": "south_robot_file",
        "right_robot_file": "north_robot_file",
        "left_embodiment_config": "south_embodiment_config",
        "right_embodiment_config": "north_embodiment_config",
        "left_joint_path": "south_joint_path",
        "right_joint_path": "north_joint_path",
    }
    for source, target in aliases.items():
        if source in args and target not in args:
            args[target] = args[source]
    return args


_original_run = _collect_run


def _class_decorator(task_name):
    """Resolve every task from the shared envs.task namespace."""
    import importlib

    module = importlib.import_module(f"envs.task.{task_name}")
    return getattr(module, task_name)()


def run(task, args):
    global class_decorator
    global _FORCE_PARALLEL_REPLAY
    args = _normalize_args(args)
    _FORCE_PARALLEL_REPLAY = bool(
        args.get("parallel_replay", _FORCE_PARALLEL_REPLAY)
    )
    args["parallel_replay"] = _FORCE_PARALLEL_REPLAY
    if not _FORCE_PARALLEL_REPLAY:
        return _original_run(task, args)

    def play_once(self):
        parallel_paths = getattr(self, "_parallel_replay_paths", None)
        if (not getattr(self, "need_plan", True)
                and parallel_paths is not None
                and hasattr(self, "replay_parallel_paths")):
            self.replay_parallel_paths(
                parallel_paths["south"], parallel_paths["north"],
                save_freq=getattr(self, "save_freq", -1),
            )
            return self.info
        paths = getattr(self, "_async_replay_paths", None)
        if (not getattr(self, "need_plan", True)
                and paths is not None
                and hasattr(self, "replay_asynchronous_paths")):
            delay = int(getattr(self, "_async_north_delay_steps", 0))
            self.replay_asynchronous_paths(
                paths["south"], paths["north"],
                south_arm=self.south_arm,
                north_arm=self.north_arm,
                north_delay_steps=delay,
                save_freq=getattr(self, "save_freq", -1),
            )
            return self.info
        return self._collection_original_play_once(self)

    replay_classes = {}

    def decorated(task_name):
        instance = _class_decorator(task_name)
        original_class = type(instance)
        if original_class not in replay_classes:
            replay_classes[original_class] = type(
                original_class.__name__ + "CollectionReplay", (original_class,),
                {"play_once": play_once,
                 "_collection_original_play_once": staticmethod(original_class.play_once)},
            )
        # A class-level override does not bind a method back onto the instance
        # and therefore introduces no environment -> bound method -> environment cycle.
        instance.__class__ = replay_classes[original_class]
        return instance

    class_decorator = decorated
    try:
        return _original_run(task, args)
    finally:
        class_decorator = _class_decorator


def _set_path_lst(self, args):
    # During replay the original collector fills left/right_joint_path.
    args = dict(args)
    _normalize_args(args)
    return Base_Task._original_set_path_lst(self, args)


def _load_tran_data(self, idx):
    data = Base_Task._original_load_tran_data(self, idx)
    # base_task.py persists trajectories under south_robot/north_robot,
    # while collect_data.py expects the historical left/right names.
    if "left_joint_path" not in data and "south_robot" in data:
        data["left_joint_path"] = data["south_robot"]
    if "right_joint_path" not in data and "north_robot" in data:
        data["right_joint_path"] = data["north_robot"]
    if (
        _FORCE_PARALLEL_REPLAY
        and "south_action_path" in data
        and "north_action_path" in data
    ):
        if isinstance(data["south_action_path"], dict):
            self._parallel_replay_paths = {
                "south": data["south_action_path"],
                "north": data["north_action_path"],
            }
        else:
            self._async_replay_paths = {
                "south": data["south_action_path"],
                "north": data["north_action_path"],
            }
            self._async_north_delay_steps = int(
                round(float(getattr(self, "north_start_delay_seconds", 0.5)) * 250.0)
            )
    return data


# Keep the v2 trajectory adapters local to this process; Base_Task source is unchanged.
if not hasattr(Base_Task, "_original_set_path_lst"):
    Base_Task._original_set_path_lst = Base_Task.set_path_lst
    Base_Task.set_path_lst = _set_path_lst
if not hasattr(Base_Task, "_original_load_tran_data"):
    Base_Task._original_load_tran_data = Base_Task.load_tran_data
    Base_Task.load_tran_data = _load_tran_data
class_decorator = _class_decorator


def main(task_name, task_config, parallel_replay=None, episodes=None, save_path=None,
         render_device=None):
    """Run collection with optional parallel trajectory replay."""
    global _FORCE_PARALLEL_REPLAY, _COLLECTION_OVERRIDES
    _FORCE_PARALLEL_REPLAY = bool(parallel_replay)
    _COLLECTION_OVERRIDES = {}
    if parallel_replay is not None:
        _COLLECTION_OVERRIDES['parallel_replay'] = bool(parallel_replay)
    if episodes is not None:
        if episodes < 1:
            raise ValueError("episodes must be positive")
        _COLLECTION_OVERRIDES['episode_num'] = episodes
    if save_path is not None:
        _COLLECTION_OVERRIDES['save_path'] = save_path
    if render_device is not None:
        # SAPIEN 3's compatibility renderer ignores its constructor arguments.
        # Bind the scene's RenderSystem explicitly alongside CUDA_VISIBLE_DEVICES.
        import sapien
        from sapien.wrapper.scene import Scene

        def create_scene(engine, config=None):
            if config is not None:
                sapien.physx.set_scene_config(config)
            return Scene([sapien.physx.PhysxCpuSystem(),
                          sapien.render.RenderSystem(render_device)])

        sapien.Engine.create_scene = create_scene
    _collect_main(task_name=task_name, task_config=task_config)


if __name__ == "__main__":
    # Curobo initializes CUDA inside planner worker processes.  The default
    # Linux ``fork`` method cannot reinitialize CUDA after the parent has
    # imported/initialized torch.
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    parser.add_argument("--episodes", type=int, help="Override episode_num for this run.")
    parser.add_argument("--save-path", help="Override the dataset root directory.")
    parser.add_argument("--render-device", help="Explicit SAPIEN render device, e.g. cuda:0.")
    replay_group = parser.add_mutually_exclusive_group()
    replay_group.add_argument(
        "--parallel-replay",
        action="store_true",
        default=None,
        help="Replay saved south/north action paths on one synchronized timeline.",
    )
    replay_group.add_argument("--no-parallel-replay", dest="parallel_replay", action="store_false",
                              help="Disable parallel replay, overriding the configuration.")
    parsed = parser.parse_args()
    main(
        task_name=parsed.task_name,
        task_config=parsed.task_config,
        parallel_replay=parsed.parallel_replay,
        episodes=parsed.episodes,
        save_path=parsed.save_path,
        render_device=parsed.render_device,
    )
