import os
import re
import sapien.core as sapien
from sapien.render import clear_cache as sapien_clear_cache
from sapien.utils.viewer import Viewer
import numpy as np
import gymnasium as gym
import pdb
import toppra as ta
import json
import transforms3d as t3d
from collections import OrderedDict
import torch, random

from ..utils import *
import math
from ..robot.south_robot import SouthRobot
from ..robot.north_robot import NorthRobot
from ..camera import Camera

from copy import deepcopy
import subprocess
from pathlib import Path
import trimesh
import imageio
import glob


from .._GLOBAL_CONFIGS import *

from typing import Optional, Literal

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(os.path.dirname(current_file_path))


class Base_Task(gym.Env):
    # Keep the opposing robots aligned with the shortened tabletop.  The
    # original 0.70 m width used +/-0.65 m robot roots; reducing the width by
    # 0.20 m moves each robot inward by 0.10 m.
    TABLE_LENGTH, TABLE_WIDTH, ROBOT_Y = 1.40, 0.50, 0.55
    SCENE_HEIGHT_BIAS = 0.03
    ROBOT_HEAD_PITCH_DEG = 50.0
    ROBOT_HEAD_HEIGHT_OFFSET = 0.25

    def __init__(self):
        pass

    # =========================================================== Init Task Env ===========================================================
    def _init_task_env_(self, table_xy_bias=[0, 0], table_height_bias=0, **kwags):
        """
        Initialization TODO
        - `self.FRAME_IDX`: The index of the file saved for the current scene.
        - `self.fcitx5-configtool`: Left gripper pose (close <=0, open >=0.4).
        - `self.ep_num`: Episode ID.
        - `self.task_name`: Task name.
        - `self.save_dir`: Save path.`
        - `self.left_original_pose`: Left arm original pose.
        - `self.right_original_pose`: Right arm original pose.
        - `self.left_arm_joint_id`: [6,14,18,22,26,30].
        - `self.right_arm_joint_id`: [7,15,19,23,27,31].
        - `self.render_fre`: Render frequency.
        """
        super().__init__()
        ta.setup_logging("CRITICAL")  # hide logging
        np.random.seed(kwags.get("seed", 0))
        torch.manual_seed(kwags.get("seed", 0))
        # random.seed(kwags.get('seed', 0))

        self.FRAME_IDX = 0
        self.task_name = kwags.get("task_name")
        self.save_dir = kwags.get("save_path", "data")
        self.ep_num = kwags.get("now_ep_num", 0)
        self.render_freq = kwags.get("render_freq", 10)
        self.data_type = kwags.get("data_type") or {}
        self.video_cameras = kwags.get("video_cameras") or {
            "south_head": "south_head_camera",
            "south_fl_wrist": "south_fl_wrist_camera",
            "south_fr_wrist": "south_fr_wrist_camera",
            "north_head": "north_head_camera",
            "north_fl_wrist": "north_fl_wrist_camera",
            "north_fr_wrist": "north_fr_wrist_camera",
        }
        self.robot_data_cameras = kwags.get("robot_data_cameras")
        self.save_data = kwags.get("save_data", False)
        self.dual_arm = kwags.get("dual_arm", True)
        self.eval_mode = kwags.get("eval_mode", False)

        self.need_topp = True  # TODO

        # Random
        random_setting = kwags.get("domain_randomization")
        self.random_background = random_setting.get("random_background", False)
        self.cluttered_table = random_setting.get("cluttered_table", False)
        self.clean_background_rate = random_setting.get("clean_background_rate", 1)
        self.random_head_camera_dis = random_setting.get("random_head_camera_dis", 0)
        self.random_table_height = random_setting.get("random_table_height", 0)
        self.random_light = random_setting.get("random_light", False)
        self.crazy_random_light_rate = random_setting.get("crazy_random_light_rate", 0)
        self.crazy_random_light = (0 if not self.random_light else np.random.rand() < self.crazy_random_light_rate)
        self.random_embodiment = random_setting.get("random_embodiment", False)  # TODO

        self.file_path = []
        self.plan_success = True
        self.step_lim = None
        self.fix_gripper = False
        self.setup_scene(**kwags)

        self.left_js = None
        self.right_js = None
        self.raw_head_pcl = None
        self.real_head_pcl = None
        self.real_head_pcl_color = None

        self.now_obs = {}
        self.take_action_cnt = 0
        self.eval_video_path = kwags.get("eval_video_save_dir", None)

        self.save_freq = kwags.get("save_freq")
        self.world_pcd = None

        self.size_dict = list()
        self.cluttered_objs = list()
        self.prohibited_area = list()  # [x_min, y_min, x_max, y_max]
        self.record_cluttered_objects = list()  # record cluttered objects info

        self.eval_success = False
        self.table_z_bias = (
            np.random.uniform(low=-self.random_table_height, high=0)
            + table_height_bias
            + self.SCENE_HEIGHT_BIAS
        )
        self.need_plan = kwags.get("need_plan", True)
        self.north_start_delay_seconds = float(
            kwags.get("north_start_delay_seconds", 0.0)
        )
        self.south_joint_path = kwags.get("south_joint_path", [])
        self.north_joint_path = kwags.get("north_joint_path", [])
        self.south_action_path = kwags.get("south_action_path", [])
        self.north_action_path = kwags.get("north_action_path", [])
        self.south_cnt = 0
        self.north_cnt = 0

        self.instruction = None  # for Eval

        self.create_table_and_wall(table_xy_bias=table_xy_bias, table_height=0.74)
        self.load_robot(**kwags)
        self.load_camera(**kwags)
        self.south_robot.move_to_homestate()
        self.north_robot.move_to_homestate()

        # Grippers are part of the robot's initial state, not a task action.
        # Set their drive targets immediately after the homestate is loaded so
        # every task starts with both physical grippers open before actors are
        # spawned or any approach trajectory is planned.
        render_freq = self.render_freq
        self.render_freq = 0
        for robot in (self.south_robot, self.north_robot):
            robot.set_gripper(1.0, "left", immediate=True)
            robot.set_gripper(1.0, "right", immediate=True)
        self.render_freq = render_freq

        # Capture the actual homestate once.  Saved dual-arm trajectories use
        # this for arms that are idle before their first action; replay itself
        # only consumes the saved arrays and never re-initializes an arm.
        self._trajectory_initial_state = {
            "south": self._read_parallel_state(self.south_robot),
            "north": self._read_parallel_state(self.north_robot),
        }

        # Let the robot drives settle before dynamic task actors are created.
        # Otherwise the opening fingers can collide with a newly spawned
        # object during the long stability warm-up and rotate it.
        for _ in range(200):
            self._step_simulation()

        self.south_robot.set_origin_endpose()
        self.north_robot.set_origin_endpose()
        self.south_original_pose = self.south_robot.left_entity.get_root_pose()
        self.north_original_pose = self.north_robot.left_entity.get_root_pose()
        self.load_actors()

        if self.cluttered_table:
            self.get_cluttered_table()

        is_stable, unstable_list = self.check_stable()
        if not is_stable:
            raise UnStableError(
                f'Objects is unstable in seed({kwags.get("seed", 0)}), unstable objects: {", ".join(unstable_list)}')

        if self.eval_mode:
            with open(os.path.join(CONFIGS_PATH, "_eval_step_limit.yml"), "r") as f:
                try:
                    data = yaml.safe_load(f)
                    self.step_lim = data[self.task_name]
                except:
                    print(f"{self.task_name} not in step limit file, set to 1000")
                    self.step_lim = 1000

        # info
        self.info = dict()
        self.info["cluttered_table_info"] = self.record_cluttered_objects
        self.info["texture_info"] = {
            "wall_texture": self.wall_texture,
            "table_texture": self.table_texture,
        }
        self.info["info"] = {}

        self.stage_success_tag = False

    def check_stable(self):
        actors_list, actors_pose_list = [], []
        for actor in self.scene.get_all_actors():
            actors_list.append(actor)

        def get_sim(p1, p2):
            return np.abs(cal_quat_dis(p1.q, p2.q) * 180)

        is_stable, unstable_list = True, []

        def check(times):
            nonlocal self, is_stable, actors_list, actors_pose_list
            for _ in range(times):
                self._step_simulation()
                for idx, actor in enumerate(actors_list):
                    actors_pose_list[idx].append(actor.get_pose())

            for idx, actor in enumerate(actors_list):
                final_pose = actors_pose_list[idx][-1]
                for pose in actors_pose_list[idx][-200:]:
                    if get_sim(final_pose, pose) > 3.0:
                        is_stable = False
                        unstable_list.append(actor.get_name())
                        break

        is_stable = True
        for _ in range(2000):
            self._step_simulation()
        for idx, actor in enumerate(actors_list):
            actors_pose_list.append([actor.get_pose()])
        check(500)
        return is_stable, unstable_list

    def play_once(self):
        pass

    def _step_simulation(self):
        """Advance physics and observe task events for demos, replay and policies."""
        self.scene.step()
        if getattr(self, "_eval_cache_contacts", False):
            self.__dict__.pop("_eval_step_contacts", None)
        self._after_simulation_step()

    def get_step_contacts(self):
        """Share the current physics-step contact snapshot during policy eval."""
        if not getattr(self, "_eval_cache_contacts", False):
            return self.scene.get_contacts()
        if "_eval_step_contacts" not in self.__dict__:
            self._eval_step_contacts = self.scene.get_contacts()
        return self._eval_step_contacts

    def _after_simulation_step(self):
        """Optional task-specific contact/state observer (also runs during setup)."""
        pass

    def check_success(self):
        pass

    def setup_scene(self, **kwargs):
        """
        Set the scene
            - Set up the basic scene: light source, viewer.
        """
        self.engine = sapien.Engine()
        # declare sapien renderer
        from sapien.render import set_global_config

        set_global_config(max_num_materials=50000, max_num_textures=50000)
        self.renderer = sapien.SapienRenderer()
        # give renderer to sapien sim
        self.engine.set_renderer(self.renderer)

        camera_shader = kwargs.get("camera_shader", "rt")
        sapien.render.set_camera_shader_dir(camera_shader)
        if camera_shader == "rt":
            sapien.render.set_ray_tracing_samples_per_pixel(
                int(kwargs.get("ray_tracing_samples", 32))
            )
            sapien.render.set_ray_tracing_path_depth(
                int(kwargs.get("ray_tracing_path_depth", 8))
            )
            sapien.render.set_ray_tracing_denoiser("oidn")

        # declare sapien scene
        scene_config = sapien.SceneConfig()
        render_device = os.environ.get("DRIBENCH_RENDER_DEVICE")
        if render_device:
            from sapien.wrapper.scene import Scene
            sapien.physx.set_scene_config(scene_config)
            self.scene = Scene([sapien.physx.PhysxCpuSystem(),
                                sapien.render.RenderSystem(render_device)])
        else:
            self.scene = self.engine.create_scene(scene_config)
        # set simulation timestep
        self.scene.set_timestep(kwargs.get("timestep", 1 / 250))
        # add ground to scene
        self.scene.add_ground(kwargs.get("ground_height", 0))
        # set default physical material
        self.scene.default_physical_material = self.scene.create_physical_material(
            kwargs.get("static_friction", 0.5),
            kwargs.get("dynamic_friction", 0.5),
            kwargs.get("restitution", 0),
        )
        # give some white ambient light of moderate intensity
        self.scene.set_ambient_light(kwargs.get("ambient_light", [0.5, 0.5, 0.5]))
        # default enable shadow unless specified otherwise
        shadow = kwargs.get("shadow", True)
        # default spotlight angle and intensity
        direction_lights = kwargs.get("direction_lights", [[[0, 0.5, -1], [0.5, 0.5, 0.5]]])
        self.direction_light_lst = []
        for direction_light in direction_lights:
            if self.random_light:
                direction_light[1] = [
                    np.random.rand(),
                    np.random.rand(),
                    np.random.rand(),
                ]
            self.direction_light_lst.append(
                self.scene.add_directional_light(direction_light[0], direction_light[1], shadow=shadow))
        # default point lights position and intensity
        point_lights = kwargs.get("point_lights", [[[1, 0, 1.8], [1, 1, 1]], [[-1, 0, 1.8], [1, 1, 1]]])
        self.point_light_lst = []
        for point_light in point_lights:
            if self.random_light:
                point_light[1] = [np.random.rand(), np.random.rand(), np.random.rand()]
            self.point_light_lst.append(self.scene.add_point_light(point_light[0], point_light[1], shadow=shadow))

        # initialize viewer with camera position and orientation
        if self.render_freq:
            self.viewer = Viewer(self.renderer)
            self.viewer.set_scene(self.scene)
            self.viewer.set_camera_xyz(
                x=kwargs.get("camera_xyz_x", 0.4),
                y=kwargs.get("camera_xyz_y", 0.22),
                z=kwargs.get("camera_xyz_z", 1.5),
            )
            self.viewer.set_camera_rpy(
                r=kwargs.get("camera_rpy_r", 0),
                p=kwargs.get("camera_rpy_p", -0.8),
                y=kwargs.get("camera_rpy_y", 2.45),
            )

    def create_table_and_wall(self, table_xy_bias=[0, 0], table_height=0.74):
        self.table_xy_bias = table_xy_bias
        wall_texture, table_texture = None, None
        table_height += self.table_z_bias

        if self.random_background:
            texture_type = "seen" if not self.eval_mode else "unseen"
            directory_path = f"./assets/background_texture/{texture_type}"
            file_count = len(
                [name for name in os.listdir(directory_path) if os.path.isfile(os.path.join(directory_path, name))])

            # wall_texture, table_texture = random.randint(0, file_count - 1), random.randint(0, file_count - 1)
            wall_texture, table_texture = np.random.randint(0, file_count), np.random.randint(0, file_count)

            self.wall_texture, self.table_texture = (
                f"{texture_type}/{wall_texture}",
                f"{texture_type}/{table_texture}",
            )
            if np.random.rand() <= self.clean_background_rate:
                self.wall_texture = None
            if np.random.rand() <= self.clean_background_rate:
                self.table_texture = None
        else:
            self.wall_texture, self.table_texture = None, None

        self.wall = create_box(
            self.scene,
            sapien.Pose(p=[0, 2.5, 1.5]),
            half_size=[3, 0.05, 1.5],
            color=(0.42, 0.48, 0.56),
            name="wall",
            texture_id=self.wall_texture,
            is_static=True,
        )

        self.table = create_table(
            self.scene,
            sapien.Pose(p=[table_xy_bias[0], table_xy_bias[1], table_height]),
            length=1.4,
            width=self.TABLE_WIDTH,
            height=table_height,
            thickness=0.05,
            is_static=True,
            texture_id=self.table_texture,
        )

    def get_cluttered_table(self, cluttered_numbers=10, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741]):
        self.record_cluttered_objects = []  # record cluttered objects

        xlim[0] += self.table_xy_bias[0]
        xlim[1] += self.table_xy_bias[0]
        ylim[0] += self.table_xy_bias[1]
        ylim[1] += self.table_xy_bias[1]

        if np.random.rand() < self.clean_background_rate:
            return

        task_objects_list = []
        for entity in self.scene.get_all_actors():
            actor_name = entity.get_name()
            if actor_name == "":
                continue
            if actor_name in ["table", "wall", "ground"]:
                continue
            task_objects_list.append(actor_name)
        self.obj_names, self.cluttered_item_info = get_available_cluttered_objects(task_objects_list)

        success_count = 0
        max_try = 50
        trys = 0

        while success_count < cluttered_numbers and trys < max_try:
            obj = np.random.randint(len(self.obj_names))
            obj_name = self.obj_names[obj]
            obj_idx = np.random.randint(len(self.cluttered_item_info[obj_name]["ids"]))
            obj_idx = self.cluttered_item_info[obj_name]["ids"][obj_idx]
            obj_radius = self.cluttered_item_info[obj_name]["params"][obj_idx]["radius"]
            obj_offset = self.cluttered_item_info[obj_name]["params"][obj_idx]["z_offset"]
            obj_maxz = self.cluttered_item_info[obj_name]["params"][obj_idx]["z_max"]

            success, self.cluttered_obj = rand_create_cluttered_actor(
                self.scene,
                xlim=xlim,
                ylim=ylim,
                zlim=np.array(zlim) + self.table_z_bias,
                modelname=obj_name,
                modelid=obj_idx,
                modeltype=self.cluttered_item_info[obj_name]["type"],
                rotate_rand=True,
                rotate_lim=[0, 0, math.pi],
                size_dict=self.size_dict,
                obj_radius=obj_radius,
                z_offset=obj_offset,
                z_max=obj_maxz,
                prohibited_area=self.prohibited_area,
            )
            if not success or self.cluttered_obj is None:
                trys += 1
                continue
            self.cluttered_obj.set_name(f"{obj_name}")
            self.cluttered_objs.append(self.cluttered_obj)
            pose = self.cluttered_obj.get_pose().p.tolist()
            pose.append(obj_radius)
            self.size_dict.append(pose)
            success_count += 1
            self.record_cluttered_objects.append({"object_type": obj_name, "object_index": obj_idx})

        if success_count < cluttered_numbers:
            print(f"Warning: Only {success_count} cluttered objects are placed on the table.")

        self.size_dict = None
        self.cluttered_objs = []

    def load_robot(self, **kwags):
        """
        Load the two physical robots used by ``Base_Task2``.

        Historically this method constructed one ``Robot`` with
        ``dual_arm_embodied=True``.  In that mode ``Robot`` intentionally
        aliases ``left_entity`` and ``right_entity`` to the same SAPIEN
        articulation, which is correct for a single dual-arm platform but
        wrong for the opposing south/north setup.  This base class keeps the
        two physical robot instances separate; each side's ``config.yml``
        supplies its own parameters, while URDF/SRDF/Curobo paths can reuse
        the shared ``assets/embodiments/aloha-agilex`` resources.  Task
        implementations should access ``self.south_robot`` and
        ``self.north_robot`` directly.
        """
        if not hasattr(self, "south_robot"):
            south_file = kwags.get("south_robot_file")
            north_file = kwags.get("north_robot_file", south_file)
            south_cfg = kwags.get("south_embodiment_config")
            north_cfg = kwags.get("north_embodiment_config", south_cfg)
            if south_file is None or south_cfg is None:
                raise ValueError(
                    "Base_Task requires south_robot_file and "
                    "south_embodiment_config"
                )

            # Each adapter loads one independent dual-arm articulation at its
            # side's pose.  Their public left arm is used as the physical
            # side representation below; the adapter's right arm remains
            # available for direct users of south_robot/north_robot.
            self.south_robot = SouthRobot(
                self.scene, self.need_topp,
                robot_file=south_file,
                embodiment_config=south_cfg,
                robot_y=float(south_cfg.get("robot_pose", [[0.0, -self.ROBOT_Y]])[0][1]),
                **{k: v for k, v in kwags.items()
                   if k not in {"south_robot_file", "north_robot_file",
                                "south_embodiment_config", "north_embodiment_config",
                                "dual_arm_embodied", "embodiment_dis", "robot_y"}},
            )
            self.north_robot = NorthRobot(
                self.scene, self.need_topp,
                robot_file=north_file,
                embodiment_config=north_cfg,
                robot_y=float(north_cfg.get("robot_pose", [[0.0, self.ROBOT_Y]])[0][1]),
                **{k: v for k, v in kwags.items()
                   if k not in {"south_robot_file", "north_robot_file",
                                "south_embodiment_config", "north_embodiment_config",
                                "dual_arm_embodied", "embodiment_dis", "robot_y"}},
            )
            # Curobo planners are created lazily by Robot.left/right_plan_*.
            # Stability checks and unused arms therefore do not initialize
            # CUDA planners.
            self.south_robot.init_joints()
            self.north_robot.init_joints()
        else:
            # Base_Task2 currently initializes robots once per environment;
            # this branch keeps reset/reload callers working as before.
            self.south_robot.reset(self.scene, self.need_topp, **kwags)
            self.north_robot.reset(self.scene, self.need_topp, **kwags)

        for entity in (self.south_robot.left_entity, self.north_robot.left_entity):
            for link in entity.get_links():
                link: sapien.physx.PhysxArticulationLinkComponent = link
                link.set_mass(1)

    def load_camera(self, **kwags):
        """
        Add cameras and set camera parameters
            - Including four cameras: left, right, front, head.
        """

        self.cameras = Camera(
            bias=self.table_z_bias,
            random_head_camera_dis=self.random_head_camera_dis,
            **kwags,
        )
        self.cameras.load_camera(self.scene)
        self._step_simulation()  # run a physical step
        self.scene.update_render()  # sync pose from SAPIEN to renderer

    # =========================================================== Sapien ===========================================================

    def _update_render(self, force=False):
        """
        Update rendering to refresh the camera's RGBD information
        (rendering must be updated even when disabled, otherwise data cannot be collected).
        """
        if (getattr(self, "_eval_defer_render", False) and not force
                and not self.crazy_random_light and not self.render_freq):
            return
        if self.crazy_random_light:
            for renderColor in self.point_light_lst:
                renderColor.set_color([np.random.rand(), np.random.rand(), np.random.rand()])
            for renderColor in self.direction_light_lst:
                renderColor.set_color([np.random.rand(), np.random.rand(), np.random.rand()])
            now_ambient_light = self.scene.ambient_light
            now_ambient_light = np.clip(np.array(now_ambient_light) + np.random.rand(3) * 0.2 - 0.1, 0, 1)
            self.scene.set_ambient_light(now_ambient_light)
        # Keep all six cameras attached to the two physical robots.
        if hasattr(self, "south_robot") and hasattr(self, "north_robot"):
            camera_by_name = dict(zip(self.cameras.static_camera_name,
                                      self.cameras.static_camera_list))
            attachments = {
                "south_head_camera": (self.south_robot.left_entity, "camera_link2"),
                "south_fl_wrist_camera": (self.south_robot.left_entity, "left_camera"),
                "south_fr_wrist_camera": (self.south_robot.left_entity, "right_camera"),
                "north_head_camera": (self.north_robot.left_entity, "camera_link2"),
                "north_fl_wrist_camera": (self.north_robot.left_entity, "left_camera"),
                "north_fr_wrist_camera": (self.north_robot.left_entity, "right_camera"),
            }
            for name, (robot, link_name) in attachments.items():
                camera = camera_by_name.get(name)
                if camera is None:
                    continue
                link = robot.find_link_by_name(link_name)
                if link is None:
                    continue
                pose = link.get_pose()
                if link_name == "camera_link2":
                    position = np.asarray(pose.p).copy()
                    position[2] += self.ROBOT_HEAD_HEIGHT_OFFSET
                    pose = sapien.Pose(position, pose.q)
                    pose = pose * sapien.Pose(q=t3d.euler.euler2quat(
                        0.0, np.deg2rad(self.ROBOT_HEAD_PITCH_DEG), 0.0))
                camera.entity.set_pose(pose)
            # Wrist cameras are maintained explicitly for all four physical arms.
            self.cameras.update_wrist_camera(
                south_fl_wrist_camera=self.south_robot.left_camera.get_pose(),
                south_fr_wrist_camera=self.south_robot.right_camera.get_pose(),
                north_fl_wrist_camera=self.north_robot.left_camera.get_pose(),
                north_fr_wrist_camera=self.north_robot.right_camera.get_pose(),
            )
        self.scene.update_render()

    # =========================================================== Basic APIs ===========================================================

    def get_obs(self):
        self._update_render(force=True)
        names = getattr(self, "_eval_camera_names", None)
        self.cameras.update_picture(names=names)
        pkl_dic = {
            "observation": {},
            "pointcloud": [],
            "joint_action": {},
            "joint_state": {},
            "endpose": {},
        }

        pkl_dic["observation"] = self.cameras.get_config(names=names)
        # rgb
        if self.data_type.get("rgb", False):
            rgb = self.cameras.get_rgb(names=names)
            for camera_name in rgb.keys():
                pkl_dic["observation"][camera_name].update(rgb[camera_name])

        if self.data_type.get("third_view", False) and names is None:
            third_view_rgb = self.cameras.get_observer_rgb()
            pkl_dic["third_view_rgb"] = third_view_rgb
        # mesh_segmentation
        if self.data_type.get("mesh_segmentation", False):
            mesh_segmentation = self.cameras.get_segmentation(level="mesh")
            for camera_name in mesh_segmentation.keys():
                pkl_dic["observation"][camera_name].update(mesh_segmentation[camera_name])
        # actor_segmentation
        if self.data_type.get("actor_segmentation", False):
            actor_segmentation = self.cameras.get_segmentation(level="actor")
            for camera_name in actor_segmentation.keys():
                pkl_dic["observation"][camera_name].update(actor_segmentation[camera_name])
        # depth
        if self.data_type.get("depth", False):
            depth = self.cameras.get_depth()
            for camera_name in depth.keys():
                pkl_dic["observation"][camera_name].update(depth[camera_name])
        # endpose
        if self.data_type.get("endpose", False):
            pkl_dic["endpose"] = {
                "south_robot": {
                    "fl_endpose": self.south_robot.get_left_ee_pose(),
                    "fr_endpose": self.south_robot.get_right_ee_pose(),
                    "fl_gripper": self.south_robot.get_left_gripper_val(),
                    "fr_gripper": self.south_robot.get_right_gripper_val(),
                },
                "north_robot": {
                    "fl_endpose": self.north_robot.get_left_ee_pose(),
                    "fr_endpose": self.north_robot.get_right_ee_pose(),
                    "fl_gripper": self.north_robot.get_left_gripper_val(),
                    "fr_gripper": self.north_robot.get_right_gripper_val(),
                },
            }
        # qpos
        if self.data_type.get("qpos", False):

            south = self.south_robot.get_left_arm_jointState() + self.south_robot.get_right_arm_jointState()
            north = self.north_robot.get_left_arm_jointState() + self.north_robot.get_right_arm_jointState()
            pkl_dic["joint_action"] = {
                "south_robot": {"fl_arm": south[:6], "fl_gripper": south[6],
                                "fr_arm": south[7:13], "fr_gripper": south[13]},
                "north_robot": {"fl_arm": north[:6], "fl_gripper": north[6],
                                "fr_arm": north[7:13], "fr_gripper": north[13]},
                "vector": np.asarray(south + north),
            }
        # Optional actual simulated joint feedback. DRIBench's joint_action stores
        # drive targets; keeping this separately makes target-vs-state explicit.
        if self.data_type.get("joint_state", False):
            south = self.south_robot.get_left_arm_real_jointState() + self.south_robot.get_right_arm_real_jointState()
            north = self.north_robot.get_left_arm_real_jointState() + self.north_robot.get_right_arm_real_jointState()
            pkl_dic["joint_state"] = {
                "south_robot": {"fl_arm": south[:6], "fl_gripper": south[6],
                                "fr_arm": south[7:13], "fr_gripper": south[13]},
                "north_robot": {"fl_arm": north[:6], "fl_gripper": north[6],
                                "fr_arm": north[7:13], "fr_gripper": north[13]},
                "vector": np.asarray(south + north),
            }
        # pointcloud
        if self.data_type.get("pointcloud", False):
            pkl_dic["pointcloud"] = self.cameras.get_pcd(self.data_type.get("conbine", False))

        self.now_obs = deepcopy(pkl_dic)
        return pkl_dic

    def save_camera_rgb(self, save_path, camera_name='south_head_camera'):
        self._update_render(force=True)
        self.cameras.update_picture()
        rgb = self.cameras.get_rgb()
        save_img(save_path, rgb[camera_name]['rgb'])

    def _take_picture(self):  # save data
        if not self.save_data:
            return

        print("saving: episode = ", self.ep_num, " index = ", self.FRAME_IDX, end="\r")

        if self.FRAME_IDX == 0:
            self.folder_path = {"cache": f"{self.save_dir}/.cache/episode{self.ep_num}/"}

            for directory in self.folder_path.values():  # remove previous data
                if os.path.exists(directory):
                    file_list = os.listdir(directory)
                    for file in file_list:
                        os.remove(directory + file)

        pkl_dic = self.get_obs()
        save_pkl(self.folder_path["cache"] + f"{self.FRAME_IDX}.pkl", pkl_dic)  # use cache
        self.FRAME_IDX += 1

    def save_traj_data(self, idx):
        file_path = os.path.join(self.save_dir, "_traj_data", f"episode{idx}.pkl")
        initial = getattr(self, "_trajectory_initial_state", {})
        south_path = self._build_parallel_path(
            getattr(self, "south_action_path", []), initial.get("south")
        )
        north_path = self._build_parallel_path(
            getattr(self, "north_action_path", []), initial.get("north")
        )
        total_steps = max(south_path["num_steps"], north_path["num_steps"])
        traj_data = {
            "trajectory_num_steps": {
                "south": int(south_path["num_steps"]),
                "north": int(north_path["num_steps"]),
            },
            "south_robot": deepcopy(getattr(self, "south_joint_path", [])),
            "north_robot": deepcopy(getattr(self, "north_joint_path", [])),
            "south_action_path": self._pad_parallel_path(south_path, total_steps),
            "north_action_path": self._pad_parallel_path(north_path, total_steps),
        }
        save_pkl(file_path, traj_data)

    @staticmethod
    def _pad_parallel_path(path, total_steps):
        """Pad a dual-arm path by holding its final command state."""
        current_steps = int(path["num_steps"])
        if current_steps == total_steps:
            return path
        if current_steps == 0:
            arm_defaults = np.zeros((total_steps, 6), dtype=np.float64)
            grip_defaults = np.full(total_steps, 0.045, dtype=np.float64)
            return {
                "left_arm": arm_defaults.copy(), "right_arm": arm_defaults.copy(),
                "left_velocity": np.zeros_like(arm_defaults),
                "right_velocity": np.zeros_like(arm_defaults),
                "left_gripper": grip_defaults.copy(), "right_gripper": grip_defaults.copy(),
                "num_steps": total_steps,
            }
        padded = {}
        for key, values in path.items():
            if key == "num_steps":
                continue
            values = np.asarray(values)
            last = values[-1:]
            padded[key] = np.concatenate(
                [values, np.repeat(last, total_steps - current_steps, axis=0)], axis=0
            )
        padded["num_steps"] = total_steps
        return padded

    @staticmethod
    def _read_parallel_state(robot):
        return {
            "left_arm": np.asarray(robot.get_left_arm_jointState()[:6], dtype=np.float64),
            "right_arm": np.asarray(robot.get_right_arm_jointState()[:6], dtype=np.float64),
            "left_gripper": float(robot.get_left_gripper_val()),
            "right_gripper": float(robot.get_right_gripper_val()),
        }

    @staticmethod
    def _build_parallel_path(action_path, initial_state=None):
        """Expand tagged action segments into synchronized dual-arm arrays."""
        left_arm, right_arm = [], []
        left_velocity, right_velocity = [], []
        left_gripper, right_gripper = [], []
        initial_state = initial_state or {}
        current_left = np.asarray(initial_state.get("left_arm", np.zeros(6)), dtype=np.float64).copy()
        current_right = np.asarray(initial_state.get("right_arm", np.zeros(6)), dtype=np.float64).copy()
        current_left_velocity = np.zeros(6, dtype=np.float64)
        current_right_velocity = np.zeros(6, dtype=np.float64)
        current_left_gripper = float(initial_state.get("left_gripper", 0.045))
        current_right_gripper = float(initial_state.get("right_gripper", 0.045))

        for segment in action_path or []:
            if segment.get("type") == "dual_arm":
                left_result = segment.get("left", {})
                right_result = segment.get("right", {})
                left_positions = np.asarray(left_result.get("position", []), dtype=np.float64)
                right_positions = np.asarray(right_result.get("position", []), dtype=np.float64)
                left_velocities = np.asarray(left_result.get("velocity", []), dtype=np.float64)
                right_velocities = np.asarray(right_result.get("velocity", []), dtype=np.float64)
                for index in range(max(len(left_positions), len(right_positions))):
                    if index < len(left_positions):
                        current_left = left_positions[index].copy()
                        current_left_velocity = (left_velocities[index].copy()
                                                 if index < len(left_velocities) else np.zeros(6))
                    if index < len(right_positions):
                        current_right = right_positions[index].copy()
                        current_right_velocity = (right_velocities[index].copy()
                                                  if index < len(right_velocities) else np.zeros(6))
                    left_arm.append(current_left.copy()); right_arm.append(current_right.copy())
                    left_velocity.append(current_left_velocity.copy()); right_velocity.append(current_right_velocity.copy())
                    left_gripper.append(current_left_gripper); right_gripper.append(current_right_gripper)
                continue
            arm = segment.get("arm_tag", "left")
            if segment.get("type") == "arm":
                positions = np.asarray(segment.get("position", []), dtype=np.float64)
                velocities = np.asarray(segment.get("velocity", []), dtype=np.float64)
                for index, position in enumerate(positions):
                    velocity = velocities[index] if index < len(velocities) else np.zeros(6)
                    if arm == "right":
                        current_right = np.asarray(position, dtype=np.float64).copy()
                        current_right_velocity = np.asarray(velocity, dtype=np.float64).copy()
                    else:
                        current_left = np.asarray(position, dtype=np.float64).copy()
                        current_left_velocity = np.asarray(velocity, dtype=np.float64).copy()
                    left_arm.append(current_left.copy()); right_arm.append(current_right.copy())
                    left_velocity.append(current_left_velocity.copy())
                    right_velocity.append(current_right_velocity.copy())
                    left_gripper.append(current_left_gripper); right_gripper.append(current_right_gripper)
            elif segment.get("type") == "gripper":
                values = np.asarray(segment.get("result", []), dtype=np.float64)
                for value in values:
                    if arm == "right": current_right_gripper = float(value)
                    else: current_left_gripper = float(value)
                    left_arm.append(current_left.copy()); right_arm.append(current_right.copy())
                    left_velocity.append(current_left_velocity.copy())
                    right_velocity.append(current_right_velocity.copy())
                    left_gripper.append(current_left_gripper); right_gripper.append(current_right_gripper)
        return {
            "left_arm": np.asarray(left_arm, dtype=np.float64),
            "right_arm": np.asarray(right_arm, dtype=np.float64),
            "left_velocity": np.asarray(left_velocity, dtype=np.float64),
            "right_velocity": np.asarray(right_velocity, dtype=np.float64),
            "left_gripper": np.asarray(left_gripper, dtype=np.float64),
            "right_gripper": np.asarray(right_gripper, dtype=np.float64),
            "num_steps": len(left_arm),
        }

    def load_tran_data(self, idx):
        assert self.save_dir is not None, "self.save_dir is None"
        file_path = os.path.join(self.save_dir, "_traj_data", f"episode{idx}.pkl")
        with open(file_path, "rb") as f:
            traj_data = pickle.load(f)
        return traj_data

    def replay_asynchronous_paths(self, south_path, north_path,
                                  south_arm="left", north_arm="left",
                                  north_delay_steps=0, save_freq=-1):
        """Replay saved south/north paths on one shared, offset timeline.

        ``south_path`` and ``north_path`` are the saved lists of planner
        results.  No planning is performed and ``move``/``play_once`` are not
        called.  At each global tick both robots' available commands are set
        first, followed by exactly one ``scene.step()``.  ``north_delay_steps``
        shifts the north local path relative to the south path.
        """
        if south_arm not in ("left", "right") or north_arm not in ("left", "right"):
            raise ValueError("south_arm and north_arm must be 'left' or 'right'")

        def flatten(path):
            commands = []
            for result in list(path or []):
                if not isinstance(result, dict):
                    raise ValueError("saved trajectory contains an invalid segment")
                segment_type = result.get("type")
                if segment_type == "gripper" or "result" in result:
                    values = result.get("result")
                    num_step = int(result.get("num_step", 0))
                    if values is None or num_step <= 0 or len(values) < num_step:
                        raise ValueError("saved gripper trajectory is invalid")
                    commands.extend(("gripper", values[i], None)
                                    for i in range(num_step))
                elif segment_type == "arm" or "position" in result:
                    if result.get("status") != "Success":
                        raise ValueError("saved arm trajectory contains a failed segment")
                    if len(result.get("position", [])) != len(result.get("velocity", [])):
                        raise ValueError("saved arm trajectory position/velocity length mismatch")
                    commands.extend(("arm", result["position"][i], result["velocity"][i])
                                    for i in range(len(result["position"])))
                else:
                    raise ValueError("saved trajectory segment has unknown type")
            return commands

        south_commands = flatten(south_path)
        north_commands = flatten(north_path)
        delay = max(0, int(north_delay_steps))
        total_steps = max(len(south_commands), delay + len(north_commands))
        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        if effective_save_freq is not None:
            self._take_picture()

        for global_step in range(total_steps):
            if global_step < len(south_commands):
                kind, value, velocity = south_commands[global_step]
                if kind == "arm":
                    self.south_robot.set_arm_joints(value, velocity, south_arm)
                else:
                    self.south_robot.set_gripper(value, south_arm)
            north_step = global_step - delay
            if 0 <= north_step < len(north_commands):
                kind, value, velocity = north_commands[north_step]
                if kind == "arm":
                    self.north_robot.set_arm_joints(value, velocity, north_arm)
                else:
                    self.north_robot.set_gripper(value, north_arm)
            self._step_simulation()
            if (effective_save_freq is not None and effective_save_freq > 0
                    and global_step % effective_save_freq == 0):
                self._update_render()
                self._take_picture()
        if effective_save_freq is not None:
            self._take_picture()

    def replay_parallel_paths(self, south_path, north_path, save_freq=-1):
        """Replay dual-arm trajectories with a random 0--0.5 s north delay."""
        paths = {"south": south_path, "north": north_path}
        required = ("left_arm", "right_arm", "left_velocity", "right_velocity",
                    "left_gripper", "right_gripper")
        for side, path in paths.items():
            missing = [key for key in required if key not in path]
            if missing:
                raise ValueError(f"{side} parallel trajectory missing keys: {missing}")
        south_steps = int(south_path.get("num_steps", len(south_path["left_arm"])))
        north_steps = int(north_path.get("num_steps", len(north_path["left_arm"])))
        north_delay_seconds = float(np.random.uniform(0.0, 0.5))
        delay = int(round(north_delay_seconds * 250.0))
        total_steps = max(south_steps, delay + north_steps)
        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        if effective_save_freq is not None:
            self._take_picture()
        for step in range(total_steps):
            for side, robot in (("south", self.south_robot), ("north", self.north_robot)):
                path = paths[side]
                local_step = step if side == "south" else step - delay
                if local_step < 0:
                    local_step = 0
                    active = False
                else:
                    active = local_step < (south_steps if side == "south" else north_steps)
                    local_step = min(local_step, (south_steps if side == "south" else north_steps) - 1)
                for arm_name, arm_tag in (("left_arm", "left"), ("right_arm", "right")):
                    values = path.get(arm_name, [])
                    if len(values):
                        velocity = path.get(arm_name.replace("_arm", "_velocity"), [])
                        robot.set_arm_joints(
                            values[local_step],
                            velocity[local_step] if active and local_step < len(velocity) else np.zeros(6),
                            arm_tag,
                        )
                for grip_name, arm_tag in (("left_gripper", "left"), ("right_gripper", "right")):
                    values = path.get(grip_name, [])
                    if len(values):
                        robot.set_gripper(float(values[local_step]), arm_tag)
            self._step_simulation()
            if effective_save_freq is not None and effective_save_freq > 0 and step % effective_save_freq == 0:
                self._update_render(); self._take_picture()
        if effective_save_freq is not None:
            self._take_picture()
    def merge_pkl_to_hdf5_video(self):
        if not self.save_data:
            return
        cache_path = self.folder_path["cache"]
        target_file_path = f"{self.save_dir}/data/episode{self.ep_num}.hdf5"
        target_video_path = f"{self.save_dir}/video/episode{self.ep_num}.mp4"
        # print('Merging pkl to hdf5: ', cache_path, ' -> ', target_file_path)

        os.makedirs(f"{self.save_dir}/data", exist_ok=True)
        os.makedirs(f"{self.save_dir}/video", exist_ok=True)
        process_folder_to_hdf5_video(
            cache_path,
            target_file_path,
            target_video_path,
            video_cameras=self.video_cameras,
            robot_data_cameras=self.robot_data_cameras,
        )

    def remove_data_cache(self):
        folder_path = self.folder_path["cache"]
        GREEN = "\033[92m"
        RED = "\033[91m"
        RESET = "\033[0m"
        try:
            shutil.rmtree(folder_path)
            print(f"{GREEN}Folder {folder_path} deleted successfully.{RESET}")
        except OSError as e:
            print(f"{RED}Error: {folder_path} is not empty or does not exist.{RESET}")

    def set_instruction(self, instruction=None):
        self.instruction = instruction

    def get_instruction(self, instruction=None):
        return self.instruction

    def set_path_lst(self, args):
        self.need_plan = args.get("need_plan", True)
        self.south_joint_path = args.get("south_joint_path", [])
        self.north_joint_path = args.get("north_joint_path", [])
        self.south_action_path = args.get("south_action_path", [])
        self.north_action_path = args.get("north_action_path", [])
        self.south_cnt = 0
        self.north_cnt = 0

    def move_Asynchronous(self, action, robot=None, save_freq=-1):
        """Plan one Action without applying controls or stepping the scene."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        empty = {"left_arm": None, "left_gripper": None,
                 "right_arm": None, "right_gripper": None}
        if not self.plan_success:
            return empty
        if not hasattr(action, "action") or action.arm_tag not in ("left", "right"):
            raise ValueError("action must be a valid Action")
        if action.action == "move":
            result = (self.left_move_to_pose if action.arm_tag == "left"
                      else self.right_move_to_pose)(
                pose=action.target_pose,
                constraint_pose=action.args.get("constraint_pose"),
                use_point_cloud=action.args.get("use_point_cloud", False),
                use_attach=action.args.get("use_attach", False),
                save_freq=save_freq, robot=robot)
            empty[f"{action.arm_tag}_arm"] = result
            return empty
        if action.action in ("open", "close", "gripper"):
            kwargs = ({"left_pos": action.target_gripper_pos}
                      if action.arm_tag == "left" else
                      {"right_pos": action.target_gripper_pos})
            result = self.set_gripper(set_tag=action.arm_tag, robot=robot, **kwargs)
            empty[f"{action.arm_tag}_gripper"] = result
            return empty
        raise ValueError(f"unsupported action type: {action.action!r}")

    def _set_eval_video_ffmpeg(self, ffmpeg):
        self.eval_video_ffmpeg = ffmpeg

    def close_env(self, clear_cache=False):
        if clear_cache:
            # for actor in self.scene.get_all_actors():
            #     self.scene.remove_actor(actor)
            sapien_clear_cache()
        self.close()

    def _del_eval_video_ffmpeg(self):
        if self.eval_video_ffmpeg:
            self.eval_video_ffmpeg.stdin.close()
            self.eval_video_ffmpeg.wait()
            del self.eval_video_ffmpeg

    def _robot_delay(self, robot, delay_time, save_freq=None):
        """Advance the simulation while one robot holds its gripper state."""
        render_freq = self.render_freq
        self.render_freq = 0
        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        save_enabled = effective_save_freq is not None and effective_save_freq > 0
        if save_enabled:
            self._take_picture()

        left_pos = robot.get_left_gripper_val()
        right_pos = robot.get_right_gripper_val()

        try:
            for step_idx in range(delay_time):
                robot.set_gripper(left_pos, "left")
                robot.set_gripper(right_pos, "right")

                self._step_simulation()

                if save_enabled and step_idx % effective_save_freq == 0:
                    self._update_render()
                    self._take_picture()
        finally:
            self.render_freq = render_freq

        if save_enabled:
            self._take_picture()

    def set_gripper(self, set_tag="together", left_pos=None, right_pos=None, robot=None):
        """Plan gripper motion for one explicitly selected robot.

        ``robot`` must be either ``self.south_robot`` or ``self.north_robot``.
        The returned trajectory is executed by the caller.
        """
        alpha = 0.5
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if set_tag not in ("left", "right", "together"):
            raise ValueError("set_tag must be 'left', 'right', or 'together'")

        left_result, right_result = None, None

        if set_tag == "left" or set_tag == "together":
            left_result = robot.left_plan_grippers(robot.get_left_gripper_val(), left_pos)
            left_gripper_res = left_result["result"]
            num_step = left_result["num_step"]
            left_result["result"] = np.pad(
                left_result["result"],
                (0, int(alpha * num_step)),
                mode="constant",
                constant_values=left_gripper_res[-1],
            )  # append
            left_result["num_step"] += int(alpha * num_step)
            if set_tag == "left":
                return left_result

        if set_tag == "right" or set_tag == "together":
            right_result = robot.right_plan_grippers(robot.get_right_gripper_val(), right_pos)
            right_gripper_res = right_result["result"]
            num_step = right_result["num_step"]
            right_result["result"] = np.pad(
                right_result["result"],
                (0, int(alpha * num_step)),
                mode="constant",
                constant_values=right_gripper_res[-1],
            )  # append
            right_result["num_step"] += int(alpha * num_step)
            if set_tag == "right":
                return right_result

        return left_result, right_result

    def add_prohibit_area(
        self,
        actor: Actor | sapien.Entity | sapien.Pose | list | np.ndarray,
        padding=0.01,
    ):

        if (isinstance(actor, sapien.Pose) or isinstance(actor, list) or isinstance(actor, np.ndarray)):
            actor_pose = transforms._toPose(actor)
            actor_data = {}
        else:
            actor_pose = actor.get_pose()
            if isinstance(actor, Actor):
                actor_data = actor.config
            else:
                actor_data = {}

        scale: float = actor_data.get("scale", 1)
        origin_bounding_size = (np.array(actor_data.get("extents", [0.1, 0.1, 0.1])) * scale / 2)
        origin_bounding_pts = (np.array([
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ]) * origin_bounding_size)

        actor_matrix = actor_pose.to_transformation_matrix()
        trans_bounding_pts = actor_matrix[:3, :3] @ origin_bounding_pts.T + actor_matrix[:3, 3].reshape(3, 1)
        x_min = np.min(trans_bounding_pts[0]) - padding
        x_max = np.max(trans_bounding_pts[0]) + padding
        y_min = np.min(trans_bounding_pts[1]) - padding
        y_max = np.max(trans_bounding_pts[1]) + padding
        # add_robot_visual_box(self, [x_min, y_min, actor_matrix[3, 3]])
        # add_robot_visual_box(self, [x_max, y_max, actor_matrix[3, 3]])
        self.prohibited_area.append([x_min, y_min, x_max, y_max])

    # =========================================================== Our APIS ===========================================================

    def _execute_gripper_pair(self, robot, left_result, right_result, save_freq=-1):
        """Execute two gripper trajectories on one explicitly selected robot."""
        n = max(left_result["num_step"], right_result["num_step"])
        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        if effective_save_freq is not None:
            self._take_picture()
        for step_idx in range(n):
            robot.set_gripper(
                left_result["result"][min(step_idx, left_result["num_step"] - 1)],
                "left",
            )
            robot.set_gripper(
                right_result["result"][min(step_idx, right_result["num_step"] - 1)],
                "right",
            )
            self._step_simulation()
            if (effective_save_freq is not None and effective_save_freq > 0
                    and step_idx % effective_save_freq == 0):
                self._update_render()
                self._take_picture()
        if effective_save_freq is not None:
            self._take_picture()

    def together_close_gripper(self, save_freq=-1, left_pos=0, right_pos=0, robot=None):
        """Plan and execute simultaneous closing of one robot's two grippers."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        left_result, right_result = self.set_gripper(
            set_tag="together", left_pos=left_pos, right_pos=right_pos, robot=robot
        )
        self._execute_gripper_pair(robot, left_result, right_result, save_freq)

    def together_open_gripper(self, save_freq=-1, left_pos=1, right_pos=1, robot=None):
        """Plan and execute simultaneous opening of one robot's two grippers."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        left_result, right_result = self.set_gripper(
            set_tag="together", left_pos=left_pos, right_pos=right_pos, robot=robot
        )
        self._execute_gripper_pair(robot, left_result, right_result, save_freq)

    def left_move_to_pose(
        self,
        pose,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        save_freq=-1,
        robot=None,
        execute=True,
    ):
        """
        Interpolative planning with screw motion.
        Will not avoid collision and will fail if the path contains collision.
        """
        if not self.plan_success:
            return
        if pose is None:
            self.plan_success = False
            return
        if type(pose) == sapien.Pose:
            pose = pose.p.tolist() + pose.q.tolist()

        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        path = self.south_joint_path if robot is self.south_robot else self.north_joint_path
        if self.need_plan:
            left_result = robot.left_plan_path(pose, constraint_pose=constraint_pose,
                                               use_point_cloud=use_point_cloud,
                                               use_attach=use_attach)
            path.append(deepcopy(left_result))
            action_path = self.south_action_path if robot is self.south_robot else self.north_action_path
            action_path.append({"type": "arm", "arm_tag": "left", **deepcopy(left_result)})
        else:
            index = self.south_cnt if robot is self.south_robot else self.north_cnt
            left_result = deepcopy(path[index])
            if robot is self.south_robot:
                self.south_cnt += 1
            else:
                self.north_cnt += 1

        if left_result["status"] != "Success":
            self.plan_success = False
            return

        return left_result

    def right_move_to_pose(
        self,
        pose,
        constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        save_freq=-1,
        robot=None,
    ):
        """
        Interpolative planning with screw motion.
        Will not avoid collision and will fail if the path contains collision.
        """
        if not self.plan_success:
            return
        if pose is None:
            self.plan_success = False
            return
        if type(pose) == sapien.Pose:
            pose = pose.p.tolist() + pose.q.tolist()

        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        path = self.south_joint_path if robot is self.south_robot else self.north_joint_path
        if self.need_plan:
            right_result = robot.right_plan_path(pose, constraint_pose=constraint_pose,
                                                 use_point_cloud=use_point_cloud,
                                                 use_attach=use_attach)
            path.append(deepcopy(right_result))
            action_path = self.south_action_path if robot is self.south_robot else self.north_action_path
            action_path.append({"type": "arm", "arm_tag": "right", **deepcopy(right_result)})
        else:
            index = self.south_cnt if robot is self.south_robot else self.north_cnt
            right_result = deepcopy(path[index])
            if robot is self.south_robot:
                self.south_cnt += 1
            else:
                self.north_cnt += 1

        if right_result["status"] != "Success":
            self.plan_success = False
            return

        return right_result

    def together_move_to_pose(
        self,
        left_target_pose,
        right_target_pose,
        left_constraint_pose=None,
        right_constraint_pose=None,
        use_point_cloud=False,
        use_attach=False,
        save_freq=-1,
        robot=None,
        execute=True,
    ):
        """Plan and execute both arms of one selected robot simultaneously."""
        if not self.plan_success:
            return
        if left_target_pose is None or right_target_pose is None:
            self.plan_success = False
            return
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")

        if isinstance(left_target_pose, sapien.Pose):
            left_target_pose = left_target_pose.p.tolist() + left_target_pose.q.tolist()
        if isinstance(right_target_pose, sapien.Pose):
            right_target_pose = right_target_pose.p.tolist() + right_target_pose.q.tolist()

        path = self.south_joint_path if robot is self.south_robot else self.north_joint_path
        if self.need_plan:
            left_result = robot.left_plan_path(
                left_target_pose, constraint_pose=left_constraint_pose,
                use_point_cloud=use_point_cloud, use_attach=use_attach,
            )
            right_result = robot.right_plan_path(
                right_target_pose, constraint_pose=right_constraint_pose,
                use_point_cloud=use_point_cloud, use_attach=use_attach,
            )
            path.extend([deepcopy(left_result), deepcopy(right_result)])
            action_path = self.south_action_path if robot is self.south_robot else self.north_action_path
            action_path.append({
                "type": "dual_arm",
                "left": deepcopy(left_result),
                "right": deepcopy(right_result),
            })
        else:
            index = self.south_cnt if robot is self.south_robot else self.north_cnt
            if index + 1 >= len(path):
                raise IndexError("insufficient saved joint paths for together_move_to_pose")
            left_result = deepcopy(path[index])
            right_result = deepcopy(path[index + 1])
            if robot is self.south_robot:
                self.south_cnt += 2
            else:
                self.north_cnt += 2

        left_success = left_result.get("status") == "Success"
        right_success = right_result.get("status") == "Success"
        if not left_success or not right_success:
            self.plan_success = False
            return

        if not execute:
            return {"left_arm": left_result, "left_gripper": None,
                    "right_arm": right_result, "right_gripper": None}

        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        if effective_save_freq is not None:
            self._take_picture()

        left_pos = left_result["position"]
        right_pos = right_result["position"]
        left_vel = left_result["velocity"]
        right_vel = right_result["velocity"]
        total_steps = max(len(left_pos), len(right_pos))
        for step_idx in range(total_steps):
            if step_idx < len(left_pos):
                robot.set_arm_joints(left_pos[step_idx], left_vel[step_idx], "left")
            if step_idx < len(right_pos):
                robot.set_arm_joints(right_pos[step_idx], right_vel[step_idx], "right")
            self._step_simulation()

            if self.render_freq and step_idx % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if (effective_save_freq is not None and effective_save_freq > 0
                    and step_idx % effective_save_freq == 0):
                self._update_render()
                self._take_picture()

        if effective_save_freq is not None:
            self._take_picture()

    def move(self, actions_by_arm1, actions_by_arm2=None, save_freq=-1, robot=None):
        """Dispatch and execute actions for one selected south/north robot."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if not self.plan_success:
            return False

        actions = [actions_by_arm1, actions_by_arm2]

        for group in actions:
            if group is None:
                continue
            if not isinstance(group, tuple) or len(group) != 3:
                raise ValueError("action group must be (robot, arm_tag, action_list)")
            if group[0] is not robot:
                raise ValueError("action group's robot does not match move() robot")

        def get_actions(arm_tag):
            for group in actions:
                if group is None:
                    continue
                if group[1] == arm_tag:
                    return list(group[2] or [])
            return []

        left_actions = get_actions("left")
        right_actions = get_actions("right")
        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        max_len = max(len(left_actions), len(right_actions))
        left_actions += [None] * (max_len - len(left_actions))
        right_actions += [None] * (max_len - len(right_actions))

        for left, right in zip(left_actions, right_actions):
            if left is not None and left.arm_tag != "left":
                raise ValueError("left action must use arm_tag='left'")
            if right is not None and right.arm_tag != "right":
                raise ValueError("right action must use arm_tag='right'")

            if (left is not None and left.action == "move"
                    and right is not None and right.action == "move"):
                self.together_move_to_pose(
                    left_target_pose=left.target_pose,
                    right_target_pose=right.target_pose,
                    left_constraint_pose=left.args.get("constraint_pose"),
                    right_constraint_pose=right.args.get("constraint_pose"),
                    use_point_cloud=left.args.get("use_point_cloud", False),
                    use_attach=left.args.get("use_attach", False),
                    save_freq=save_freq,
                    robot=robot,
                )
                if not self.plan_success:
                    return False
                continue

            control_seq = {"left_arm": None, "left_gripper": None,
                           "right_arm": None, "right_gripper": None}
            if left is not None:
                if left.action == "move":
                    control_seq["left_arm"] = self.left_move_to_pose(
                        pose=left.target_pose,
                        constraint_pose=left.args.get("constraint_pose"),
                        use_point_cloud=left.args.get("use_point_cloud", False),
                        use_attach=left.args.get("use_attach", False),
                        robot=robot,
                    )
                else:
                    control_seq["left_gripper"] = self.set_gripper(
                        set_tag="left", left_pos=left.target_gripper_pos, robot=robot)
                    if self.need_plan:
                        action_path = self.south_action_path if robot is self.south_robot else self.north_action_path
                        action_path.append({"type": "gripper", "arm_tag": "left", **deepcopy(control_seq["left_gripper"])})
            if right is not None:
                if right.action == "move":
                    control_seq["right_arm"] = self.right_move_to_pose(
                        pose=right.target_pose,
                        constraint_pose=right.args.get("constraint_pose"),
                        use_point_cloud=right.args.get("use_point_cloud", False),
                        use_attach=right.args.get("use_attach", False),
                        robot=robot,
                    )
                else:
                    control_seq["right_gripper"] = self.set_gripper(
                        set_tag="right", right_pos=right.target_gripper_pos, robot=robot)
                    if self.need_plan:
                        action_path = self.south_action_path if robot is self.south_robot else self.north_action_path
                        action_path.append({"type": "gripper", "arm_tag": "right", **deepcopy(control_seq["right_gripper"])})
            if not self.plan_success:
                return False

            left_arm, right_arm = control_seq["left_arm"], control_seq["right_arm"]
            left_grip, right_grip = control_seq["left_gripper"], control_seq["right_gripper"]
            lengths = [len(x["position"]) for x in (left_arm, right_arm) if x is not None]
            lengths += [x["num_step"] for x in (left_grip, right_grip) if x is not None]
            total_steps = max(lengths or [0])
            if effective_save_freq is not None:
                self._take_picture()
            for step_idx in range(total_steps):
                if left_arm is not None and step_idx < len(left_arm["position"]):
                    robot.set_arm_joints(left_arm["position"][step_idx], left_arm["velocity"][step_idx], "left")
                if right_arm is not None and step_idx < len(right_arm["position"]):
                    robot.set_arm_joints(right_arm["position"][step_idx], right_arm["velocity"][step_idx], "right")
                if left_grip is not None and step_idx < left_grip["num_step"]:
                    robot.set_gripper(left_grip["result"][step_idx], "left")
                if right_grip is not None and step_idx < right_grip["num_step"]:
                    robot.set_gripper(right_grip["result"][step_idx], "right")
                self._step_simulation()
                if (effective_save_freq is not None and effective_save_freq > 0
                        and step_idx % effective_save_freq == 0):
                    self._update_render()
                    self._take_picture()
            if effective_save_freq is not None:
                self._take_picture()

        return True

    def get_gripper_actor_contact_position(self, actor_name, robot=None):
        """Return contact-point positions between an actor and one robot's grippers."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        contacts = self.get_step_contacts()
        position_lst = []
        for contact in contacts:
            if (contact.bodies[0].entity.name == actor_name or contact.bodies[1].entity.name == actor_name):
                contact_object = (contact.bodies[1].entity.name
                                  if contact.bodies[0].entity.name == actor_name else contact.bodies[0].entity.name)
                if contact_object in robot.gripper_name:
                    for point in contact.points:
                        position_lst.append(point.position)
        return position_lst

    def check_actors_contact(self, actor1, actor2):
        """
        Check if two actors are in contact.
        - actor1: The first actor.
        - actor2: The second actor.
        """
        contacts = self.get_step_contacts()
        for contact in contacts:
            if (contact.bodies[0].entity.name == actor1
                    and contact.bodies[1].entity.name == actor2) or (contact.bodies[0].entity.name == actor2
                                                                     and contact.bodies[1].entity.name == actor1):
                return True
        return False

    def get_scene_contact(self):
        contacts = self.scene.get_contacts()
        for contact in contacts:
            pdb.set_trace()
            print(dir(contact))
            print(contact.bodies[0].entity.name, contact.bodies[1].entity.name)

    def choose_best_pose(self, res_pose, center_pose, arm_tag: ArmTag = None,
                         robot=None):
        """Choose the shortest successful path among candidate poses."""
        if not self.plan_success:
            return [-1, -1, -1, -1, -1, -1, -1]
        if arm_tag not in ("left", "right"):
            raise ValueError("arm_tag must be 'left' or 'right'")
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")

        target_lst = robot.create_target_pose_list(res_pose, center_pose, arm_tag)
        pose_num = len(target_lst)
        plan_multi_pose = (robot.left_plan_multi_path
                           if arm_tag == "left"
                           else robot.right_plan_multi_path)
        traj_lst = plan_multi_pose(target_lst)
        now_pose = None
        now_step = float("inf")
        for i in range(pose_num):
            if traj_lst["status"][i] != "Success":
                continue
            step_count = len(traj_lst["position"][i])
            if step_count < now_step:
                now_pose = target_lst[i]
                now_step = step_count
        return now_pose

    # test grasp pose of all contact points
    def _print_all_grasp_pose_of_contact_points(self, actor: Actor, robot, pre_dis: float = 0.1):
        for i in range(len(actor.config["contact_points_pose"])):
            print(i, self.get_grasp_pose(actor, robot=robot, pre_dis=pre_dis, contact_point_id=i))

    def get_grasp_pose(
        self,
        actor: Actor,
        arm_tag: ArmTag,
        contact_point_id: int = 0,
        pre_dis: float = 0.0,
        robot=None,
    ) -> list:
        """
        Obtain the grasp pose through the marked grasp point.
        - actor: The instance of the object to be grasped.
        - arm_tag: The arm to be used, either "left" or "right".
        - pre_dis: The distance in front of the grasp point.
        - contact_point_id: The index of the grasp point.
        """
        if not self.plan_success:
            return [-1, -1, -1, -1, -1, -1, -1]
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")

        contact_matrix = actor.get_contact_point(contact_point_id, "matrix")
        if contact_matrix is None:
            return None
        global_contact_pose_matrix = contact_matrix @ np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0],
                                                                [0, 0, 0, 1]])
        global_contact_pose_matrix_q = global_contact_pose_matrix[:3, :3]
        global_grasp_pose_p = (global_contact_pose_matrix[:3, 3] +
                               global_contact_pose_matrix_q @ np.array([-0.12 - pre_dis, 0, 0]).T)
        global_grasp_pose_q = t3d.quaternions.mat2quat(global_contact_pose_matrix_q)
        res_pose = list(global_grasp_pose_p) + list(global_grasp_pose_q)
        res_pose = self.choose_best_pose(
            res_pose,
            actor.get_contact_point(contact_point_id, "list"),
            arm_tag,
            robot=robot,
        )
        return res_pose

    def _default_choose_grasp_pose(self, actor: Actor, arm_tag: ArmTag, pre_dis: float, robot=None) -> list:
        """
        Default grasp pose function.
        - actor: The target actor to be grasped.
        - arm_tag: The arm to be used for grasping, either "left" or "right".
        - pre_dis: The distance in front of the grasp point, default is 0.1.
        """
        id = -1
        score = -1

        for i, contact_point in actor.iter_contact_points("list"):
            pose = self.get_grasp_pose(actor, arm_tag, pre_dis, i, robot=robot)
            now_score = 0
            if not (contact_point[1] < -0.1 and pose[2] < 0.85 or contact_point[1] > 0.05 and pose[2] > 0.92):
                now_score -= 1
            quat_dis = cal_quat_dis(pose[-4:], GRASP_DIRECTION_DIC[str(arm_tag) + "_arm_perf"])

        return self.get_grasp_pose(actor, arm_tag, pre_dis=pre_dis, robot=robot)

    def choose_grasp_pose(
        self,
        actor: Actor,
        arm_tag: ArmTag,
        pre_dis=0.1,
        target_dis=0,
        contact_point_id: list | float = None,
        robot=None,
    ) -> list:
        """
        Test the grasp pose function.
        - actor: The actor to be grasped.
        - arm_tag: The arm to be used for grasping, either "left" or "right".
        - pre_dis: The distance in front of the grasp point, default is 0.1.
        """
        if not self.plan_success:
            return
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        res_pre_top_down_pose = None
        res_top_down_pose = None
        dis_top_down = 1e9
        res_pre_side_pose = None
        res_side_pose = None
        dis_side = 1e9
        res_pre_pose = None
        res_pose = None
        dis = 1e9

        pref_direction = robot.get_grasp_perfect_direction(arm_tag)

        def get_grasp_pose(pre_grasp_pose, pre_grasp_dis):
            grasp_pose = deepcopy(pre_grasp_pose)
            grasp_pose = np.array(grasp_pose)
            direction_mat = t3d.quaternions.quat2mat(grasp_pose[-4:])
            grasp_pose[:3] += [pre_grasp_dis, 0, 0] @ np.linalg.inv(direction_mat)
            grasp_pose = grasp_pose.tolist()
            return grasp_pose

        def check_pose(pre_pose, pose, arm_tag):
            if arm_tag == "left":
                plan_func = robot.left_plan_path
            else:
                plan_func = robot.right_plan_path
            pre_path = plan_func(pre_pose)
            if pre_path["status"] != "Success":
                return False
            pre_qpos = pre_path["position"][-1]
            return plan_func(pose)["status"] == "Success"

        if contact_point_id is not None:
            if type(contact_point_id) != list:
                contact_point_id = [contact_point_id]
            contact_point_id = [(i, None) for i in contact_point_id]
        else:
            contact_point_id = actor.iter_contact_points()

        for i, _ in contact_point_id:
            pre_pose = self.get_grasp_pose(
                actor, arm_tag, contact_point_id=i, pre_dis=pre_dis, robot=robot)
            if pre_pose is None:
                continue
            pose = get_grasp_pose(pre_pose, pre_dis - target_dis)
            now_dis_top_down = cal_quat_dis(
                pose[-4:],
                GRASP_DIRECTION_DIC[("top_down_little_left" if arm_tag == "right" else "top_down_little_right")],
            )
            now_dis_side = cal_quat_dis(pose[-4:], GRASP_DIRECTION_DIC[pref_direction])

            if res_pre_top_down_pose is None or now_dis_top_down < dis_top_down:
                res_pre_top_down_pose = pre_pose
                res_top_down_pose = pose
                dis_top_down = now_dis_top_down

            if res_pre_side_pose is None or now_dis_side < dis_side:
                res_pre_side_pose = pre_pose
                res_side_pose = pose
                dis_side = now_dis_side

            now_dis = 0.7 * now_dis_top_down + 0.3 * now_dis_side
            if res_pre_pose is None or now_dis < dis:
                res_pre_pose = pre_pose
                res_pose = pose
                dis = now_dis

        if dis_top_down < 0.15:
            return res_pre_top_down_pose, res_top_down_pose
        if dis_side < 0.15:
            return res_pre_side_pose, res_side_pose
        return res_pre_pose, res_pose

    def grasp_actor(
        self,
        actor: Actor,
        arm_tag: ArmTag,
        pre_grasp_dis=0.1,
        grasp_dis=0,
        gripper_pos=0.0,
        contact_point_id: list | float = None,
        robot=None,
    ):
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if not self.plan_success:
            return None, None, []
        if self.need_plan == False:
            if pre_grasp_dis == grasp_dis:
                return robot, arm_tag, [
                    Action(arm_tag, "move", target_pose=[0, 0, 0, 0, 0, 0, 0]),
                    Action(arm_tag, "close", target_gripper_pos=gripper_pos),
                ]
            else:
                return robot, arm_tag, [
                    Action(arm_tag, "move", target_pose=[0, 0, 0, 0, 0, 0, 0]),
                    Action(
                        arm_tag,
                        "move",
                        target_pose=[0, 0, 0, 0, 0, 0, 0],
                        constraint_pose=[1, 1, 1, 0, 0, 0],
                    ),
                    Action(arm_tag, "close", target_gripper_pos=gripper_pos),
                ]

        pre_grasp_pose, grasp_pose = self.choose_grasp_pose(
            actor,
            arm_tag=arm_tag,
            pre_dis=pre_grasp_dis,
            target_dis=grasp_dis,
            contact_point_id=contact_point_id,
            robot=robot,
        )
        if pre_grasp_pose == grasp_pose:
            return robot, arm_tag, [
                Action(arm_tag, "move", target_pose=pre_grasp_pose),
                Action(arm_tag, "close", target_gripper_pos=gripper_pos),
            ]
        else:
            return robot, arm_tag, [
                Action(arm_tag, "move", target_pose=pre_grasp_pose),
                Action(
                    arm_tag,
                    "move",
                    target_pose=grasp_pose,
                    constraint_pose=[1, 1, 1, 0, 0, 0],
                ),
                Action(arm_tag, "close", target_gripper_pos=gripper_pos),
            ]

    def get_place_pose(
        self,
        actor: Actor,
        arm_tag: ArmTag,
        target_pose: list | np.ndarray,
        constrain: Literal["free", "align", "auto"] = "auto",
        align_axis: list[np.ndarray] | np.ndarray | list = None,
        actor_axis: np.ndarray | list = [1, 0, 0],
        actor_axis_type: Literal["actor", "world"] = "actor",
        functional_point_id: int = None,
        pre_dis: float = 0.1,
        pre_dis_axis: Literal["grasp", "fp"] | np.ndarray | list = "grasp",
        robot=None,
    ):

        if not self.plan_success:
            return [-1, -1, -1, -1, -1, -1, -1]
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")

        actor_matrix = actor.get_pose().to_transformation_matrix()
        if functional_point_id is not None:
            place_start_pose = actor.get_functional_point(functional_point_id, "pose")
            z_transform = False
        else:
            place_start_pose = actor.get_pose()
            z_transform = True

        if arm_tag not in ("left", "right"):
            raise ValueError("arm_tag must be 'left' or 'right'")
        end_effector_pose = (robot.get_left_ee_pose() if arm_tag == "left" else robot.get_right_ee_pose())

        if constrain == "auto":
            grasp_direct_vec = place_start_pose.p - end_effector_pose[:3]
            if np.abs(np.dot(grasp_direct_vec, [0, 0, 1])) <= 0.1:
                place_pose = get_place_pose(
                    place_start_pose,
                    target_pose,
                    constrain="align",
                    actor_axis=grasp_direct_vec,
                    actor_axis_type="world",
                    align_axis=[1, 1, 0] if arm_tag == "left" else [-1, 1, 0],
                    z_transform=z_transform,
                )
            else:
                camera_vec = transforms._toPose(end_effector_pose).to_transformation_matrix()[:3, 2]
                place_pose = get_place_pose(
                    place_start_pose,
                    target_pose,
                    constrain="align",
                    actor_axis=camera_vec,
                    actor_axis_type="world",
                    align_axis=[0, 1, 0],
                    z_transform=z_transform,
                )
        else:
            place_pose = get_place_pose(
                place_start_pose,
                target_pose,
                constrain=constrain,
                actor_axis=actor_axis,
                actor_axis_type=actor_axis_type,
                align_axis=align_axis,
                z_transform=z_transform,
            )
        start2target = (transforms._toPose(place_pose).to_transformation_matrix()[:3, :3]
                        @ place_start_pose.to_transformation_matrix()[:3, :3].T)
        target_point = (start2target @ (actor_matrix[:3, 3] - place_start_pose.p).reshape(3, 1)).reshape(3) + np.array(
            place_pose[:3])

        ee_pose_matrix = t3d.quaternions.quat2mat(end_effector_pose[-4:])
        target_grasp_matrix = start2target @ ee_pose_matrix

        res_matrix = np.eye(4)
        res_matrix[:3, 3] = actor_matrix[:3, 3] - end_effector_pose[:3]
        res_matrix[:3, 3] = np.linalg.inv(ee_pose_matrix) @ res_matrix[:3, 3]
        target_grasp_qpose = t3d.quaternions.mat2quat(target_grasp_matrix)

        grasp_bias = target_grasp_matrix @ res_matrix[:3, 3]
        if pre_dis_axis == "grasp":
            target_dis_vec = target_grasp_matrix @ res_matrix[:3, 3]
            target_dis_vec /= np.linalg.norm(target_dis_vec)
        else:
            target_pose_mat = transforms._toPose(target_pose).to_transformation_matrix()
            if pre_dis_axis == "fp":
                pre_dis_axis = [0.0, 0.0, 1.0]
            pre_dis_axis = np.array(pre_dis_axis)
            pre_dis_axis /= np.linalg.norm(pre_dis_axis)
            target_dis_vec = (target_pose_mat[:3, :3] @ np.array(pre_dis_axis).reshape(3, 1)).reshape(3)
            target_dis_vec /= np.linalg.norm(target_dis_vec)
        res_pose = (target_point - grasp_bias - pre_dis * target_dis_vec).tolist() + target_grasp_qpose.tolist()
        return res_pose

    def place_actor(
        self,
        actor: Actor,
        arm_tag: ArmTag,
        target_pose: list | np.ndarray,
        functional_point_id: int = None,
        pre_dis: float = 0.1,
        dis: float = 0.02,
        is_open: bool = True,
        robot=None,
        **args,
    ):
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if not self.plan_success:
            return None, None, []
        if self.need_plan:
            place_pre_pose = self.get_place_pose(
                actor,
                arm_tag,
                target_pose,
                functional_point_id=functional_point_id,
                pre_dis=pre_dis,
                robot=robot,
                **args,
            )
            place_pose = self.get_place_pose(
                actor,
                arm_tag,
                target_pose,
                functional_point_id=functional_point_id,
                pre_dis=dis,
                robot=robot,
                **args,
            )
        else:
            place_pre_pose = [0, 0, 0, 0, 0, 0, 0]
            place_pose = [0, 0, 0, 0, 0, 0, 0]

        actions = [
            Action(arm_tag, "move", target_pose=place_pre_pose),
            Action(arm_tag, "move", target_pose=place_pose),
        ]
        if is_open:
            actions.append(Action(arm_tag, "open", target_gripper_pos=1.0))
        return robot, arm_tag, actions

    def move_by_displacement(
        self,
        arm_tag: ArmTag,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        quat: list = None,
        move_axis: Literal["world", "arm"] = "world",
        robot=None,
        constraint_pose=None,
    ):
        """Offset the end-effector target, optionally constraining its path.

        ``constraint_pose=[1, 1, 1, 0, 0, 0]`` holds orientation during
        planning while allowing translation, using the same metric as grasping.
        """
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm_tag == "left":
            origin_pose = np.array(robot.get_left_ee_pose(), dtype=np.float64)
        elif arm_tag == "right":
            origin_pose = np.array(robot.get_right_ee_pose(), dtype=np.float64)
        else:
            raise ValueError(f'arm_tag must be either "left" or "right", not {arm_tag}')
        displacement = np.zeros(7, dtype=np.float64)
        if move_axis == "world":
            displacement[:3] = np.array([x, y, z], dtype=np.float64)
        else:
            dir_vec = transforms._toPose(origin_pose).to_transformation_matrix()[:3, 0]
            dir_vec /= np.linalg.norm(dir_vec)
            displacement[:3] = -z * dir_vec
        origin_pose += displacement
        if quat is not None:
            origin_pose[3:] = quat
        return robot, arm_tag, [Action(
            arm_tag, "move", target_pose=origin_pose,
            constraint_pose=constraint_pose,
        )]

    def move_to_pose(
        self,
        arm_tag: ArmTag,
        target_pose: list | np.ndarray | sapien.Pose,
        robot=None,
    ):
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm_tag not in ("left", "right"):
            raise ValueError("arm_tag must be 'left' or 'right'")
        return robot, arm_tag, [Action(arm_tag, "move", target_pose=target_pose)]

    def close_gripper(self, arm_tag: ArmTag, pos: float = 0.0, robot=None):
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm_tag not in ("left", "right"):
            raise ValueError("arm_tag must be 'left' or 'right'")
        return robot, arm_tag, [Action(arm_tag, "close", target_gripper_pos=pos)]

    def open_gripper(self, arm_tag: ArmTag, pos: float = 1.0, robot=None):
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm_tag not in ("left", "right"):
            raise ValueError("arm_tag must be 'left' or 'right'")
        return robot, arm_tag, [Action(arm_tag, "open", target_gripper_pos=pos)]

    def back_to_origin(self, arm_tag: ArmTag, robot=None):
        """Create an action returning one selected robot arm to its initial pose."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm_tag == "left":
            target_pose = robot.left_original_pose
        elif arm_tag == "right":
            target_pose = robot.right_original_pose
        else:
            raise ValueError("arm_tag must be 'left' or 'right'")
        return robot, arm_tag, [Action(arm_tag, "move", target_pose=target_pose)]

    def get_arm_pose(self, arm_tag: ArmTag, robot=None):
        """Return the current end-effector pose of one selected robot arm."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm_tag == "left":
            return robot.get_left_ee_pose()
        if arm_tag == "right":
            return robot.get_right_ee_pose()
        raise ValueError("arm_tag must be 'left' or 'right'")

    # =========================================================== Control Robot ===========================================================

    def take_dense_action(self, control_seq, save_freq=-1, robot=None):
        """Execute a dense control sequence on one selected robot."""
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")

        left_arm = control_seq.get("left_arm")
        right_arm = control_seq.get("right_arm")
        left_gripper = control_seq.get("left_gripper")
        right_gripper = control_seq.get("right_gripper")
        effective_save_freq = self.save_freq if save_freq == -1 else save_freq
        lengths = [len(x["position"]) for x in (left_arm, right_arm) if x is not None]
        lengths += [x["num_step"] for x in (left_gripper, right_gripper) if x is not None]
        total_steps = max(lengths or [0])

        if effective_save_freq is not None:
            self._take_picture()
        for step_idx in range(total_steps):
            if left_arm is not None and step_idx < len(left_arm["position"]):
                robot.set_arm_joints(left_arm["position"][step_idx],
                                     left_arm["velocity"][step_idx], "left")
            if right_arm is not None and step_idx < len(right_arm["position"]):
                robot.set_arm_joints(right_arm["position"][step_idx],
                                     right_arm["velocity"][step_idx], "right")
            if left_gripper is not None and step_idx < left_gripper["num_step"]:
                robot.set_gripper(left_gripper["result"][step_idx], "left")
            if right_gripper is not None and step_idx < right_gripper["num_step"]:
                robot.set_gripper(right_gripper["result"][step_idx], "right")
            self._step_simulation()
            if self.render_freq and step_idx % self.render_freq == 0:
                self._update_render()
                self.viewer.render()
            if (effective_save_freq is not None and effective_save_freq > 0
                    and step_idx % effective_save_freq == 0):
                self._update_render()
                self._take_picture()
        if effective_save_freq is not None:
            self._take_picture()
        return True

    def take_action(self, action, action_type:Literal['qpos']='qpos', *, north_velocity=None):
        """Apply a joint action to both robots, then advance one physics step.

        action contains 28 values: south (14), followed by north (14).
        Each robot uses [left joints (6), left gripper, right joints (6),
        right gripper]. Gripper targets use the robot's normalized [0, 1] scale.
        South joint velocity targets are zero. Optional north_velocity contains
        12 expert joint velocities: left (6), then right (6), in rad/s;
        omitted velocities default to zero.

        Both robots receive their targets before physics advances. In eval mode,
        each executed joint action consumes one policy step. Return False without
        executing when the episode has succeeded or exhausted its action budget.
        """
        if action_type != "qpos":
            raise ValueError("take_action only supports action_type='qpos'")

        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if values.size != 28:
            raise ValueError("action must contain 28 values: south (14), then north (14)")
        if not np.isfinite(values).all():
            raise ValueError("action values must be finite")

        if north_velocity is None:
            north_velocity = np.zeros(12, dtype=np.float32)
        else:
            north_velocity = np.asarray(north_velocity, dtype=np.float32).reshape(-1)
            if north_velocity.size != 12:
                raise ValueError("north_velocity must contain 12 values: left (6), then right (6)")
            if not np.isfinite(north_velocity).all():
                raise ValueError("north_velocity values must be finite")

        if self.eval_mode and (self.eval_success or (
                self.step_lim is not None and self.take_action_cnt >= self.step_lim)):
            return False

        zero_velocity = np.zeros(6, dtype=np.float32)
        for robot, targets, left_velocity, right_velocity in (
                (self.south_robot, values[:14], zero_velocity, zero_velocity),
                (self.north_robot, values[14:], north_velocity[:6], north_velocity[6:])):
            robot.set_arm_joints(targets[:6], left_velocity, "left")
            robot.set_arm_joints(targets[7:13], right_velocity, "right")
            robot.set_gripper(float(targets[6]), "left")
            robot.set_gripper(float(targets[13]), "right")

        self._step_simulation()
        if self.eval_mode:
            self.take_action_cnt += 1
            self.eval_success = bool(self.check_success())
        self._update_render()
        return True

    def save_camera_images(self, task_name, step_name, generate_num_id, save_dir="./camera_images"):
        """
        Save camera images - patched version to ensure consistent episode numbering across all steps.

        Args:
            task_name (str): Name of the task.
            step_name (str): Name of the step.
            generate_num_id (int): Generated ID used to create subfolders under the task directory.
            save_dir (str): Base directory to save images, default is './camera_images'.

        Returns:
            dict: A dictionary containing image data from each camera.
        """
        # print(f"Received generate_num_id in save_camera_images: {generate_num_id}")

        # Create a subdirectory specific to the task
        task_dir = os.path.join(save_dir, task_name)
        os.makedirs(task_dir, exist_ok=True)
        
        # Create a subdirectory for the given generate_num_id
        generate_dir = os.path.join(task_dir, generate_num_id)
        os.makedirs(generate_dir, exist_ok=True)
        
        obs = self.get_obs()
        cam_obs = obs["observation"]
        image_data = {}

        # Extract step number and description from step_name using regex
        match = re.match(r'(step[_]?\d+)(?:_(.*))?', step_name)
        if match:
            step_num = match.group(1)
            step_description = match.group(2) if match.group(2) else ""
        else:
            step_num = None
            step_description = step_name

        cam_name = "head_camera"
        if cam_name in cam_obs:
            rgb = cam_obs[cam_name]["rgb"]
            if rgb.dtype != np.uint8:
                rgb = (rgb * 255).clip(0, 255).astype(np.uint8)
            
            # Use the instance's ep_num as the episode number
            episode_num = getattr(self, 'ep_num', 0)
            
            # Save image to the subdirectory for the specific generate_num_id
            filename = f"episode{episode_num}_{step_num}_{step_description}.png"
            filepath = os.path.join(generate_dir, filename)
            imageio.imwrite(filepath, rgb)
            image_data[cam_name] = rgb
            
            # print(f"Saving image with episode_num={episode_num}, filename: {filename}, path: {generate_dir}")
        
        return image_data

    # Shared opposing-robot helpers used by dual tasks.
    @staticmethod
    def _joint_map(entity):
        return {j.get_name(): j for j in entity.get_active_joints()}

    @staticmethod
    def _normalized_gripper(value):
        return float(np.clip((value + 0.01) / 0.055, 0.0, 1.0))

    def _initialize_all_arm_controls(self):
        for robot in (self.south_robot, self.north_robot):
            entity = robot.left_entity
            joints = self._joint_map(entity); active = list(entity.get_active_joints())
            qpos = np.asarray(entity.get_qpos(), dtype=np.float32).copy()
            for prefix in ("fl", "fr"):
                for i in range(1, 7):
                    joint = joints[f"{prefix}_joint{i}"]; qpos[active.index(joint)] = 0.0
                    joint.set_drive_target(0.0); joint.set_drive_velocity_target(0.0)
                for i in (7, 8):
                    joint = joints[f"{prefix}_joint{i}"]; qpos[active.index(joint)] = 0.045
                    joint.set_drive_target(0.045); joint.set_drive_velocity_target(0.0)
            entity.set_qpos(qpos)

    def _setup_dual_robot_environment(self, kwargs, table_height_bias=0.10):
        """Initialize the shared opposing-robot environment before task actors."""
        kwargs = dict(kwargs)
        for key, root_key, y, qw in (
            ("south_embodiment_config", "south_robot_file", -self.ROBOT_Y, 0.7071068),
            ("north_embodiment_config", "north_robot_file", self.ROBOT_Y, -0.7071068),
        ):
            config = deepcopy(kwargs[key])
            config["robot_pose"] = [[0.0, y, 0.0, 0.7071068, 0.0, 0.0, qw]]
            config["curobo_yml_path"] = os.path.realpath(
                os.path.join(kwargs[root_key], config["curobo_yml_path"])
            )
            kwargs[key] = config
        Base_Task2._init_task_env_(self, table_height_bias=table_height_bias, **kwargs)
        self._initialize_all_arm_controls()
        self._physical_original_poses = {}
        for side, entity in (("south", self.south_robot.left_entity), ("north", self.north_robot.left_entity)):
            for arm in ("fl", "fr"):
                pose = entity.find_link_by_name(f"{arm}_link6").get_pose()
                self._physical_original_poses[(side, arm)] = pose.p.tolist() + pose.q.tolist()
        self._south_link_entities = {link.entity for link in self.south_robot.left_entity.get_links()}
        self._north_link_entities = {link.entity for link in self.north_robot.left_entity.get_links()}
        for _ in range(100):
            self._step_simulation()
        self.arm_planners = {"south": {"fl": None, "fr": None},
                             "north": {"fl": None, "fr": None}}
        if self.need_plan:
            from ..robot.planner import CuroboPlanner
            for side, entity, robot_file in (
                ("south", self.south_robot.left_entity, kwargs["south_robot_file"]),
                ("north", self.north_robot.left_entity, kwargs["north_robot_file"]),
            ):
                all_joints = [j.get_name() for j in entity.get_active_joints()]
                for arm in ("fl", "fr"):
                    yml_name = "curobo_left.yml" if arm == "fl" else "curobo_right.yml"
                    yml = os.path.realpath(os.path.join(robot_file, "../aloha-agilex", yml_name))
                    self.arm_planners[side][arm] = CuroboPlanner(
                        entity.get_root_pose(), [f"{arm}_joint{i}" for i in range(1, 7)],
                        all_joints, yml_path=yml, scene=self.scene)
        # Compatibility aliases; new code should use arm_planners[side][arm].
        self.fr_planners = {side: self.arm_planners[side]["fr"] for side in ("south", "north")}
        self.fr_planner = self.fr_planners["south"]

    # Explicit physical-arm API used by dual-robot tasks.  The legacy
    # left/right methods below address the two arms of one Robot object;
    # these methods additionally identify the south/north robot.
    def _physical_arm_context(self, robot, arm):
        if robot not in (self.south_robot, self.north_robot):
            raise ValueError("robot must be self.south_robot or self.north_robot")
        if arm not in ("fl", "fr"):
            raise ValueError(f"arm must be 'fl' or 'fr', got {arm!r}")
        if not hasattr(self, "arm_planners"):
            raise RuntimeError("dual robot planners are not initialized")
        robot_name = "south" if robot is self.south_robot else "north"
        entity = robot.left_entity
        return {"entity": entity, "planner": self.arm_planners[robot_name][arm],
                "arm_tag": "left" if arm == "fl" else "right",
                "joint_names": [f"{arm}_joint{i}" for i in range(1, 7)],
                "gripper_names": [f"{arm}_joint{i}" for i in (7, 8)]}

    def plan_physical_path(self, robot, arm, qpos, target_pose, constraint_pose=None):
        context = self._physical_arm_context(robot, arm)
        context["planner"].robot_origion_pose = context["entity"].get_root_pose()
        tcp_pose = robot._trans_from_gripper_to_endlink(
            target_pose, arm_tag=context["arm_tag"])
        # CuroboPlanner's public plan_path API does not accept the mplib
        # constraint_pose argument; the pose has already been made explicit
        # in the target and is therefore intentionally ignored here.
        return context["planner"].plan_path(
            qpos, tcp_pose, arms_tag=context["arm_tag"])

    def set_physical_arm_command(self, robot, arm, position, velocity):
        context = self._physical_arm_context(robot, arm)
        joints = {j.get_name(): j for j in context["entity"].get_active_joints()}
        for index, (pos, vel) in enumerate(zip(position, velocity), 1):
            joint = joints[f"{arm}_joint{index}"]
            joint.set_drive_target(float(pos))
            joint.set_drive_velocity_target(float(vel))

    def set_physical_gripper_command(self, robot, arm, value):
        context = self._physical_arm_context(robot, arm)
        joints = {j.get_name(): j for j in context["entity"].get_active_joints()}
        raw = -0.01 + np.clip(float(value), 0.0, 1.0) * 0.055
        for name in context["gripper_names"]:
            joints[name].set_drive_target(float(raw))
            joints[name].set_drive_velocity_target(0.0)

    def _move_robot_actions(self, actions, robot, arm, save_freq=-1):
        """Execute an action group on one selected robot arm."""
        if actions is None or len(actions) != 3:
            raise ValueError("actions must be a (robot, arm_tag, list[Action]) tuple")
        if actions[0] is not robot:
            raise ValueError("action group's robot does not match the selected robot")
        context = self._physical_arm_context(robot, arm)
        entity = context["entity"]
        qpos = np.asarray(entity.get_qpos(), dtype=np.float32).copy()
        names = [j.get_name() for j in entity.get_active_joints()]
        store = self.south_joint_path if robot is self.south_robot else self.north_joint_path
        for action in actions[2]:
            if action.action == "move":
                result = self.plan_physical_path(robot, arm, qpos, action.target_pose)
                if result is None or result.get("status") != "Success":
                    self.plan_success = False
                    return False
                store.append(deepcopy(result))
                for p, v in zip(result["position"], result["velocity"]):
                    entity.set_qf(entity.compute_passive_force(
                        gravity=True, coriolis_and_centrifugal=True))
                    self.set_physical_arm_command(robot, arm, p, v)
                    self._step_simulation()
                for name, value in zip(context["joint_names"], result["position"][-1]):
                    qpos[names.index(name)] = value
            else:
                value = float(action.target_gripper_pos)
                start = 1.0 if value < 0.5 else 0.0
                for current in np.linspace(start, value, 200):
                    self.set_physical_gripper_command(robot, arm, current)
                    self._step_simulation()
        return True
