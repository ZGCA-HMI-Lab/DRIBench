"""North-side Robot adapter.

The side directory supplies ``config.yml`` parameters while paths inside
that config (URDF/SRDF/Curobo) may point to the shared ``aloha-agilex`` asset
directory.  This keeps side-specific poses and camera/planner settings
separate without duplicating the robot assets.
"""
from copy import deepcopy
from .robot import Robot


class NorthRobot(Robot):
    side = "north"

    def __init__(self, scene, need_topp=False, robot_file=None,
                 embodiment_config=None, robot_y=0.65, **kwargs):
        if robot_file is None or embodiment_config is None:
            raise ValueError("robot_file and embodiment_config are required")
        # Keep the north robot's mirrored root pose, but assign planner and
        # kinematic configuration independently to its two physical arms.
        # The side-specific config used to be copied to both arms; north's
        # file points at curobo_right.yml, which incorrectly made north/fl use
        # the right-arm planner as well.
        left_cfg = deepcopy(embodiment_config)
        right_cfg = deepcopy(embodiment_config)
        north_pose = [[0.0, robot_y, 0.0, 0.7071068, 0.0, 0.0, -0.7071068]]
        left_cfg["robot_pose"] = north_pose
        right_cfg["robot_pose"] = north_pose
        # The north robot faces the opposite direction.  Mirror both the
        # candidate-pose rotation direction and the arm-specific preferred
        # grasp directions used by Base_Task.choose_grasp_pose().
        left_cfg["grasp_towards"] = [0, 1, 0]
        right_cfg["grasp_towards"] = [0, 1, 0]
        left_cfg["grasp_perfect_direction"] = ["front_left", "front_right"]
        right_cfg["grasp_perfect_direction"] = ["front_left", "front_right"]
        left_cfg["curobo_yml_path"] = "../aloha-agilex/curobo_left.yml"
        right_cfg["curobo_yml_path"] = "../aloha-agilex/curobo_right.yml"
        # The side config defaults to left_camera.  The right arm must follow
        # its own camera link or the two north wrist videos are identical.
        right_cfg["camera_link"] = "right_camera"
        init = dict(kwargs)
        init.update({
            "left_robot_file": robot_file,
            "right_robot_file": robot_file,
            "left_embodiment_config": left_cfg,
            "right_embodiment_config": right_cfg,
            "dual_arm_embodied": True,
            "embodiment_dis": 0.0,
        })
        super().__init__(scene, need_topp, **init)
