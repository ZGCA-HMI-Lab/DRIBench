"""South-side Robot adapter.

The side directory supplies ``config.yml`` parameters while paths inside
that config (URDF/SRDF/Curobo) may point to the shared ``aloha-agilex`` asset
directory.  This keeps side-specific poses and camera/planner settings
separate without duplicating the robot assets.
"""
from copy import deepcopy
from .robot import Robot


class SouthRobot(Robot):
    side = "south"

    def __init__(self, scene, need_topp=False, robot_file=None,
                 embodiment_config=None, robot_y=-0.65, **kwargs):
        if robot_file is None or embodiment_config is None:
            raise ValueError("robot_file and embodiment_config are required")
        left_cfg = deepcopy(embodiment_config)
        right_cfg = deepcopy(embodiment_config)
        south_pose = [[0.0, robot_y, 0.0, 0.7071068, 0.0, 0.0, 0.7071068]]
        left_cfg["robot_pose"] = south_pose
        right_cfg["robot_pose"] = south_pose
        left_cfg["curobo_yml_path"] = "../aloha-agilex/curobo_left.yml"
        right_cfg["curobo_yml_path"] = "../aloha-agilex/curobo_right.yml"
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
