"""Place a fan with the north robot, then power it on from the south."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import (
    ArmTag,
    create_actor,
    create_box,
    rand_create_sapien_urdf_obj,
    rand_pose,
)


class turn_switch(Base_Task):
    """North places and resets after the fan; south then turns its switch."""

    FAN_MODEL_IDS = (4, 5)
    SWITCH_MODEL_IDS = (7,)
    PAD_COLORS = {
        "Red": (1.0, 0.0, 0.0),
        "Green": (0.0, 1.0, 0.0),
        "Blue": (0.0, 0.0, 1.0),
        "Yellow": (1.0, 1.0, 0.0),
        "Cyan": (0.0, 1.0, 1.0),
        "Magenta": (1.0, 0.0, 1.0),
        "Gray": (0.5, 0.5, 0.5),
        "Orange": (1.0, 0.5, 0.0),
    }

    def setup_demo(self, **kwargs):
        self._requested_fan_model_id = kwargs.get("fan_model_id")
        self._requested_switch_model_id = kwargs.get("switch_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        table_x, table_y = self.table_xy_bias
        self.fan_model_id = int(
            np.random.choice(self.FAN_MODEL_IDS)
            if self._requested_fan_model_id is None
            else self._requested_fan_model_id
        )
        if self.fan_model_id not in self.FAN_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.switch_model_id = int(
            np.random.choice(self.SWITCH_MODEL_IDS)
            if self._requested_switch_model_id is None
            else self._requested_switch_model_id
        )
        if self.switch_model_id not in self.SWITCH_MODEL_IDS:
            raise ValueError("Invalid model ID")
        fan_on_positive_x = bool(np.random.randint(2))
        if fan_on_positive_x:
            fan_x_range = (0.105, 0.115)
        else:
            fan_x_range = (-0.115, -0.105)
        fan_xy = np.array(
            [
                np.random.uniform(*fan_x_range) + table_x,
                np.random.uniform(0.06, 0.07) + table_y,
            ],
            dtype=float,
        )
        pad_xy = np.array([table_x, table_y + 0.12], dtype=float)
        switch_on_positive_x = bool(np.random.randint(2))
        switch_x_range = (0.13, 0.17) if switch_on_positive_x else (-0.17, -0.13)
        switch_qpos = (
            [0.47985, 0.0, 0.0, 0.87735]
            if switch_on_positive_x
            else [0.87735, 0.0, 0.0, 0.47985]
        )
        switch_xy = np.array(
            [
                np.random.uniform(*switch_x_range) + table_x,
                np.random.uniform(-0.13, -0.1) + table_y,
            ],
            dtype=float,
        )
        fan_pose = rand_pose(
            xlim=[float(fan_xy[0]), float(fan_xy[0])],
            ylim=[float(fan_xy[1]), float(fan_xy[1])],
            rotate_rand=True,
            rotate_lim=[0.0, 2.0 * np.pi, 0.0],
            qpos=[0.0, 0.0, 0.707, 0.707],
            zlim=[table_z],
        )
        self.fan = create_actor(
            scene=self,
            pose=fan_pose,
            modelname="099_fan",
            model_id=self.fan_model_id,
            convex=True,
        )
        self.fan.set_name("north_fan")
        self.fan.set_mass(0.01)
        color_names = tuple(self.PAD_COLORS)
        self.pad_color_name = str(np.random.choice(color_names))
        self.fan_pad = create_box(
            scene=self,
            pose=sapien.Pose([*pad_xy, table_z]),
            half_size=(0.06, 0.06, 0.001),
            color=self.PAD_COLORS[self.pad_color_name],
            name="north_fan_pad",
            is_static=True,
        )
        self.power_switch = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="056_switch",
            modelid=self.switch_model_id,
            xlim=[float(switch_xy[0]), float(switch_xy[0])],
            ylim=[float(switch_xy[1]), float(switch_xy[1])],
            zlim=[table_z + 0.0768, table_z + 0.0768],
            rotate_rand=False,
            qpos=switch_qpos,
            fix_root_link=True,
        )
        self.power_switch.set_name("south_fan_power_switch")
        self.add_prohibit_area(self.fan, padding=0.06)
        self.add_prohibit_area(self.fan_pad, padding=0.08)
        self.add_prohibit_area(self.power_switch, padding=0.05)
        self.fan_target_pose = self.fan_pad.get_pose().p.tolist() + [0.0, 0.0, 0.0, 1.0]
        self.north_arm = ArmTag("left" if fan_xy[0] >= table_x else "right")
        self.south_arm = ArmTag("right" if switch_xy[0] >= table_x else "left")
        self.fan_placed = False
        self.north_reset = False
        self.switch_turned = False
        self.layout_xy = {
            "fan": fan_xy.tolist(),
            "fan_pad": pad_xy.tolist(),
            "switch": switch_xy.tolist(),
        }

    def play_once(self):
        self.info["info"] = {
            "{A}": f"099_fan/base{self.fan_model_id}",
            "{B}": self.pad_color_name,
            "{C}": f"056_switch/base{self.switch_model_id}",
            "{a}": str(self.north_arm),
            "{b}": str(self.south_arm),
        }
        robot = self.north_robot
        self.move(
            self.grasp_actor(self.fan, self.north_arm, pre_grasp_dis=0.05, robot=robot),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.north_arm, z=0.06, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.place_actor(
                self.fan,
                self.north_arm,
                target_pose=self.fan_target_pose,
                constrain="align",
                pre_dis=0.05,
                dis=0.005,
                robot=robot,
            ),
            robot=robot,
        )
        self._robot_delay(robot, 40)
        self.fan_placed = self.check_success(probe="fan")
        if not self.plan_success or not self.fan_placed:
            self.plan_success = False
            return self.info
        self.move(
            self.move_by_displacement(
                self.north_arm, z=0.08, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(self.back_to_origin(self.north_arm, robot=robot), robot=robot)
        self._robot_delay(robot, 20)
        self.fan_placed = self.check_success(probe="fan")
        self.north_reset = bool(self.plan_success and self.fan_placed)
        if not self.north_reset:
            self.plan_success = False
        if not self.north_reset:
            return self.info
        robot = self.south_robot
        self.move(self.close_gripper(self.south_arm, pos=0.0, robot=robot), robot=robot)
        if not self.plan_success:
            return self.info
        self.move(
            self.grasp_actor(
                self.power_switch,
                self.south_arm,
                pre_grasp_dis=0.04,
                contact_point_id=0,
                robot=robot,
            ),
            robot=robot,
        )
        self.switch_turned = bool(
            self.plan_success and self.check_success(probe="switch")
        )
        return self.info

    def check_success(self, probe=None):
        if probe == "fan":
            fan_pose = self.fan.get_pose()
            pad_position = np.asarray(self.fan_pad.get_pose().p, dtype=float)
            centered = np.all(
                np.abs(np.asarray(fan_pose.p) - pad_position)
                < np.array([0.045, 0.045, 0.045])
            )
            rotation = fan_pose.to_transformation_matrix()[:3, :3]
            upright = float(np.dot(rotation[:, 1], [0.0, 0.0, 1.0])) > 0.95
            faces_north = float(np.dot(rotation[:, 2], [0.0, 1.0, 0.0])) > 0.9
            gripper_open = (
                self.north_robot.is_left_gripper_open()
                if self.north_arm == "left"
                else self.north_robot.is_right_gripper_open()
            )
            return bool(centered and upright and faces_north and gripper_open)
        if probe == "switch":
            limit = self.power_switch.get_qlimits()[0]
            return bool(
                float(self.power_switch.get_qpos()[0]) >= float(limit[1]) - 0.05
            )
        if hasattr(self, "fan"):
            self.fan_placed = self.check_success(probe="fan")
            self.switch_turned = self.check_success(probe="switch")
        return bool(self.fan_placed and self.north_reset and self.switch_turned)


__all__ = ["turn_switch"]
