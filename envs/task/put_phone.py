"""Dual-robot task: dismiss an alarm, then put a phone on its stand."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import create_actor


class put_phone(Base_Task):
    """North clicks the alarm clock; south places the phone on its stand."""

    ALARMCLOCK_MODEL_IDS = (1, 2, 3)
    PHONE_MODEL_IDS = (0, 1, 2, 4)
    STAND_MODEL_IDS = (1, 2)
    DEFAULT_PHONE_MODEL_IDS = (0, 1)
    DEFAULT_STAND_MODEL_IDS = (2,)

    def setup_demo(self, **kwargs):
        self._requested_alarmclock_model_id = kwargs.get("alarmclock_model_id")
        self._requested_phone_model_id = kwargs.get("phone_model_id")
        self._requested_stand_model_id = kwargs.get("stand_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create one north-side click target and one south-side phone pair."""
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        self.alarmclock_model_id = int(
            np.random.choice(self.ALARMCLOCK_MODEL_IDS)
            if self._requested_alarmclock_model_id is None
            else self._requested_alarmclock_model_id
        )
        if self.alarmclock_model_id not in self.ALARMCLOCK_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.phone_id = int(
            np.random.choice(self.DEFAULT_PHONE_MODEL_IDS)
            if self._requested_phone_model_id is None
            else self._requested_phone_model_id
        )
        if self.phone_id not in self.PHONE_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.stand_id = int(
            np.random.choice(self.DEFAULT_STAND_MODEL_IDS)
            if self._requested_stand_model_id is None
            else self._requested_stand_model_id
        )
        if self.stand_id not in self.STAND_MODEL_IDS:
            raise ValueError("Invalid model ID")
        alarmclock_xy = np.array(
            [np.random.uniform(-0.18, 0.18), np.random.uniform(0.11, 0.18)], dtype=float
        )
        phone_on_left = bool(np.random.randint(2) == 0)
        if phone_on_left:
            phone_x_range = (-0.22, -0.19)
            stand_x_range = (-0.07, -0.04)
        else:
            phone_x_range = (0.19, 0.22)
            stand_x_range = (0.04, 0.07)
        phone_xy = np.array(
            [np.random.uniform(*phone_x_range), np.random.uniform(-0.19, -0.16)],
            dtype=float,
        )
        stand_xy = np.array(
            [np.random.uniform(*stand_x_range), np.random.uniform(-0.05, -0.03)],
            dtype=float,
        )
        assert np.linalg.norm(phone_xy - stand_xy) >= 0.15
        self.alarmclock = create_actor(
            scene=self,
            pose=sapien.Pose([*alarmclock_xy, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="046_alarm-clock",
            model_id=self.alarmclock_model_id,
            convex=True,
            is_static=True,
        )
        self.alarmclock.set_name("alarmclock")
        phone_quaternions = {
            0: [0.707, 0.707, 0.0, 0.0],
            1: [0.5, 0.5, 0.5, 0.5],
            2: [0.5, 0.5, -0.5, -0.5],
            4: [0.5, -0.5, 0.5, -0.5],
        }
        self.phone = create_actor(
            scene=self,
            pose=sapien.Pose([*phone_xy, table_z], phone_quaternions[self.phone_id]),
            modelname="077_phone",
            model_id=self.phone_id,
            convex=True,
        )
        self.phone.set_name("phone")
        self.phone.set_mass(0.01)
        self.stand = create_actor(
            scene=self,
            pose=sapien.Pose([*stand_xy, table_z], [0.707, 0.707, 0.0, 0.0]),
            modelname="078_phonestand",
            model_id=self.stand_id,
            convex=True,
            is_static=True,
        )
        self.stand.set_name("phone_stand")
        self.add_prohibit_area(self.alarmclock, padding=0.05)
        self.add_prohibit_area(self.phone, padding=0.08)
        self.add_prohibit_area(self.stand, padding=0.08)
        self.layout_xy = {
            "alarmclock": alarmclock_xy.tolist(),
            "phone": phone_xy.tolist(),
            "phone_stand": stand_xy.tolist(),
        }
        self.alarm_clicked = False
        self.phone_placed = False

    def play_once(self):
        """Dismiss the north alarm, reset that arm, then store the phone."""
        self.north_arm = "right" if self.alarmclock.get_pose().p[0] < 0 else "left"
        self.south_arm = "left" if self.phone.get_pose().p[0] < 0 else "right"
        self.info["info"] = {
            "{A}": f"046_alarm-clock/base{self.alarmclock_model_id}",
            "{B}": f"077_phone/base{self.phone_id}",
            "{C}": f"078_phonestand/base{self.stand_id}",
            "{a}": self.north_arm,
            "{b}": self.south_arm,
        }
        click = self.grasp_actor(
            self.alarmclock,
            self.north_arm,
            pre_grasp_dis=0.1,
            grasp_dis=0.1,
            contact_point_id=0,
            robot=self.north_robot,
        )
        if click is None or not click[2]:
            self.plan_success = False
            return self.info
        self.move(click, robot=self.north_robot)
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.north_arm, z=-0.065, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        self.alarm_clicked = bool(
            self.plan_success and self.check_success(probe="alarm")
        )
        self.move(
            self.move_by_displacement(
                self.north_arm, z=0.065, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        if self.plan_success:
            self.move(
                self.back_to_origin(self.north_arm, robot=self.north_robot),
                robot=self.north_robot,
            )
        if not self.plan_success or not self.alarm_clicked:
            return self.info
        self.move(
            self.grasp_actor(
                self.phone,
                self.south_arm,
                pre_grasp_dis=0.08,
                grasp_dis=0.03,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.place_actor(
                self.phone,
                self.south_arm,
                target_pose=self.stand.get_functional_point(0),
                functional_point_id=0,
                dis=0.0,
                constrain="align",
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        self._robot_delay(self.south_robot, 30)
        self.phone_placed = bool(
            self.plan_success and self.check_success(probe="phone")
        )
        return self.info

    def check_success(self, probe=None):
        if probe == "alarm":
            target = np.asarray(self.alarmclock.get_contact_point(0)[:3], dtype=float)
            for position in self.get_gripper_actor_contact_position(
                self.alarmclock.get_name(), robot=self.north_robot
            ):
                position = np.asarray(position, dtype=float)
                if (
                    np.all(np.abs(position[:2] - target[:2]) < [0.035, 0.035])
                    and abs(position[2] - target[2]) < 0.04
                ):
                    return True
            return False
        if probe == "phone":
            phone_point = np.asarray(self.phone.get_functional_point(0), dtype=float)
            stand_point = np.asarray(self.stand.get_functional_point(0), dtype=float)
            centered = np.all(
                np.abs(phone_point[:3] - stand_point[:3])
                < np.array([0.045, 0.04, 0.04])
            )
            gripper_open = (
                self.south_robot.is_left_gripper_open()
                if self.south_arm == "left"
                else self.south_robot.is_right_gripper_open()
            )
            return bool(centered and gripper_open)
        if hasattr(self, "south_arm"):
            self.phone_placed = self.check_success(probe="phone")
        return bool(self.alarm_clicked and self.phone_placed)


__all__ = ["put_phone"]
