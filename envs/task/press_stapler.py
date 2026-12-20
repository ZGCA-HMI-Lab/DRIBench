"""North-laptop and south-stapler sequential dual-robot task."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import ArmTag, create_actor, rand_create_sapien_urdf_obj


class press_stapler(Base_Task):
    """Open a laptop with the north robot, reset, then press a stapler south."""

    LAPTOP_MODEL_IDS = (3, 8)
    STAPLER_MODEL_IDS = tuple(range(7))
    LAPTOP_X_RANGE = (-0.075, -0.04)
    LAPTOP_Y_RANGE = (0.15, 0.175)
    STAPLER_X_RANGE = (0.075, 0.15)
    STAPLER_Y_RANGE = (-0.175, -0.125)

    def setup_demo(self, **kwargs):
        self._requested_laptop_model_id = kwargs.get("laptop_model_id")
        self._requested_stapler_model_id = kwargs.get("stapler_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        table_x, table_y = self.table_xy_bias
        self.laptop_model_id = int(
            np.random.choice(self.LAPTOP_MODEL_IDS)
            if self._requested_laptop_model_id is None
            else self._requested_laptop_model_id
        )
        if self.laptop_model_id not in self.LAPTOP_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.stapler_model_id = int(
            np.random.choice(self.STAPLER_MODEL_IDS)
            if self._requested_stapler_model_id is None
            else self._requested_stapler_model_id
        )
        if self.stapler_model_id not in self.STAPLER_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.laptop = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="015_laptop",
            modelid=self.laptop_model_id,
            xlim=[table_x + self.LAPTOP_X_RANGE[0], table_x + self.LAPTOP_X_RANGE[1]],
            ylim=[table_y + self.LAPTOP_Y_RANGE[0], table_y + self.LAPTOP_Y_RANGE[1]],
            rotate_rand=False,
            qpos=[0.72388, 0.0, 0.0, -0.68992],
            fix_root_link=True,
            zlim=[table_z],
        )
        self.laptop.set_name("north_laptop")
        laptop_limit = self.laptop.get_qlimits()[0]
        self.laptop.set_qpos(
            [laptop_limit[0] + (laptop_limit[1] - laptop_limit[0]) * 0.2]
        )
        self.laptop.set_mass(0.01)
        self.laptop.set_properties(1, 0)
        stapler_pose = sapien.Pose(
            [
                float(np.random.uniform(*self.STAPLER_X_RANGE)) + table_x,
                float(np.random.uniform(*self.STAPLER_Y_RANGE)) + table_y,
                table_z,
            ],
            [0.5, 0.5, 0.5, 0.5],
        )
        self.stapler = create_actor(
            self,
            pose=stapler_pose,
            modelname="048_stapler",
            convex=True,
            model_id=self.stapler_model_id,
            is_static=True,
        )
        self.stapler.set_name("south_stapler")
        self.add_prohibit_area(self.laptop, padding=0.08)
        self.add_prohibit_area(self.stapler, padding=0.05)
        self.north_arm = ArmTag(
            "left" if self.laptop.get_pose().p[0] >= table_x else "right"
        )
        self.south_arm = ArmTag(
            "left" if self.stapler.get_pose().p[0] < table_x else "right"
        )
        self.laptop_opened = False
        self.north_reset = False
        self.stapler_pressed = False

    def play_once(self):
        robot = self.north_robot
        for step in range(16):
            kwargs = (
                dict(pre_grasp_dis=0.08, contact_point_id=0)
                if step == 0
                else dict(pre_grasp_dis=0.0, grasp_dis=0.0, contact_point_id=1)
            )
            try:
                actions = self.grasp_actor(
                    self.laptop, arm_tag=self.north_arm, robot=robot, **kwargs
                )
            except AssertionError as error:
                if "target_pose cannot be None" not in str(error):
                    raise
                self.plan_success = False
                return self.info
            if (
                actions is None
                or len(actions) != 3
                or any(
                    (
                        action.action == "move" and action.target_pose is None
                        for action in actions[2] or []
                    )
                )
            ):
                self.plan_success = False
                return self.info
            self.move(actions, robot=robot)
            if not self.plan_success:
                return self.info
            if step > 0 and self.check_success(probe="laptop", target=0.5):
                break
        self.laptop_opened = self.check_success(probe="laptop")
        if not self.laptop_opened:
            self.plan_success = False
            return self.info
        self.move(self.open_gripper(self.north_arm, robot=robot), robot=robot)
        if not self.plan_success:
            return self.info
        self.move(self.back_to_origin(self.north_arm, robot=robot), robot=robot)
        self.north_reset = bool(self.plan_success)
        if not self.north_reset:
            return self.info
        robot = self.south_robot
        for step in range(2):
            distance = 0.1 if step == 0 else 0.02
            try:
                actions = self.grasp_actor(
                    self.stapler,
                    arm_tag=self.south_arm,
                    robot=robot,
                    pre_grasp_dis=distance,
                    grasp_dis=distance,
                    contact_point_id=2,
                )
            except AssertionError as error:
                if "target_pose cannot be None" not in str(error):
                    raise
                self.plan_success = False
                break
            if (
                actions is None
                or len(actions) != 3
                or any(
                    (
                        action.action == "move" and action.target_pose is None
                        for action in actions[2] or []
                    )
                )
            ):
                self.plan_success = False
                break
            self.move(actions, robot=robot)
            if not self.plan_success:
                break
            if step == 0:
                self.move(self.close_gripper(self.south_arm, robot=robot), robot=robot)
                if not self.plan_success:
                    break
            else:
                self.stapler_pressed = self.check_success(probe="stapler")
        self.info["info"] = {
            "{A}": f"015_laptop/base{self.laptop_model_id}",
            "{B}": f"048_stapler/base{self.stapler_model_id}",
            "{a}": str(self.north_arm),
            "{b}": str(self.south_arm),
        }
        return self.info

    def check_success(self, probe=None, target=0.4):
        if probe == "laptop":
            limit = self.laptop.get_qlimits()[0]
            qpos = float(self.laptop.get_qpos()[0])
            return bool(qpos >= limit[0] + (limit[1] - limit[0]) * target)
        if probe == "stapler":
            target = np.asarray(self.stapler.get_contact_point(2)[:3], dtype=float)
            for position in self.get_gripper_actor_contact_position(
                self.stapler.get_name(), robot=self.south_robot
            ):
                position = np.asarray(position, dtype=float)
                if (
                    np.all(np.abs(position[:2] - target[:2]) < [0.03, 0.03])
                    and abs(position[2] - target[2]) < 0.03
                ):
                    return True
            return False
        if not self.laptop_opened:
            self.laptop_opened = self.check_success(probe="laptop")
        if not self.stapler_pressed:
            self.stapler_pressed = self.check_success(probe="stapler")
        return bool(self.laptop_opened and self.north_reset and self.stapler_pressed)


__all__ = ["press_stapler"]
