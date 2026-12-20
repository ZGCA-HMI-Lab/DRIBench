"""South bottle-shaking and north mouse-clicking task."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import create_actor


class shake_bottle(Base_Task):
    """Shake a bottle on the south side and click a mouse on the north side."""

    BOTTLE_MODEL_IDS = (2, 4)
    MOUSE_MODEL_IDS = (0, 1, 2)
    LIFT_HEIGHT = 0.1
    SHAKE_DISTANCE = 0.025
    SHAKE_CYCLES = 3

    def setup_demo(self, **kwargs):
        self._requested_bottle_model_id = kwargs.get("bottle_model_id")
        self._requested_mouse_model_id = kwargs.get("mouse_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create one independently randomized object on each table half."""
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        south_xy = [
            float(
                np.random.uniform(
                    *((-0.15, -0.1), (0.1, 0.15))[int(np.random.randint(2))]
                )
            ),
            float(np.random.uniform(-0.11, -0.085)),
        ]
        north_xy = [
            float(
                np.random.uniform(
                    *((-0.15, -0.1), (0.1, 0.15))[int(np.random.randint(2))]
                )
            ),
            float(np.random.uniform(0.085, 0.11)),
        ]
        self.bottle_model_id = int(
            np.random.choice(self.BOTTLE_MODEL_IDS)
            if self._requested_bottle_model_id is None
            else self._requested_bottle_model_id
        )
        if self.bottle_model_id not in self.BOTTLE_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.mouse_model_id = int(
            np.random.choice(self.MOUSE_MODEL_IDS)
            if self._requested_mouse_model_id is None
            else self._requested_mouse_model_id
        )
        if self.mouse_model_id not in self.MOUSE_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.south_bottle = create_actor(
            scene=self,
            pose=sapien.Pose([*south_xy, table_z + 0.002], [0.66, 0.66, -0.25, -0.25]),
            modelname="001_bottle",
            model_id=self.bottle_model_id,
            convex=True,
            is_static=False,
        )
        self.south_bottle.set_name("south_bottle")
        self.south_bottle.set_mass(0.01)
        self.north_mouse = create_actor(
            scene=self,
            pose=sapien.Pose([*north_xy, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="047_mouse",
            model_id=self.mouse_model_id,
            convex=True,
            is_static=False,
        )
        self.north_mouse.set_name("north_mouse")
        self.north_mouse.set_mass(0.05)
        self.add_prohibit_area(self.south_bottle, padding=0.05)
        self.add_prohibit_area(self.north_mouse, padding=0.05)
        self.layout_xy = {"south_bottle": south_xy, "north_mouse": north_xy}
        self.south_arm = "left" if south_xy[0] < 0 else "right"
        self.north_arm = "right" if north_xy[0] < 0 else "left"
        self.south_shake_completed = False
        self.north_mouse_clicked = False

    def play_once(self):
        self.south_start_z = float(self.south_bottle.get_pose().p[2])
        robot = self.south_robot
        grasp = self.grasp_actor(
            self.south_bottle,
            self.south_arm,
            pre_grasp_dis=0.1,
            grasp_dis=0.0,
            robot=robot,
        )
        self.move(grasp, robot=robot)
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.south_arm, z=self.LIFT_HEIGHT, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        for _ in range(self.SHAKE_CYCLES):
            self.move(
                self.move_by_displacement(
                    self.south_arm,
                    z=self.SHAKE_DISTANCE,
                    move_axis="world",
                    robot=robot,
                ),
                robot=robot,
            )
            self.move(
                self.move_by_displacement(
                    self.south_arm,
                    z=-self.SHAKE_DISTANCE,
                    move_axis="world",
                    robot=robot,
                ),
                robot=robot,
            )
            if not self.plan_success:
                return self.info
        self._robot_delay(robot, 60)
        self.south_shake_completed = True
        robot = self.north_robot
        click = self.grasp_actor(
            self.north_mouse,
            self.north_arm,
            pre_grasp_dis=0.1,
            grasp_dis=0.1,
            robot=robot,
        )
        self.move(click, robot=robot)
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.north_arm, z=-0.045, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        self.north_mouse_clicked = self.check_success(probe="mouse")
        self.move(
            self.move_by_displacement(
                self.north_arm, z=0.045, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.info["info"] = {
            "{A}": f"001_bottle/base{self.bottle_model_id}",
            "{B}": f"047_mouse/base{self.mouse_model_id}",
            "{a}": self.south_arm,
            "{b}": self.north_arm,
        }
        return self.info

    def check_success(self, probe=None):
        if probe == "mouse":
            positions = self.get_gripper_actor_contact_position(
                self.north_mouse.get_name(), robot=self.north_robot
            )
            for position in positions:
                position = np.asarray(position, dtype=float)
                for contact_point_id, _ in self.north_mouse.iter_contact_points():
                    target = np.asarray(
                        self.north_mouse.get_contact_point(contact_point_id)[:3],
                        dtype=float,
                    )
                    if (
                        np.all(np.abs(position[:2] - target[:2]) < [0.035, 0.035])
                        and abs(float(position[2] - target[2])) < 0.04
                    ):
                        return True
            return False
        if not hasattr(self, "south_start_z"):
            return False
        if not self.north_mouse_clicked:
            self.north_mouse_clicked = self.check_success(probe="mouse")
        bottle_held = (
            float(self.south_bottle.get_pose().p[2]) > self.south_start_z + 0.07
            and (
                self.south_robot.is_left_gripper_close()
                if self.south_arm == "left"
                else self.south_robot.is_right_gripper_close()
            )
            and bool(
                self.get_gripper_actor_contact_position(
                    self.south_bottle.get_name(), robot=self.south_robot
                )
            )
        )
        return bool(
            self.south_shake_completed and bottle_held and self.north_mouse_clicked
        )


__all__ = ["shake_bottle"]
