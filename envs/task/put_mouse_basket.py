"""North centers a basket; south places a mouse inside it."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import create_actor


class put_mouse_basket(Base_Task):
    """A tabletop-mediated two-robot basket placement task."""

    def setup_demo(self, **kwargs):
        self.fixed_basket_xy = kwargs.get("fixed_basket_xy")
        self.fixed_mouse_xy = kwargs.get("fixed_mouse_xy")
        self.basket_x_regions = tuple(
            kwargs.get("basket_x_regions", ((-0.125, -0.115), (0.115, 0.125)))
        )
        self.mouse_x_regions = tuple(
            kwargs.get("mouse_x_regions", ((-0.17, -0.13), (0.13, 0.17)))
        )
        self.mouse_y_range = tuple(kwargs.get("mouse_y_range", (-0.17, -0.13)))
        self.basket_x_range = tuple(kwargs.get("basket_x_range", (-0.125, -0.115)))
        self.basket_y_range = tuple(kwargs.get("basket_y_range", (0.19, 0.192)))
        self.basket_center_x_regions = tuple(
            kwargs.get("basket_center_x_regions", ((-0.046, -0.042), (0.042, 0.046)))
        )
        self.basket_center_x_range = tuple(
            kwargs.get("basket_center_x_range", (-0.046, -0.042))
        )
        self.basket_center_y_range = tuple(
            kwargs.get("basket_center_y_range", (0.062, 0.066))
        )
        fixed_center = kwargs.get("fixed_basket_center")
        self.fixed_basket_center = (
            None if fixed_center is None else np.asarray(fixed_center, dtype=np.float64)
        )
        self.basket_modelname = kwargs.get("basket_modelname", "110_basket")
        self.basket_model_id = int(kwargs.get("basket_model_id", 0))
        self.mouse_modelname = kwargs.get("mouse_modelname", "047_mouse")
        requested_mouse_model_id = kwargs.get("mouse_model_id")
        self.mouse_model_id = (
            None if requested_mouse_model_id is None else int(requested_mouse_model_id)
        )
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        if self.fixed_basket_xy is not None:
            basket_xy = np.asarray(self.fixed_basket_xy, dtype=np.float64)
            side = 1 if basket_xy[0] > 0 else 0
        else:
            side = int(np.random.randint(2))
            basket_xy = np.array(
                [
                    np.random.uniform(*self.basket_x_regions[side]),
                    np.random.uniform(*self.basket_y_range),
                ],
                dtype=np.float64,
            )
        if self.fixed_mouse_xy is not None:
            mouse_xy = np.asarray(self.fixed_mouse_xy, dtype=np.float64)
        else:
            mouse_xy = np.array(
                [
                    np.random.uniform(*self.mouse_x_regions[side]),
                    np.random.uniform(*self.mouse_y_range),
                ],
                dtype=np.float64,
            )
        if self.mouse_model_id is None:
            self.mouse_model_id = 1 if mouse_xy[0] > 0 else 0
        self.basket_center = (
            self.fixed_basket_center.copy()
            if self.fixed_basket_center is not None
            else np.array(
                [
                    np.random.uniform(*self.basket_center_x_regions[side]),
                    np.random.uniform(*self.basket_center_y_range),
                ],
                dtype=np.float64,
            )
        )
        upright = [0.5, 0.5, 0.5, 0.5]
        self.basket = create_actor(
            scene=self,
            pose=sapien.Pose([*basket_xy, table_z + 0.002], upright),
            modelname=self.basket_modelname,
            model_id=self.basket_model_id,
            convex=True,
            is_static=False,
        )
        self.basket.set_name("basket")
        self.basket.set_mass(0.1)
        self.mouse = create_actor(
            scene=self,
            pose=sapien.Pose([*mouse_xy, table_z + 0.002], upright),
            modelname=self.mouse_modelname,
            model_id=self.mouse_model_id,
            convex=True,
            is_static=False,
        )
        self.mouse.set_name("mouse")
        self.mouse.set_mass(0.03)
        self.add_prohibit_area(self.basket, padding=0.05)
        self.add_prohibit_area(self.mouse, padding=0.04)
        self.basket_start_z = float(self.basket.get_pose().p[2])
        self.mouse_start_z = float(self.mouse.get_pose().p[2])
        self.basket_lifted = self.basket_placed = False
        self.mouse_lifted = self.mouse_placed = False
        self.north_grasp_success = False
        self.north_place_plan_success = False
        self.south_grasp_success = False
        self.south_place_plan_success = False

    def play_once(self):
        self.info["info"] = {
            "{A}": f"{self.basket_modelname}/base{self.basket_model_id}",
            "{B}": f"{self.mouse_modelname}/base{self.mouse_model_id}",
        }
        arm = "left" if self.basket.get_pose().p[0] > 0 else "right"
        self.move(
            self.grasp_actor(
                self.basket, arm, pre_grasp_dis=0.08, robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        self.north_grasp_success = True
        self.move(
            self.move_by_displacement(
                arm, z=0.06, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        self.basket_lifted = self.basket.get_pose().p[2] > self.basket_start_z + 0.03
        p = self.basket.get_pose().p
        self.move(
            self.move_by_displacement(
                arm,
                x=float(self.basket_center[0] - p[0]),
                y=float(self.basket_center[1] - p[1]),
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                arm,
                z=float(self.basket_start_z - self.basket.get_pose().p[2]),
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.move(
            self.open_gripper(arm, robot=self.north_robot), robot=self.north_robot
        )
        self._robot_delay(self.north_robot, 30)
        self.north_place_plan_success = bool(self.plan_success)
        self.basket_placed = bool(
            self.check_actors_contact("basket", "table")
            and np.linalg.norm(self.basket.get_pose().p[:2] - self.basket_center) < 0.06
        )
        self.move(
            self.move_by_displacement(
                arm, z=0.08, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        self._robot_delay(self.north_robot, 40)
        self.move(
            self.back_to_origin(arm, robot=self.north_robot), robot=self.north_robot
        )
        if not (self.plan_success and self.basket_placed):
            return self.info
        arm = "left" if self.mouse.get_pose().p[0] < 0 else "right"
        grasp_distance = 0.1 if arm == "right" else 0.02
        self.move(
            self.grasp_actor(
                self.mouse,
                arm,
                pre_grasp_dis=grasp_distance,
                grasp_dis=0.02,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        self.south_grasp_success = True
        self.mouse_lifted = self.mouse.get_pose().p[2] > self.mouse_start_z + 0.03
        arm_pose = self.get_arm_pose(arm, robot=self.south_robot)
        functional_points = [
            np.asarray(self.basket.get_functional_point(i, "list"), dtype=np.float64)
            for i in (0, 1)
        ]
        target_pose = min(
            functional_points,
            key=lambda point: np.linalg.norm(point[:2] - arm_pose[:2]),
        ).copy()
        target_pose[3:] = (
            [-1.0, 0.0, 0.0, 0.0] if arm == "left" else [0.05, 0.0, 0.0, 0.99]
        )
        self.move(
            self.place_actor(
                self.mouse,
                arm,
                target_pose=target_pose,
                pre_dis=0.05,
                dis=0.005,
                is_open=True,
                robot=self.south_robot,
                constrain="free",
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        self.south_place_plan_success = True
        self._robot_delay(self.south_robot, 40)
        self.mouse_placed = self.check_success()
        return self.info

    def check_success(self):
        center = np.asarray(self.mouse.config["center"]) * np.asarray(
            self.mouse.config["scale"]
        )
        world = self.mouse.get_pose().to_transformation_matrix() @ np.r_[center, 1.0]
        local = np.linalg.inv(self.basket.get_pose().to_transformation_matrix()) @ world
        basket_center = np.asarray(self.basket.config["center"]) * np.asarray(
            self.basket.config["scale"]
        )
        basket_half = (
            np.asarray(self.basket.config["extents"])
            * np.asarray(self.basket.config["scale"])
            / 2
        )
        inside = np.all(np.abs(local[:3] - basket_center) < basket_half)
        return bool(inside)


__all__ = ["put_mouse_basket"]
