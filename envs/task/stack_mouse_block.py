"""North robot places a mouse centrally, then places a south-side block beside it."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import create_actor, create_box


class stack_mouse_block(Base_Task):
    MIN_MOUSE_BLOCK_DISTANCE = 0.05
    MAX_MOUSE_BLOCK_DISTANCE = float(np.hypot(0.04, 0.06))

    def setup_demo(self, **kwargs):
        fixed_mouse = kwargs.get("fixed_mouse_xy")
        fixed_block = kwargs.get("fixed_block_xy")
        self.fixed_mouse_xy = None if fixed_mouse is None else tuple(fixed_mouse)
        self.fixed_block_xy = None if fixed_block is None else tuple(fixed_block)
        requested_mouse_x_range = kwargs.get("mouse_x_range")
        self.mouse_x_regions = (
            (tuple(requested_mouse_x_range),)
            if requested_mouse_x_range is not None
            else ((-0.09, -0.06), (0.06, 0.09))
        )
        self.mouse_y_range = tuple(kwargs.get("mouse_y_range", (0.18, 0.21)))
        self.negative_mouse_y_range = tuple(
            kwargs.get("negative_mouse_y_range", (0.18, 0.2))
        )
        self.block_x_range = tuple(kwargs.get("block_x_range", (-0.12, 0.12)))
        self.block_y_range = tuple(kwargs.get("block_y_range", (-0.22, -0.18)))
        self.mouse_center_y_range = tuple(
            kwargs.get("mouse_center_y_range", (0.015, 0.03))
        )
        self.block_center_y_range = tuple(
            kwargs.get("block_center_y_range", (-0.03, -0.015))
        )
        fixed_center = kwargs.get("mouse_center_xy")
        self.fixed_mouse_center = (
            None if fixed_center is None else np.asarray(fixed_center, dtype=np.float64)
        )
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        self.mouse_id = int(np.random.choice([0, 1]))
        if self.fixed_mouse_xy is not None:
            mouse_xy = np.asarray(self.fixed_mouse_xy, dtype=np.float64)
        else:
            mouse_x_range = self.mouse_x_regions[
                int(np.random.randint(len(self.mouse_x_regions)))
            ]
            mouse_y_range = (
                self.negative_mouse_y_range
                if mouse_x_range[1] < 0
                else self.mouse_y_range
            )
            mouse_xy = np.asarray(
                [np.random.uniform(*mouse_x_range), np.random.uniform(*mouse_y_range)],
                dtype=np.float64,
            )
        if self.fixed_block_xy is not None:
            block_xy = np.asarray(self.fixed_block_xy, dtype=np.float64)
        else:
            block_side_range = (-0.15, -0.1) if mouse_xy[0] < 0 else (0.1, 0.15)
            block_xy = np.asarray(
                [
                    np.random.uniform(*block_side_range),
                    np.random.uniform(*self.block_y_range),
                ],
                dtype=np.float64,
            )
        if self.fixed_mouse_center is None:
            center_x_range = (-0.08, -0.04) if mouse_xy[0] < 0 else (0.04, 0.08)
            self.mouse_center = np.array(
                [
                    np.random.uniform(*center_x_range),
                    np.random.uniform(*self.mouse_center_y_range),
                ],
                dtype=np.float64,
            )
        else:
            self.mouse_center = self.fixed_mouse_center.copy()
        self.mouse = create_actor(
            scene=self,
            pose=sapien.Pose(
                [float(mouse_xy[0]), float(mouse_xy[1]), table_z + 0.002],
                [0.5, 0.5, 0.5, 0.5],
            ),
            modelname="047_mouse",
            model_id=self.mouse_id,
            convex=True,
            is_static=False,
        )
        self.mouse.set_name("mouse")
        self.mouse.set_mass(0.03)
        half = 0.025
        self.block = create_box(
            scene=self,
            pose=sapien.Pose([float(block_xy[0]), float(block_xy[1]), table_z + half]),
            half_size=[half] * 3,
            color=[0.15, 0.35, 0.95],
            name="block",
            is_static=False,
        )
        self.block.set_mass(0.03)
        self.add_prohibit_area(self.mouse, padding=0.04)
        self.add_prohibit_area(self.block, padding=0.04)
        self.mouse_start_z = float(self.mouse.get_pose().p[2])
        self.block_start_z = float(self.block.get_pose().p[2])
        self.mouse_placed = self.block_lifted = self.block_placed = False
        self.block_target_xy = None
        self.block_center_x_range = (-0.08, -0.04) if mouse_xy[0] < 0 else (0.04, 0.08)

    def play_once(self):
        arm = "left" if self.mouse.get_pose().p[0] > 0 else "right"
        self.move(
            self.grasp_actor(
                self.mouse,
                arm,
                pre_grasp_dis=0.03,
                grasp_dis=0.02,
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                arm, z=0.12, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        p = self.mouse.get_pose().p
        self.move(
            self.move_by_displacement(
                arm,
                x=float(self.mouse_center[0] - p[0]),
                y=float(self.mouse_center[1] - p[1]),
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
                z=self.mouse_start_z - self.mouse.get_pose().p[2],
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.move(
            self.open_gripper(arm, robot=self.north_robot), robot=self.north_robot
        )
        self._robot_delay(self.north_robot, 30)
        self.mouse_placed = bool(
            self.check_actors_contact("mouse", "table")
            and np.linalg.norm(self.mouse.get_pose().p[:2] - self.mouse_center) < 0.06
        )
        mouse_xy = self.mouse.get_pose().p[:2].copy()
        while True:
            candidate = np.array(
                [
                    np.random.uniform(*self.block_center_x_range),
                    np.random.uniform(*self.block_center_y_range),
                ],
                dtype=np.float64,
            )
            distance = np.linalg.norm(candidate - mouse_xy)
            if (
                self.MIN_MOUSE_BLOCK_DISTANCE
                <= distance
                <= self.MAX_MOUSE_BLOCK_DISTANCE
            ):
                self.block_target_xy = candidate
                break
        if self.block_target_xy is None:
            self.block_target_xy = mouse_xy + np.array(
                [0.05 if mouse_xy[0] >= 0 else -0.05, 0.0]
            )
        self._robot_delay(self.north_robot, 40)
        # Keep the original homestate joint targets and 120 simulation steps.
        control = {}
        for arm_tag, joints, homestate in (
            ("left", self.north_robot.left_arm_joints, self.north_robot.left_homestate),
            (
                "right",
                self.north_robot.right_arm_joints,
                self.north_robot.right_homestate,
            ),
        ):
            velocity = np.asarray(
                [joint.get_drive_velocity_target()[0] for joint in joints]
            )
            control[arm_tag + "_arm"] = {
                "position": np.tile(homestate, (120, 1)),
                "velocity": np.tile(velocity, (120, 1)),
            }
        self.take_dense_action(control, robot=self.north_robot, save_freq=None)
        south_arm = "left" if self.block.get_pose().p[0] < 0 else "right"
        self.move(
            self.grasp_actor(
                self.block,
                south_arm,
                pre_grasp_dis=0.03,
                grasp_dis=0.02,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                south_arm, z=0.1, move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        self.block_lifted = self.block.get_pose().p[2] > self.block_start_z + 0.05
        p = self.block.get_pose().p
        self.move(
            self.move_by_displacement(
                south_arm,
                x=float(self.block_target_xy[0] - p[0]),
                y=float(self.block_target_xy[1] - p[1]),
                move_axis="world",
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        dz = self.block_start_z - self.block.get_pose().p[2]
        self.move(
            self.move_by_displacement(
                south_arm, z=float(dz), move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        self.move(
            self.open_gripper(south_arm, robot=self.south_robot), robot=self.south_robot
        )
        self._robot_delay(self.south_robot, 40)
        cp = self.mouse.get_pose().p
        bp = self.block.get_pose().p
        self.block_placed = bool(
            self.check_actors_contact("block", "table")
            and self.MIN_MOUSE_BLOCK_DISTANCE
            <= np.linalg.norm(bp[:2] - cp[:2])
            <= self.MAX_MOUSE_BLOCK_DISTANCE
        )
        self.info["info"] = {
            "{A}": f"047_mouse/base{self.mouse_id}",
            "{B}": "blue block",
        }
        return self.info

    def check_success(self):
        return bool(self.mouse_placed and self.block_lifted and self.block_placed)
