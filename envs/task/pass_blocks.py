"""North-to-south handoff of a single tabletop cube.

The north robot picks up the cube, places it near the centre of the table,
then returns clear.  The south robot picks the cube up and puts it down in
front of itself.  The sequence is deliberately serial so that the two
robots do not plan through one another.
"""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_box


class pass_blocks(Base_Task):
    """Pass one cube from the north robot to the south robot."""

    def setup_demo(self, **kwargs):
        fixed_xy = kwargs.get("fixed_block_xy", None)
        self.fixed_block_xy = None if fixed_xy is None else tuple(fixed_xy)
        requested_x_range = kwargs.get("block_x_range")
        self.block_x_regions = (
            (tuple(requested_x_range),)
            if requested_x_range is not None
            else ((-0.15, -0.10), (0.10, 0.15))
        )
        self.block_y_range = tuple(kwargs.get("block_y_range", (0.18, 0.22)))
        fixed_handover = kwargs.get("handover_xy", None)
        self.handover_xy = None if fixed_handover is None else np.asarray(fixed_handover, dtype=np.float64)
        self.handover_y_range = tuple(kwargs.get("handover_y_range", (0.00, 0.03)))
        fixed_target = kwargs.get("south_target_xy", None)
        self.south_target_xy = None if fixed_target is None else np.asarray(fixed_target, dtype=np.float64)
        self.south_target_y_range = tuple(kwargs.get("south_target_y_range", (-0.14, -0.10)))
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        if self.fixed_block_xy is None:
            block_x_range = self.block_x_regions[
                int(np.random.randint(len(self.block_x_regions)))
            ]
            block_xy = np.array([
                np.random.uniform(*block_x_range),
                np.random.uniform(*self.block_y_range),
            ], dtype=np.float64)
        else:
            block_xy = np.asarray(self.fixed_block_xy, dtype=np.float64)
        if block_xy.shape != (2,):
            raise ValueError("fixed_block_xy must contain exactly [x, y]")
        if self.handover_xy is None:
            x_range = (-0.08, -0.04) if block_xy[0] < 0 else (0.04, 0.08)
            self.handover_xy = np.array([np.random.uniform(*x_range),
                                         np.random.uniform(*self.handover_y_range)], dtype=np.float64)
        if self.south_target_xy is None:
            self.south_target_xy = np.array([self.handover_xy[0],
                                             np.random.uniform(*self.south_target_y_range)], dtype=np.float64)

        half = 0.025
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        self.block = create_box(scene=self,
                                pose=sapien.Pose([float(block_xy[0]), float(block_xy[1]), table_z + half]),
                                half_size=[half, half, half], color=[0.15, 0.35, 0.95],
                                name="block", is_static=False)
        self.block.set_mass(0.03)
        self.add_prohibit_area(self.block, padding=0.04)
        self.block_xy = block_xy.tolist()
        self.block_start_z = float(self.block.get_pose().p[2])
        self.north_lift_success = False
        self.north_place_success = False
        self.south_lift_success = False
        self.south_place_success = False

    def play_once(self):
        block_x = float(self.block.get_pose().p[0])
        north_arm = "left" if block_x > 0 else "right"
        south_arm = "left" if block_x < 0 else "right"
        self.north_arm, self.south_arm = north_arm, south_arm

        self.move(self.grasp_actor(
            self.block,
            north_arm,
            pre_grasp_dis=0.10,
            grasp_dis=0.02,
            robot=self.north_robot,
        ), robot=self.north_robot)
        if not self.plan_success:
            return self.info
        p = self.block.get_pose().p
        self.move(self.move_by_displacement(
            north_arm,
            x=float(self.handover_xy[0] - p[0]),
            y=float(self.handover_xy[1] - p[1]),
            z=0.10,
            move_axis="world",
            robot=self.north_robot,
        ), robot=self.north_robot)
        if not self.plan_success:
            return self.info
        self.north_lift_success = bool(self.block.get_pose().p[2] > self.block_start_z + 0.08)
        self.move(
            self.move_by_displacement(
                north_arm,
                z=self.block_start_z - self.block.get_pose().p[2],
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.move(self.open_gripper(north_arm, robot=self.north_robot), robot=self.north_robot)
        self._robot_delay(self.north_robot, 30)
        self.north_place_success = bool(
            self.check_actors_contact("block", "table")
            and np.linalg.norm(self.block.get_pose().p[:2] - self.handover_xy) < 0.05
        )
        self.move(self.move_by_displacement(north_arm, z=0.10, move_axis="world", robot=self.north_robot), robot=self.north_robot)
        self._robot_delay(self.north_robot, 60)
        self.move(self.back_to_origin(north_arm, robot=self.north_robot), robot=self.north_robot)

        self.move(self.grasp_actor(
            self.block,
            south_arm,
            pre_grasp_dis=0.10,
            grasp_dis=0.02,
            robot=self.south_robot,
        ), robot=self.south_robot)
        if not self.plan_success:
            return self.info
        p = self.block.get_pose().p
        self.move(self.move_by_displacement(
            south_arm,
            x=float(self.south_target_xy[0] - p[0]),
            y=float(self.south_target_xy[1] - p[1]),
            z=0.10,
            move_axis="world",
            robot=self.south_robot,
        ), robot=self.south_robot)
        if not self.plan_success:
            return self.info
        self.south_lift_success = bool(self.block.get_pose().p[2] > self.block_start_z + 0.05)
        self.move(
            self.move_by_displacement(
                south_arm,
                z=self.block_start_z - self.block.get_pose().p[2],
                move_axis="world",
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        self.move(self.open_gripper(south_arm, robot=self.south_robot), robot=self.south_robot)
        self._robot_delay(self.south_robot, 30)
        self.south_place_success = bool(
            self.check_actors_contact("block", "table")
            and np.linalg.norm(self.block.get_pose().p[:2] - self.south_target_xy) < 0.05
        )
        self.info["info"] = {"{A}": "blue block"}
        return self.info

    def check_success(self):
        return bool(
            self.north_lift_success
            and self.north_place_success
            and self.south_lift_success
            and self.south_place_success
        )
