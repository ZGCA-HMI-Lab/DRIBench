"""Fixed initial scene for the dual stack-blocks task.

The fixed scene is followed by a serialized expert trajectory that stacks the
two blocks on each side.
"""

import sapien
import numpy as np
from .base_task import Base_Task
from ..utils import create_box


class stack_blocks(Base_Task):
    """Place two blue blocks south and two red blocks north on the table."""

    def setup_demo(self, **kwargs):
        """Initialize the standard dual-robot scene and load the blocks."""
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create four fixed-position, dynamic colored blocks."""
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        block_half_size = 0.025
        block_layout = {
            "south_blue_1": (
                float(np.random.uniform(-0.115, -0.085)),
                float(np.random.uniform(-0.115, -0.085)),
            ),
            "south_blue_2": (
                float(np.random.uniform(0.085, 0.115)),
                float(np.random.uniform(-0.115, -0.085)),
            ),
            "north_red_1": (
                float(np.random.uniform(0.04, 0.06)),
                float(np.random.uniform(0.085, 0.115)),
            ),
            "north_red_2": (
                float(np.random.uniform(0.14, 0.16)),
                float(np.random.uniform(0.085, 0.115)),
            ),
        }
        colors = {"blue": [0.05, 0.2, 0.95], "red": [0.95, 0.05, 0.05]}
        self.blocks = {}
        block_z = table_z + block_half_size
        for name, (x, y) in block_layout.items():
            color_name = "blue" if name.startswith("south_") else "red"
            block = create_box(
                scene=self,
                pose=sapien.Pose([x, y, block_z]),
                half_size=[block_half_size] * 3,
                color=colors[color_name],
                name=name,
                is_static=False,
            )
            block.set_mass(0.03)
            self.add_prohibit_area(block, padding=0.04)
            self.blocks[name] = block
        marker_z = table_z + 0.002
        marker_specs = {
            "south_position_marker": (
                0.0,
                -0.16,
                [0.045, 0.045, 0.002],
                [0.05, 0.85, 0.95],
            ),
            "north_position_marker": (
                0.0,
                0.16,
                [0.045, 0.045, 0.002],
                [1.0, 0.75, 0.05],
            ),
        }
        self.position_markers = {}
        for name, (x, y, half_size, color) in marker_specs.items():
            marker = create_box(
                scene=self,
                pose=sapien.Pose([x, y, marker_z]),
                half_size=half_size,
                color=color,
                name=name,
                is_static=True,
            )
            self.position_markers[name] = marker

    def play_once(self):
        """Build both stacks with a serialized south/north action sequence."""
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        block_half_size = 0.025
        south_block_1 = self.blocks["south_blue_1"]
        south_block_2 = self.blocks["south_blue_2"]
        north_block_1 = self.blocks["north_red_1"]
        north_block_2 = self.blocks["north_red_2"]
        south_marker = self.position_markers["south_position_marker"]
        north_marker = self.position_markers["north_position_marker"]
        south_block_1_arm = "left" if south_block_1.get_pose().p[0] < 0 else "right"
        north_block_1_arm = "left" if north_block_1.get_pose().p[0] > 0 else "right"
        self.move(
            self.grasp_actor(
                south_block_1,
                south_block_1_arm,
                pre_grasp_dis=0.02,
                grasp_dis=0.02,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        self.move(
            self.move_by_displacement(
                south_block_1_arm, z=0.07, move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        self.move(
            self.grasp_actor(
                north_block_1,
                north_block_1_arm,
                pre_grasp_dis=0.02,
                grasp_dis=0.02,
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.move(
            self.move_by_displacement(
                north_block_1_arm, z=0.07, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        south_marker_target = sapien.Pose(
            p=[
                south_marker.get_pose().p[0],
                south_marker.get_pose().p[1],
                table_z + block_half_size,
            ],
            q=[0, 1, 0, 0],
        )
        north_marker_target = sapien.Pose(
            p=[
                north_marker.get_pose().p[0],
                north_marker.get_pose().p[1],
                table_z + block_half_size,
            ],
            q=[0, 1, 0, 0],
        )
        self.move(
            self.place_actor(
                south_block_1,
                south_block_1_arm,
                target_pose=south_marker_target,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.0,
                pre_dis_axis="fp",
                is_open=True,
                robot=self.south_robot,
                constrain="auto",
            ),
            robot=self.south_robot,
        )
        self.move(
            self.place_actor(
                north_block_1,
                north_block_1_arm,
                target_pose=north_marker_target,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.0,
                pre_dis_axis="fp",
                is_open=True,
                robot=self.north_robot,
                constrain="auto",
            ),
            robot=self.north_robot,
        )
        self.move(
            self.move_by_displacement(
                south_block_1_arm, z=0.07, move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        self.move(
            self.move_by_displacement(
                north_block_1_arm, z=0.07, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        south_block_2_arm = "left" if south_block_2.get_pose().p[0] < 0 else "right"
        north_block_2_arm = "left" if north_block_2.get_pose().p[0] > 0 else "right"
        self.move(
            self.back_to_origin(south_block_1_arm, robot=self.south_robot),
            robot=self.south_robot,
        )
        self.move(
            self.back_to_origin(north_block_1_arm, robot=self.north_robot),
            robot=self.north_robot,
        )
        self.move(
            self.grasp_actor(
                south_block_2,
                south_block_2_arm,
                pre_grasp_dis=0.02,
                grasp_dis=0.02,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        self.move(
            self.move_by_displacement(
                south_block_2_arm, z=0.07, move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        self.move(
            self.grasp_actor(
                north_block_2,
                north_block_2_arm,
                pre_grasp_dis=0.02,
                grasp_dis=0.02,
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.move(
            self.move_by_displacement(
                north_block_2_arm, z=0.07, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        south_stack_target = south_block_1.get_functional_point(1)
        north_stack_target = north_block_1.get_functional_point(1)
        self.move(
            self.place_actor(
                south_block_2,
                south_block_2_arm,
                target_pose=south_stack_target,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.0,
                pre_dis_axis="fp",
                is_open=True,
                robot=self.south_robot,
                constrain="auto",
            ),
            robot=self.south_robot,
        )
        self.move(
            self.place_actor(
                north_block_2,
                north_block_2_arm,
                target_pose=north_stack_target,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.0,
                pre_dis_axis="fp",
                is_open=True,
                robot=self.north_robot,
                constrain="auto",
            ),
            robot=self.north_robot,
        )
        self.info["info"] = {"{A}": "blue blocks", "{B}": "red blocks"}
        return self.info

    def check_success(self):
        block_half_size = 0.025
        for lower_name, upper_name, marker_name in (
            ("south_blue_1", "south_blue_2", "south_position_marker"),
            ("north_red_1", "north_red_2", "north_position_marker"),
        ):
            lower = self.blocks[lower_name].get_pose().p
            upper = self.blocks[upper_name].get_pose().p
            marker = self.position_markers[marker_name].get_pose().p
            if not (
                np.linalg.norm(lower[:2] - marker[:2]) < 0.06
                and np.linalg.norm(upper[:2] - marker[:2]) < 0.06
                and (abs(upper[2] - lower[2] - 2 * block_half_size) < 0.03)
            ):
                return False
        return True
