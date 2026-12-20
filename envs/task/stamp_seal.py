"""Minimal dual-robot stamp scene based on dual_pick_bottle_v2."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import create_actor, create_box


class stamp_seal(Base_Task):
    """South and north robots each have one stamp and one small white block."""

    def setup_demo(self, **kwargs):
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        south_x_range = (-0.12, -0.02)
        south_y_range = (-0.12, -0.06)
        north_x_range = (0.02, 0.12)
        north_y_range = (0.06, 0.12)
        south_xy = [
            float(np.random.uniform(*south_x_range)),
            float(np.random.uniform(*south_y_range)),
        ]
        north_xy = [
            float(np.random.uniform(*north_x_range)),
            float(np.random.uniform(*north_y_range)),
        ]
        while np.linalg.norm(np.asarray(south_xy) - np.asarray(north_xy)) < 0.03:
            north_xy = [
                float(np.random.uniform(*north_x_range)),
                float(np.random.uniform(*north_y_range)),
            ]
        stamp_model_ids = [0, 1, 2, 3, 4, 6]
        south_id = int(np.random.choice(stamp_model_ids))
        north_id = int(np.random.choice(stamp_model_ids))
        self.south_stamp = create_actor(
            scene=self,
            pose=sapien.Pose([*south_xy, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="100_seal",
            model_id=south_id,
            convex=True,
            is_static=False,
        )
        self.south_stamp.set_name("south_stamp")
        self.south_stamp.set_mass(0.05)
        self.north_stamp = create_actor(
            scene=self,
            pose=sapien.Pose([*north_xy, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="100_seal",
            model_id=north_id,
            convex=True,
            is_static=False,
        )
        self.north_stamp.set_name("north_stamp")
        self.north_stamp.set_mass(0.05)
        paper = dict(half_size=[0.035, 0.035, 0.0005], is_static=True)
        self.south_paper = create_box(
            scene=self,
            pose=sapien.Pose([0.0, -0.16, table_z + 0.001]),
            name="south_paper",
            color=[0.15, 0.45, 1.0],
            **paper,
        )
        self.north_paper = create_box(
            scene=self,
            pose=sapien.Pose([0.0, 0.16, table_z + 0.001]),
            name="north_paper",
            color=[1.0, 0.85, 0.1],
            **paper,
        )
        for actor, padding in (
            (self.south_stamp, 0.04),
            (self.north_stamp, 0.04),
            (self.south_paper, 0.02),
            (self.north_paper, 0.02),
        ):
            self.add_prohibit_area(actor, padding=padding)
        self.south_stamp_model_id = south_id
        self.north_stamp_model_id = north_id
        self.stamp_xy = {"south": south_xy, "north": north_xy}
        self.pick_arm = "left" if south_xy[0] < north_xy[0] else "right"
        self.south_arm = self.pick_arm
        self.north_arm = self.pick_arm

    def play_once(self):
        """Pick both stamps and place each one on its white paper."""
        south_arm = self.south_arm
        north_arm = self.north_arm
        south_grasp = self.grasp_actor(
            self.south_stamp, south_arm, pre_grasp_dis=0.1, robot=self.south_robot
        )
        north_grasp = self.grasp_actor(
            self.north_stamp, north_arm, pre_grasp_dis=0.1, robot=self.north_robot
        )
        self.move(south_grasp, robot=self.south_robot)
        self.move(north_grasp, robot=self.north_robot)
        south_lift = self.move_by_displacement(
            south_arm, z=0.05, move_axis="world", robot=self.south_robot
        )
        north_lift = self.move_by_displacement(
            north_arm, z=0.05, move_axis="world", robot=self.north_robot
        )
        self.move(south_lift, robot=self.south_robot)
        self.move(north_lift, robot=self.north_robot)
        south_place = self.place_actor(
            self.south_stamp,
            south_arm,
            target_pose=self.south_paper.get_pose(),
            pre_dis=0.08,
            dis=0.005,
            is_open=True,
            robot=self.south_robot,
            constrain="auto",
        )
        north_place = self.place_actor(
            self.north_stamp,
            north_arm,
            target_pose=self.north_paper.get_pose(),
            pre_dis=0.08,
            dis=0.005,
            is_open=True,
            robot=self.north_robot,
            constrain="auto",
        )
        self.move(south_place, robot=self.south_robot)
        self.move(north_place, robot=self.north_robot)
        self.info["info"] = {
            "{A}": f"100_seal/base{self.south_stamp_model_id}",
            "{B}": f"100_seal/base{self.north_stamp_model_id}",
        }
        return self.info

    def check_success(self):
        for stamp, paper in (
            (self.south_stamp, self.south_paper),
            (self.north_stamp, self.north_paper),
        ):
            if not self.check_actors_contact(stamp.get_name(), paper.get_name()):
                return False
        return True
