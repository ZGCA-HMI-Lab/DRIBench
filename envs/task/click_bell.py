"""Dual-robot bell-clicking task."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import ArmTag, create_actor


class click_bell(Base_Task):
    """Click one desk bell with each of the opposing robots."""

    def setup_demo(self, **kwargs):
        self._requested_bell_model_id = kwargs.get("bell_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create two fixed bells in separate left/right work regions."""
        table_z = float(self.table.get_pose().p[2] - self.table_z_bias) + 0.001
        object_regions = (
            ((-0.15, -0.05), (-0.08, 0.08)),
            ((0.05, 0.15), (-0.08, 0.08)),
        )
        south_region_id = int(np.random.randint(len(object_regions)))
        north_region_id = 1 - south_region_id
        south_x_range, south_y_range = object_regions[south_region_id]
        north_x_range, north_y_range = object_regions[north_region_id]
        south_bell_xy = [
            float(np.random.uniform(*south_x_range)),
            float(np.random.uniform(*south_y_range)),
        ]
        north_bell_xy = [
            float(np.random.uniform(*north_x_range)),
            float(np.random.uniform(*north_y_range)),
        ]

        bell_model_ids = (0, 1)
        if self._requested_bell_model_id is None:
            self.bell_model_id = int(np.random.choice(bell_model_ids))
        else:
            self.bell_model_id = int(self._requested_bell_model_id)
            if self.bell_model_id not in bell_model_ids:
                raise ValueError(
                    f"bell_model_id must be one of {bell_model_ids}, "
                    f"got {self.bell_model_id}"
                )

        bell_orientation = [0.5, 0.5, 0.5, 0.5]
        self.south_bell = create_actor(
            scene=self,
            pose=sapien.Pose(
                [south_bell_xy[0], south_bell_xy[1], table_z],
                bell_orientation,
            ),
            modelname="050_bell",
            model_id=self.bell_model_id,
            convex=True,
            is_static=True,
        )
        self.south_bell.set_name("south_bell")

        self.north_bell = create_actor(
            scene=self,
            pose=sapien.Pose(
                [north_bell_xy[0], north_bell_xy[1], table_z],
                bell_orientation,
            ),
            modelname="050_bell",
            model_id=self.bell_model_id,
            convex=True,
            is_static=True,
        )
        self.north_bell.set_name("north_bell")

        self.add_prohibit_area(self.south_bell, padding=0.05)
        self.add_prohibit_area(self.north_bell, padding=0.05)
        self.south_bell_xy = np.asarray(south_bell_xy, dtype=float)
        self.north_bell_xy = np.asarray(north_bell_xy, dtype=float)
        self.south_clicked = False
        self.north_clicked = False

    def play_once(self):
        """Click the south bell and then the north bell."""
        use_left_arm = self.south_bell.get_pose().p[0] < self.north_bell.get_pose().p[0]
        arm = ArmTag("left" if use_left_arm else "right")
        for bell, robot in (
            (self.south_bell, self.south_robot),
            (self.north_bell, self.north_robot),
        ):
            click = self.grasp_actor(
                bell,
                arm,
                pre_grasp_dis=0.10,
                grasp_dis=0.10,
                contact_point_id=0,
                robot=robot,
            )
            if click is None or not click[2]:
                self.plan_success = False
                return self.info
            self.move(click, robot=robot)
            if not self.plan_success:
                return self.info
            self.move(
                self.move_by_displacement(
                    arm, z=-0.045, move_axis="world", robot=robot
                ),
                robot=robot,
            )
            if not self.plan_success:
                return self.info
            # Record each click before the gripper retreats from the bell.
            self.check_success()
            self.move(
                self.move_by_displacement(
                    arm, z=0.045, move_axis="world", robot=robot
                ),
                robot=robot,
            )
            if not self.plan_success:
                return self.info

        self.info["info"] = {
            "{A}": f"050_bell/base{self.bell_model_id}",
            "{B}": f"050_bell/base{self.bell_model_id}",
            "{a}": str(arm),
            "{b}": str(arm),
        }
        return self.info

    def check_success(self):
        """Retain each click after retreat using Base_Task contact queries."""
        for actor, robot, point_ids, flag in (
            (self.south_bell, self.south_robot, (0,), "south_clicked"),
            (self.north_bell, self.north_robot, (0,), "north_clicked"),
        ):
            if getattr(self, flag):
                continue
            targets = [
                np.asarray(actor.get_contact_point(point_id)[:3], dtype=float)
                for point_id in point_ids
            ]
            clicked = any(
                np.all(np.abs(np.asarray(position)[:2] - target[:2]) < 0.035)
                and abs(np.asarray(position)[2] - target[2]) < 0.04
                for position in self.get_gripper_actor_contact_position(
                    actor.get_name(), robot=robot
                )
                for target in targets
            )
            setattr(self, flag, clicked)
        return bool(self.south_clicked and self.north_clicked)


__all__ = ["click_bell"]
