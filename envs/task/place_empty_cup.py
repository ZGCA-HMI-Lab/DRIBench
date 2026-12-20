"""Dual-robot empty-cup placement task."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor


class place_empty_cup(Base_Task):
    """South and north robots each place an empty cup on a coaster."""

    CUP_MODEL_ID = 0
    COASTER_MODEL_ID = 0

    def setup_demo(self, **kwargs):
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create two isolated cup/coaster pairs on the shared tabletop."""
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        south_cup_xy = [
            float(np.random.uniform(-0.14, -0.11)),
            float(np.random.uniform(-0.11, -0.085)),
        ]
        north_cup_xy = [
            float(np.random.uniform(0.10, 0.14)),
            float(np.random.uniform(0.085, 0.11)),
        ]
        south_coaster_xy = [
            float(np.random.uniform(-0.015, 0.015)),
            float(np.random.uniform(-0.180, -0.170)),
        ]
        north_coaster_xy = [
            float(np.random.uniform(-0.015, 0.015)),
            float(np.random.uniform(0.170, 0.180)),
        ]
        upright_orientation = [0.5, 0.5, 0.5, 0.5]

        for attribute, name, xy, model, model_id, is_static in (
            ("south_cup", "south_empty_cup", south_cup_xy, "021_cup", self.CUP_MODEL_ID, False),
            ("north_cup", "north_empty_cup", north_cup_xy, "021_cup", self.CUP_MODEL_ID, False),
            ("south_coaster", "south_coaster", south_coaster_xy, "019_coaster", self.COASTER_MODEL_ID, True),
            ("north_coaster", "north_coaster", north_coaster_xy, "019_coaster", self.COASTER_MODEL_ID, True),
        ):
            actor = create_actor(
                scene=self,
                pose=sapien.Pose([*xy, table_z], upright_orientation),
                modelname=model,
                model_id=model_id,
                convex=True,
                is_static=is_static,
            )
            actor.set_name(name)
            if not is_static:
                actor.set_mass(0.05)
            setattr(self, attribute, actor)

        for cup in (self.south_cup, self.north_cup):
            self.add_prohibit_area(cup, padding=0.05)
        for coaster in (self.south_coaster, self.north_coaster):
            self.add_prohibit_area(coaster, padding=0.08)

        # Align the cup-bottom functional point with the center of the
        # corresponding coaster's top surface.
        self.south_target_pose = self.south_coaster.get_functional_point(
            0, "list"
        )
        self.north_target_pose = self.north_coaster.get_functional_point(
            0, "list"
        )
        self.layout_xy = {
            "south_cup": south_cup_xy,
            "south_coaster": south_coaster_xy,
            "north_cup": north_cup_xy,
            "north_coaster": north_coaster_xy,
        }

        # Negative X for the south robot and positive X for the oppositely
        # facing north robot map to the same physical arm side.
        self.south_arm = "left"
        self.north_arm = "left"

    def play_once(self):
        """Place the south cup first, followed by the north cup."""
        for cup, target_pose, arm, robot in (
            (self.south_cup, self.south_target_pose, self.south_arm, self.south_robot),
            (self.north_cup, self.north_target_pose, self.north_arm, self.north_robot),
        ):
            grasp = self.grasp_actor(
                cup,
                arm,
                pre_grasp_dis=0.05,
                grasp_dis=0.0,
                contact_point_id=2,
                robot=robot,
            )
            self.move(grasp, robot=robot)
            if not self.plan_success:
                return self.info

            self.move(
                self.move_by_displacement(
                    arm,
                    z=0.08,
                    move_axis="world",
                    robot=robot,
                ),
                robot=robot,
            )
            if not self.plan_success:
                return self.info

            place = self.place_actor(
                cup,
                arm,
                target_pose=target_pose,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.005,
                is_open=True,
                robot=robot,
                constrain="auto",
            )
            self.move(place, robot=robot)
            self._robot_delay(robot, 40)
            if not self.plan_success:
                return self.info

        self.info["info"] = {
            "{A}": f"021_cup/base{self.CUP_MODEL_ID}",
            "{B}": f"019_coaster/base{self.COASTER_MODEL_ID}",
            "{C}": f"021_cup/base{self.CUP_MODEL_ID}",
            "{D}": f"019_coaster/base{self.COASTER_MODEL_ID}",
            "{a}": self.south_arm,
            "{b}": self.north_arm,
        }
        return self.info

    def check_success(self):
        for cup, coaster in (
            (self.south_cup, self.south_coaster),
            (self.north_cup, self.north_coaster),
        ):
            cup_bottom = np.asarray(cup.get_functional_point(0, "pose").p, dtype=float)
            coaster_center = np.asarray(coaster.get_functional_point(0, "pose").p, dtype=float)
            if not (
                np.linalg.norm(cup_bottom[:2] - coaster_center[:2]) < 0.035
                and abs(float(cup_bottom[2] - coaster_center[2])) < 0.015
            ):
                return False
        return bool(
            self.south_robot.is_left_gripper_open()
            and self.north_robot.is_left_gripper_open()
        )


__all__ = ["place_empty_cup"]
