"""South dual-arm pot lifting with an independent north bell click."""

import numpy as np
import sapien
import transforms3d as t3d

from .base_task import Base_Task
from ..utils import create_actor, rand_create_sapien_urdf_obj


class lift_pot(Base_Task):
    """South lifts a pot by both handles; north independently clicks a bell."""

    def setup_demo(self, **kwargs):
        self._requested_pot_model_id = kwargs.get("pot_model_id")
        self._requested_bell_model_id = kwargs.get("bell_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        for name in ("pot", "bell"):
            requested = getattr(self, f"_requested_{name}_model_id")
            model_id = 0 if requested is None else int(requested)
            if model_id not in (0, 1):
                raise ValueError(f"{name}_model_id must be one of (0, 1), got {model_id}")
            setattr(self, f"{name}_model_id", model_id)

        pot_xy = [
            float(np.random.uniform(-0.01, 0.01)),
            float(np.random.uniform(-0.11, -0.09)),
        ]
        self.pot = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="060_kitchenpot",
            modelid=self.pot_model_id,
            xlim=[pot_xy[0], pot_xy[0]],
            ylim=[pot_xy[1], pot_xy[1]],
            zlim=[table_z],
            rotate_rand=False,
            qpos=[0.704141, 0.0, 0.0, 0.71006],
        )
        self.pot.set_name("south_kitchen_pot")

        bell_xy = [
            float(np.random.uniform(0.08, 0.12)),
            float(np.random.uniform(0.14, 0.17)),
        ]
        self.north_bell = create_actor(
            scene=self,
            pose=sapien.Pose(
                [bell_xy[0], bell_xy[1], table_z],
                [0.5, 0.5, 0.5, 0.5],
            ),
            modelname="050_bell",
            model_id=self.bell_model_id,
            convex=True,
            is_static=True,
        )
        self.north_bell.set_name("north_bell")

        self.add_prohibit_area(self.pot, padding=0.08)
        self.add_prohibit_area(self.north_bell, padding=0.05)
        self.pot_initial_z = float(self.pot.get_pose().p[2])
        self.layout_xy = {
            "south_pot": pot_xy,
            "north_bell": bell_xy,
        }
        self.north_bell_clicked = False

    def play_once(self):
        robot = self.south_robot

        # Narrow both grippers before approaching the two opposing handles,
        # matching the validated single-robot lift_pot demonstration.
        self.move(
            self.close_gripper("left", pos=0.5, robot=robot),
            self.close_gripper("right", pos=0.5, robot=robot),
            robot=robot,
        )

        left_grasp = self.grasp_actor(
            self.pot,
            "left",
            pre_grasp_dis=0.035,
            contact_point_id=0,
            robot=robot,
        )
        right_grasp = self.grasp_actor(
            self.pot,
            "right",
            pre_grasp_dis=0.035,
            contact_point_id=1,
            robot=robot,
        )
        self.move(left_grasp, right_grasp, robot=robot)
        if not self.plan_success:
            return self.info

        self.move(
            self.move_by_displacement(
                "left", z=0.10, move_axis="world", robot=robot
            ),
            self.move_by_displacement(
                "right", z=0.10, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        self._robot_delay(robot, 60)
        if not self.plan_success:
            return self.info

        arm = "left"
        self.move(
            self.grasp_actor(
                self.north_bell,
                arm,
                pre_grasp_dis=0.10,
                grasp_dis=0.10,
                contact_point_id=0,
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.move_by_displacement(
                arm,
                z=-0.045,
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.check_success()
        self.move(
            self.move_by_displacement(
                arm,
                z=0.045,
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info

        self.info["info"] = {
            "{A}": f"060_kitchenpot/base{self.pot_model_id}",
            "{B}": f"050_bell/base{self.bell_model_id}",
            "{a}": "south left and right arms",
            "{b}": "north left arm",
        }
        return self.info

    def check_success(self):
        if not self.north_bell_clicked:
            target = np.asarray(self.north_bell.get_contact_point(0)[:3], dtype=float)
            self.north_bell_clicked = any(
                np.all(np.abs(np.asarray(position)[:2] - target[:2]) < 0.035)
                and abs(np.asarray(position)[2] - target[2]) < 0.04
                for position in self.get_gripper_actor_contact_position(
                    self.north_bell.get_name(), robot=self.north_robot
                )
            )

        pot_pose = self.pot.get_pose()
        pot_upright = (
            t3d.quaternions.quat2mat(pot_pose.q)[:, 2] @ np.array([0, 0, 1])
        )
        pot_lifted = float(pot_pose.p[2]) > self.pot_initial_z + 0.07
        return bool(
            pot_lifted
            and pot_upright > 0.8
            and self.south_robot.is_left_gripper_close()
            and self.south_robot.is_right_gripper_close()
            and self.north_bell_clicked
        )

