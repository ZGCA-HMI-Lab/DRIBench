"""North bell click followed by a south left-to-right block handover."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor, create_box


class handover_block(Base_Task):
    """North rings a bell; south hands a red block over and places it."""

    def setup_demo(self, **kwargs):
        self.bell_model_id = int(kwargs.get("bell_model_id", 0))
        if self.bell_model_id not in (0, 1):
            raise ValueError("bell_model_id must be 0 or 1")
        self.north_bell_clicked = False
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create a north bell and a south block with a random right platform."""
        # Actor helpers add table_z_bias to the supplied nominal coordinates.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        block_half_size = (0.03, 0.03, 0.10)
        target_half_size = (0.05, 0.05, 0.077)
        # Keep the original block sampling before any new random draws.
        south_block_xy = [
            float(np.random.uniform(-0.14, -0.11)),
            float(np.random.uniform(-0.11, -0.085)),
        ]
        south_target_xy = [
            float(np.random.uniform(0.11, 0.14)),
            float(np.random.uniform(-0.11, -0.085)),
        ]
        bell_xy = [0.05, 0.18]
        self.south_block = create_box(
            scene=self,
            pose=sapien.Pose(
                [*south_block_xy, table_z + block_half_size[2]],
                [0.981, 0.0, 0.0, 0.195],
            ),
            half_size=block_half_size,
            color=(1.0, 0.0, 0.0),
            name="south_block",
            boxtype="long",
            is_static=False,
        )
        self.south_block.set_mass(0.03)
        self.south_target = create_box(
            scene=self,
            pose=sapien.Pose([*south_target_xy, table_z + target_half_size[2]]),
            half_size=target_half_size,
            color=(0.0, 0.0, 1.0),
            name="south_block_target",
            is_static=True,
        )
        self.north_bell = create_actor(
            scene=self,
            pose=sapien.Pose([*bell_xy, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="050_bell",
            model_id=self.bell_model_id,
            convex=True,
            is_static=True,
        )
        self.north_bell.set_name("north_bell")
        for actor, padding in (
            (self.south_block, 0.06),
            (self.south_target, 0.06),
            (self.north_bell, 0.05),
        ):
            self.add_prohibit_area(actor, padding=padding)

        handover_z = float(self.south_target.get_functional_point(1, "pose").p[2]) + 0.04
        self.south_middle_pose = sapien.Pose(
            [0.0, 0.0, handover_z], [0.0, 1.0, 0.0, 0.0]
        )
        self.layout_xy = {
            "south_block": south_block_xy,
            "south_target": south_target_xy,
            "north_bell": bell_xy,
        }

    def _after_simulation_step(self):
        """Latch the bell contact event during demos, trajectory replay and policies."""
        if getattr(self, "north_bell_clicked", False) or not hasattr(self, "north_bell"):
            return
        target = np.asarray(self.north_bell.get_contact_point(0)[:3], dtype=float)
        self.north_bell_clicked = any(
            np.all(np.abs(np.asarray(position)[:2] - target[:2]) < 0.035)
            and abs(float(np.asarray(position)[2] - target[2])) < 0.04
            for position in self.get_gripper_actor_contact_position(
                self.north_bell.get_name(), robot=self.north_robot
            )
        )

    def play_once(self):
        """Finish the north bell click before starting the south handover."""
        self.info["info"] = {
            "{A}": f"050_bell/base{self.bell_model_id}",
            "{B}": "long red block",
            "{C}": "south blue target",
            "{a}": "left arm",
            "{b}": "left arm",
            "{c}": "right arm",
        }
        robot = self.north_robot
        self.move(
            self.grasp_actor(
                self.north_bell,
                "left",
                pre_grasp_dis=0.10,
                grasp_dis=0.10,
                contact_point_id=0,
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement("left", z=-0.045, move_axis="world", robot=robot),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self._after_simulation_step()
        self.move(
            self.move_by_displacement("left", z=0.045, move_axis="world", robot=robot),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(self.back_to_origin("left", robot=robot), robot=robot)
        if not self.plan_success or not self.north_bell_clicked:
            return self.info

        robot = self.south_robot
        block, target = self.south_block, self.south_target
        middle_pose = self.south_middle_pose
        grasp_arm, place_arm = "left", "right"
        self.move(
            self.grasp_actor(
                block,
                grasp_arm,
                pre_grasp_dis=0.07,
                grasp_dis=0.03,
                contact_point_id=[0, 1, 2, 3],
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.move_by_displacement(
                grasp_arm,
                z=0.10,
                move_axis="world",
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.place_actor(
                block,
                grasp_arm,
                target_pose=middle_pose,
                functional_point_id=0,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
                robot=robot,
                constrain="free",
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.grasp_actor(
                block,
                place_arm,
                pre_grasp_dis=0.10,
                grasp_dis=0.05,
                # Leave wrist-camera clearance when grasping the lower end.
                contact_point_id=4,
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.open_gripper(grasp_arm, robot=robot),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                grasp_arm,
                z=0.10,
                move_axis="arm",
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.back_to_origin(grasp_arm, robot=robot),
            robot=robot,
        )
        if not self.plan_success:
            return self.info

        self.move(
            self.place_actor(
                block,
                place_arm,
                target_pose=target.get_functional_point(1, "pose"),
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.0,
                pre_dis_axis="fp",
                constrain="free",
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self._robot_delay(robot, 40)

        return self.info

    def check_success(self):
        """Require a recorded bell click and the released block resting on its target."""
        self._after_simulation_step()
        if not (self.north_bell_clicked and self.south_robot.is_right_gripper_open()):
            return False
        block_bottom = np.asarray(
            self.south_block.get_functional_point(0, "pose").p, dtype=float
        )
        target_top = np.asarray(
            self.south_target.get_functional_point(1, "pose").p, dtype=float
        )
        return bool(
            np.all(np.abs(block_bottom[:2] - target_top[:2]) < 0.05)
            and abs(float(block_bottom[2] - target_top[2])) < 0.015
            and self.check_actors_contact(
                self.south_block.get_name(), self.south_target.get_name()
            )
        )
