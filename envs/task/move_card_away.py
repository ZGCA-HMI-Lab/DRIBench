"""North robot presses a stapler while the south robot moves playing cards away."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import ArmTag, create_actor, rand_pose


class move_card_away(Base_Task):
    """Independent north stapler press and south playing-card displacement."""

    def setup_demo(self, **kwargs):
        self._requested_stapler_model_id = kwargs.get("stapler_model_id")
        self._requested_playingcards_model_id = kwargs.get("playingcards_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        table_x, table_y = self.table_xy_bias
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        stapler_model_ids = tuple(range(7))
        stapler_x_range, stapler_y_range = (-0.15, -0.05), (0.13, 0.18)
        card_x_range, card_y_range = (-0.14, 0.14), (-0.20, -0.08)
        if self._requested_stapler_model_id is None:
            self.stapler_model_id = int(np.random.choice(stapler_model_ids))
        else:
            self.stapler_model_id = int(self._requested_stapler_model_id)
            if self.stapler_model_id not in stapler_model_ids:
                raise ValueError(
                    f"stapler_model_id must be one of {stapler_model_ids}, "
                    f"got {self.stapler_model_id}"
                )
        if self._requested_playingcards_model_id is None:
            self.playingcards_model_id = int(np.random.choice((0, 1, 2)))
        else:
            self.playingcards_model_id = int(self._requested_playingcards_model_id)
            if self.playingcards_model_id not in (0, 1, 2):
                raise ValueError("playingcards_model_id must be one of (0, 1, 2)")
        # Keep the singular attribute used by the original single-robot task.
        self.playingcards_id = self.playingcards_model_id

        self.stapler = create_actor(
            scene=self,
            pose=sapien.Pose(
                [
                    table_x + float(np.random.uniform(*stapler_x_range)),
                    table_y + float(np.random.uniform(*stapler_y_range)),
                    table_z,
                ],
                [0.5, 0.5, 0.5, 0.5],
            ),
            modelname="048_stapler",
            convex=True,
            model_id=self.stapler_model_id,
            is_static=True,
        )
        self.stapler.set_name("north_stapler")

        # Keep the card clearly in the south workspace and away from x=0,
        # where the arm choice becomes ambiguous.
        card_pose = None
        while card_pose is None or abs(card_pose.p[0] - table_x) < 0.05:
            # Match move_playingcard_away's grasp geometry: the card uses its
            # original randomized yaw and quaternion rather than a fixed pose.
            card_pose = rand_pose(
                xlim=[table_x + card_x_range[0], table_x + card_x_range[1]],
                ylim=[table_y + card_y_range[0], table_y + card_y_range[1]],
                zlim=[table_z],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )
        self.playingcards = create_actor(
            scene=self,
            pose=card_pose,
            modelname="081_playingcards",
            convex=True,
            model_id=self.playingcards_model_id,
        )
        self.playingcards.set_name("south_playingcards")

        self.add_prohibit_area(self.stapler, padding=0.05)
        self.add_prohibit_area(self.playingcards, padding=0.10)
        self.north_arm = ArmTag("left" if self.stapler.get_pose().p[0] >= table_x else "right")
        self.south_arm = ArmTag(
            "right" if self.playingcards.get_pose().p[0] > table_x else "left"
        )
        self.stapler_pressed = False
        self.playingcards_moved = False

    def play_once(self):
        robot = self.north_robot
        grasp = self.grasp_actor(
            self.stapler,
            arm_tag=self.north_arm,
            pre_grasp_dis=0.10,
            grasp_dis=0.10,
            contact_point_id=2,
            robot=robot,
        )
        if grasp is None or not grasp[2]:
            self.plan_success = False
            return self.info
        self.move(grasp, robot=robot)
        self.move(self.close_gripper(self.north_arm, robot=robot), robot=robot)
        if not self.plan_success:
            return self.info
        press = self.grasp_actor(
            self.stapler,
            arm_tag=self.north_arm,
            pre_grasp_dis=0.02,
            grasp_dis=0.02,
            contact_point_id=2,
            robot=robot,
        )
        if press is None or not press[2]:
            self.plan_success = False
            return self.info
        self.move(press, robot=robot)
        self.check_success()

        robot = self.south_robot
        displacement = 0.30 if self.south_arm == "right" else -0.30
        grasp = self.grasp_actor(
            self.playingcards,
            arm_tag=self.south_arm,
            pre_grasp_dis=0.10,
            # The playing-card contact frame is below the south robot's
            # constrained IK envelope at 0.01 m.  0.04 m keeps the same
            # pre-grasp trajectory while making the vertical descent
            # plannable for the dual-robot south arm.
            grasp_dis=0.04,
            robot=robot,
        )
        if grasp is None or not grasp[2]:
            self.plan_success = False
            return self.info
        self.move(grasp, robot=robot)
        self.move(
            self.move_by_displacement(
                self.south_arm, x=displacement, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        self.move(self.open_gripper(self.south_arm, robot=robot), robot=robot)
        self.check_success()

        self.info["info"] = {
            "{A}": f"048_stapler/base{self.stapler_model_id}",
            "{a}": str(self.north_arm),
            "{B}": f"081_playingcards/base{self.playingcards_model_id}",
            "{b}": str(self.south_arm),
        }
        return self.info

    def check_success(self):
        if not self.stapler_pressed:
            target = np.asarray(self.stapler.get_contact_point(2)[:3], dtype=float)
            self.stapler_pressed = any(
                np.all(np.abs(np.asarray(p)[:2] - target[:2]) < [0.03, 0.03])
                and abs(np.asarray(p)[2] - target[2]) < 0.03
                for p in self.get_gripper_actor_contact_position(
                    self.stapler.get_name(), robot=self.north_robot
                )
            )
        self.playingcards_moved = (
            abs(self.playingcards.get_pose().p[0] - self.table_xy_bias[0]) > 0.23
            and self.south_robot.is_left_gripper_open()
            and self.south_robot.is_right_gripper_open()
        )
        return bool(self.stapler_pressed and self.playingcards_moved)

