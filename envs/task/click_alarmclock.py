"""Dual-robot alarm-clock and mouse clicking task."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import ArmTag, create_actor


class click_alarmclock(Base_Task):
    """Click an alarm clock with the south robot and a mouse with the north robot."""

    def setup_demo(self, **kwargs):
        self._requested_alarmclock_model_id = kwargs.get("alarmclock_model_id")
        self._requested_mouse_model_id = kwargs.get("mouse_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create the two fixed, separated tabletop actors.

        The supplied z coordinate is deliberately the local tabletop height;
        ``create_actor`` applies ``table_z_bias`` through ``preprocess``.
        """
        table_z = float(self.table.get_pose().p[2] - self.table_z_bias) + 0.001
        object_regions = (
            ((-0.15, -0.05), (-0.08, 0.08)),
            ((0.05, 0.15), (-0.08, 0.08)),
        )
        alarm_region_id = int(np.random.randint(len(object_regions)))
        mouse_region_id = 1 - alarm_region_id
        alarm_x_range, alarm_y_range = object_regions[alarm_region_id]
        mouse_x_range, mouse_y_range = object_regions[mouse_region_id]
        alarmclock_xy = [
            float(np.random.uniform(*alarm_x_range)),
            float(np.random.uniform(*alarm_y_range)),
        ]
        mouse_xy = [
            float(np.random.uniform(*mouse_x_range)),
            float(np.random.uniform(*mouse_y_range)),
        ]

        alarmclock_model_ids = (1, 2, 3)
        mouse_model_ids = (0, 1, 2)
        if self._requested_alarmclock_model_id is None:
            self.alarmclock_model_id = int(np.random.choice(alarmclock_model_ids))
        else:
            self.alarmclock_model_id = int(self._requested_alarmclock_model_id)
            if self.alarmclock_model_id not in alarmclock_model_ids:
                raise ValueError(
                    "alarmclock_model_id must be one of "
                    f"{alarmclock_model_ids}, got {self.alarmclock_model_id}"
                )
        if self._requested_mouse_model_id is None:
            self.mouse_model_id = int(np.random.choice(mouse_model_ids))
        else:
            self.mouse_model_id = int(self._requested_mouse_model_id)
            if self.mouse_model_id not in mouse_model_ids:
                raise ValueError(
                    f"mouse_model_id must be one of {mouse_model_ids}, "
                    f"got {self.mouse_model_id}"
                )
        self.alarmclock = create_actor(
            scene=self,
            pose=sapien.Pose(
                [alarmclock_xy[0], alarmclock_xy[1], table_z],
                [0.5, 0.5, 0.5, 0.5],
            ),
            modelname="046_alarm-clock",
            model_id=self.alarmclock_model_id,
            convex=True,
            is_static=True,
        )
        self.alarmclock.set_name("alarmclock")

        self.mouse = create_actor(
            scene=self,
            pose=sapien.Pose(
                [mouse_xy[0], mouse_xy[1], table_z],
                [0.5, 0.5, 0.5, 0.5],
            ),
            modelname="047_mouse",
            model_id=self.mouse_model_id,
            convex=True,
            is_static=False,
        )
        self.mouse.set_name("mouse")
        self.mouse.set_mass(0.05)

        self.add_prohibit_area(self.alarmclock, padding=0.05)
        self.add_prohibit_area(self.mouse, padding=0.05)
        self.alarmclock_xy = np.asarray(alarmclock_xy, dtype=float)
        self.mouse_xy = np.asarray(mouse_xy, dtype=float)
        self.alarm_clicked = False
        self.mouse_clicked = False

    def play_once(self):
        """Click the alarm clock, then the mouse, retaining both contact events."""
        # The opposing robots use the same arm label for these separated regions.
        use_left_arm = self.alarmclock.get_pose().p[0] < self.mouse.get_pose().p[0]
        arm = ArmTag("left" if use_left_arm else "right")
        clicks = (
            (self.alarmclock, self.south_robot, 0, 0.065),
            (self.mouse, self.north_robot, None, 0.045),
        )
        for actor, robot, contact_point_id, press_distance in clicks:
            click = self.grasp_actor(
                actor,
                arm,
                pre_grasp_dis=0.10,
                grasp_dis=0.10,
                contact_point_id=contact_point_id,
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
                    arm, z=-press_distance, move_axis="world", robot=robot
                ),
                robot=robot,
            )
            if not self.plan_success:
                return self.info
            # Record contact before retreating; check_success retains each event.
            self.check_success()
            self.move(
                self.move_by_displacement(
                    arm, z=press_distance, move_axis="world", robot=robot
                ),
                robot=robot,
            )
            if not self.plan_success:
                return self.info

        self.info["info"] = {
            "{A}": f"046_alarm-clock/base{self.alarmclock_model_id}",
            "{B}": f"047_mouse/base{self.mouse_model_id}",
            "{a}": str(arm),
            "{b}": str(arm),
        }
        return self.info

    def check_success(self):
        """Retain each click after retreat using Base_Task contact queries."""
        for actor, robot, point_ids, flag in (
            (self.alarmclock, self.south_robot, (0,), "alarm_clicked"),
            (self.mouse, self.north_robot,
             tuple(point_id for point_id, _ in self.mouse.iter_contact_points()),
             "mouse_clicked"),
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
        return bool(self.alarm_clicked and self.mouse_clicked)
