"""Dual-robot mouse-to-pad placement task."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor, create_box


class place_mouse_pad(Base_Task):
    """South and north robots each place one mouse on a colored pad."""

    PAD_COLORS = {
        "Red": (1.0, 0.0, 0.0),
        "Green": (0.0, 1.0, 0.0),
        "Blue": (0.0, 0.0, 1.0),
        "Yellow": (1.0, 1.0, 0.0),
        "Cyan": (0.0, 1.0, 1.0),
        "Magenta": (1.0, 0.0, 1.0),
        "Black": (0.0, 0.0, 0.0),
        "Gray": (0.5, 0.5, 0.5),
    }

    def setup_demo(self, **kwargs):
        self._requested_south_mouse_model_id = kwargs.get(
            "south_mouse_model_id"
        )
        self._requested_north_mouse_model_id = kwargs.get(
            "north_mouse_model_id"
        )
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create two isolated mouse/pad pairs on the shortened tabletop."""
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        mouse_z = table_z + 0.002
        south_mouse_xy = [
            float(np.random.uniform(-0.14, -0.11)),
            float(np.random.uniform(-0.11, -0.085)),
        ]
        north_mouse_xy = [
            float(np.random.uniform(0.10, 0.15)),
            float(np.random.uniform(0.08, 0.12)),
        ]
        south_pad_xy = [
            float(np.random.uniform(-0.015, 0.015)),
            float(np.random.uniform(-0.180, -0.170)),
        ]
        north_pad_xy = [
            float(np.random.uniform(-0.015, 0.015)),
            float(np.random.uniform(0.170, 0.180)),
        ]

        # Models 0 and 1 have stable sustained grasps in the validated mouse
        # workspace.  Explicit setup arguments can still request model 2.
        default_model_ids = np.random.permutation([0, 1])
        for index, side in enumerate(("south", "north")):
            requested = getattr(self, f"_requested_{side}_mouse_model_id")
            model_id = int(default_model_ids[index]) if requested is None else int(requested)
            if model_id not in (0, 1, 2):
                raise ValueError(f"{side}_mouse_model_id must be one of (0, 1, 2), got {model_id}")
            setattr(self, f"{side}_mouse_id", model_id)

        mouse_orientation = [0.5, 0.5, 0.5, 0.5]
        self.south_mouse = create_actor(
            scene=self,
            pose=sapien.Pose([*south_mouse_xy, mouse_z], mouse_orientation),
            modelname="047_mouse",
            model_id=self.south_mouse_id,
            convex=True,
            is_static=False,
        )
        self.south_mouse.set_name("south_mouse")
        self.south_mouse.set_mass(0.05)

        self.north_mouse = create_actor(
            scene=self,
            pose=sapien.Pose([*north_mouse_xy, mouse_z], mouse_orientation),
            modelname="047_mouse",
            model_id=self.north_mouse_id,
            convex=True,
            is_static=False,
        )
        self.north_mouse.set_name("north_mouse")
        self.north_mouse.set_mass(0.05)

        color_names = tuple(self.PAD_COLORS)
        self.south_color_name = str(np.random.choice(color_names))
        self.north_color_name = str(np.random.choice(color_names))
        pad_half_size = [0.035, 0.065, 0.0005]
        self.south_pad = create_box(
            scene=self,
            pose=sapien.Pose([*south_pad_xy, table_z]),
            half_size=pad_half_size,
            color=self.PAD_COLORS[self.south_color_name],
            name="south_mouse_pad",
            is_static=True,
        )
        self.north_pad = create_box(
            scene=self,
            pose=sapien.Pose([*north_pad_xy, table_z]),
            half_size=pad_half_size,
            color=self.PAD_COLORS[self.north_color_name],
            name="north_mouse_pad",
            is_static=True,
        )

        for actor in (self.south_mouse, self.north_mouse):
            self.add_prohibit_area(actor, padding=0.03)
        for actor in (self.south_pad, self.north_pad):
            self.add_prohibit_area(actor, padding=0.08)

        self.south_target_pose = (
            self.south_pad.get_pose().p.tolist() + [0.0, 0.0, 0.0, 1.0]
        )
        self.north_target_pose = (
            self.north_pad.get_pose().p.tolist() + [0.0, 0.0, 0.0, 1.0]
        )
        self.layout_xy = {
            "south_mouse": south_mouse_xy,
            "south_pad": south_pad_xy,
            "north_mouse": north_mouse_xy,
            "north_pad": north_pad_xy,
        }
        # The north robot faces the opposite direction, so positive world X
        # maps to the same facade-side arm as negative X for the south robot.
        self.south_arm = "left"
        self.north_arm = "left"

    def play_once(self):
        """Place the south mouse first, followed by the north mouse."""
        for mouse, pad_target, arm, robot in (
            (self.south_mouse, self.south_target_pose, self.south_arm, self.south_robot),
            (self.north_mouse, self.north_target_pose, self.north_arm, self.north_robot),
        ):
            grasp = self.grasp_actor(
                mouse,
                arm,
                pre_grasp_dis=0.02,
                grasp_dis=0.02,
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
                mouse,
                arm,
                target_pose=pad_target,
                pre_dis=0.07,
                dis=0.005,
                is_open=True,
                robot=robot,
                constrain="align",
            )
            self.move(place, robot=robot)
            self._robot_delay(robot, 30)
            if not self.plan_success:
                return self.info

        self.info["info"] = {
            "{A}": f"047_mouse/base{self.south_mouse_id}",
            "{B}": self.south_color_name,
            "{C}": f"047_mouse/base{self.north_mouse_id}",
            "{D}": self.north_color_name,
            "{a}": self.south_arm,
            "{b}": self.north_arm,
        }
        return self.info

    def check_success(self):
        for mouse, pad in (
            (self.south_mouse, self.south_pad),
            (self.north_mouse, self.north_pad),
        ):
            mouse_pose = mouse.get_pose()
            mouse_position = np.asarray(mouse_pose.p, dtype=float)
            pad_position = np.asarray(pad.get_pose().p, dtype=float)
            mouse_quaternion = np.abs(
                np.asarray(mouse_pose.q, dtype=float)
            )
            aligned = (
                abs(mouse_quaternion[2] * mouse_quaternion[3] - 0.49) < 0.02
                or abs(mouse_quaternion[0] * mouse_quaternion[1] - 0.49) < 0.02
            )
            centered = np.all(
                np.abs(mouse_position[:2] - pad_position[:2]) < [0.025, 0.020]
            )
            if not (centered and aligned):
                return False
        return bool(
            self.south_robot.is_left_gripper_open()
            and self.north_robot.is_left_gripper_open()
        )


__all__ = ["place_mouse_pad"]
