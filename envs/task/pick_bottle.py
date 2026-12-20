"""Minimal south/north dual-robot bottle-picking task."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor


class pick_bottle(Base_Task):
    """South robot picks a bottle and north robot picks a mouse."""

    def setup_demo(self, **kwargs):
        self._requested_bottle_model_id = kwargs.get("bottle_model_id")
        self._requested_mouse_model_id = kwargs.get("mouse_model_id")
        # Keep the two objects in disjoint outer workspaces.  This leaves a
        # clear corridor in both x and y for the two independent approaches.
        self.bottle_x_range = tuple(kwargs.get("bottle_x_range", (-0.14, -0.11)))
        self.bottle_y_range = tuple(kwargs.get("bottle_y_range", (-0.11, -0.085)))
        self.mouse_x_range = tuple(kwargs.get("mouse_x_range", (0.10, 0.15)))
        self.mouse_y_range = tuple(kwargs.get("mouse_y_range", (0.08, 0.12)))
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor creation adds table_z_bias, so supply the unbiased table height.
        # Keep the original 2 mm startup clearance for both objects.
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        bottle_z = table_z + 0.002
        mouse_z = table_z + 0.002
        # Sample seed-reproducible XY positions directly.
        bottle_xy = np.array([
            np.random.uniform(*self.bottle_x_range),
            np.random.uniform(*self.bottle_y_range),
        ])
        mouse_xy = np.array([
            np.random.uniform(*self.mouse_x_range),
            np.random.uniform(*self.mouse_y_range),
        ])
        while np.linalg.norm(bottle_xy - mouse_xy) < 0.03:
            mouse_xy = np.array([
                np.random.uniform(*self.mouse_x_range),
                np.random.uniform(*self.mouse_y_range),
            ])
        # Select each object's visual/collision variant independently.  The
        # episode seed makes this choice reproducible for a given seed.
        self.bottle_model_id = (
            int(self._requested_bottle_model_id)
            if self._requested_bottle_model_id is not None
            # Models 2 and 4 passed the sustained-lift validation throughout
            # the isolated south workspace.
            else int(np.random.choice([2, 4]))
        )
        self.mouse_model_id = (
            int(self._requested_mouse_model_id)
            if self._requested_mouse_model_id is not None
            # Model 2 slips from this task's side grasp during a sustained
            # lift; models 0 and 1 passed the long-hold validation.
            else int(np.random.choice([0, 1]))
        )
        self.bottle = create_actor(
            scene=self,
            pose=sapien.Pose([bottle_xy[0], bottle_xy[1], bottle_z], [0.66, 0.66, -0.25, -0.25]),
            modelname="001_bottle",
            model_id=self.bottle_model_id,
            convex=True,
            is_static=False,
        )
        self.bottle.set_name("bottle")
        self.bottle.set_mass(0.01)

        self.mouse = create_actor(
            scene=self,
            # Keep the mouse in the independently validated north workspace.
            pose=sapien.Pose([mouse_xy[0], mouse_xy[1], mouse_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="047_mouse",
            model_id=self.mouse_model_id,
            convex=True,
            is_static=False,
        )
        self.mouse.set_name("mouse")
        self.mouse.set_mass(0.05)

        self.add_prohibit_area(self.bottle, padding=0.04)
        self.add_prohibit_area(self.mouse, padding=0.04)
        self.bottle_start_z = float(self.bottle.get_pose().p[2])
        self.mouse_start_z = float(self.mouse.get_pose().p[2])

        # Both robots use the same physical arm side.  Select that side
        # according to the relative x positions of the two objects.
        self.pick_arm = (
            "left"
            if self.bottle.get_pose().p[0] < self.mouse.get_pose().p[0]
            else "right"
        )
        self.south_arm = self.pick_arm
        self.north_arm = self.pick_arm

    def play_once(self):
        south_grasp = self.grasp_actor(
            self.bottle, self.south_arm, pre_grasp_dis=0.1,
            robot=self.south_robot,
        )
        north_grasp = self.grasp_actor(
            self.mouse, self.north_arm, pre_grasp_dis=0.02, grasp_dis=0.02,
            robot=self.north_robot,
        )
        self.move(south_grasp, robot=self.south_robot)
        self.move(north_grasp, robot=self.north_robot)

        south_lift = self.move_by_displacement(
            self.south_arm, z=0.12, move_axis="world", robot=self.south_robot
        )
        north_lift = self.move_by_displacement(
            self.north_arm, z=0.12, move_axis="world", robot=self.north_robot
        )
        self.move(south_lift, robot=self.south_robot)
        self.move(north_lift, robot=self.north_robot)

        self._robot_delay(self.south_robot, 100)
        self._robot_delay(self.north_robot, 100)
        self.info["info"] = {
            "{A}": f"001_bottle/base{self.bottle_model_id}",
            "{B}": f"047_mouse/base{self.mouse_model_id}",
        }
        return self.info

    def check_success(self):
        bottle_z = float(self.bottle.get_pose().p[2])
        mouse_z = float(self.mouse.get_pose().p[2])
        return (
            bottle_z > self.bottle_start_z + 0.08
            and mouse_z > self.mouse_start_z + 0.08
        )


