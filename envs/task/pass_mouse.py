"""Single-mouse north-to-south tabletop handover task."""

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor


class pass_mouse(Base_Task):
    """North places a mouse on the table; south picks it up afterward."""

    def setup_demo(self, **kwargs):
        self._requested_mouse_model_id = kwargs.get("mouse_model_id")
        fixed_mouse_xy = kwargs.get("fixed_mouse_xy", None)
        self.fixed_mouse_xy = (
            None if fixed_mouse_xy is None else tuple(fixed_mouse_xy)
        )
        requested_x_range = kwargs.get("mouse_x_range")
        self.mouse_x_regions = (
            (tuple(requested_x_range),)
            if requested_x_range is not None
            else ((-0.14, -0.11), (0.11, 0.14))
        )
        self.mouse_y_range = tuple(kwargs.get("mouse_y_range", (0.09, 0.115)))
        handover_xy = kwargs.get("handover_xy", None)
        self.handover_xy = (
            None if handover_xy is None else np.asarray(handover_xy, dtype=np.float64)
        )
        self.handover_y_range = tuple(kwargs.get("handover_y_range", (0.00, 0.03)))
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        if self.fixed_mouse_xy is None:
            mouse_x_range = self.mouse_x_regions[
                int(np.random.randint(len(self.mouse_x_regions)))
            ]
            mouse_xy = np.asarray([
                np.random.uniform(*mouse_x_range),
                np.random.uniform(*self.mouse_y_range),
            ], dtype=np.float64)
        else:
            mouse_xy = np.asarray(self.fixed_mouse_xy, dtype=np.float64)
        if mouse_xy.shape != (2,):
            raise ValueError("fixed_mouse_xy must contain exactly [x, y]")
        if self.handover_xy is None:
            handover_x_range = (-0.08, -0.04) if mouse_xy[0] < 0 else (0.04, 0.08)
            self.handover_xy = np.asarray([
                np.random.uniform(*handover_x_range),
                np.random.uniform(*self.handover_y_range),
            ], dtype=np.float64)
        if self._requested_mouse_model_id is not None:
            self.mouse_model_id = int(self._requested_mouse_model_id)
        elif mouse_xy[0] < 0:
            # Model 0's marked grasp orientation is not reachable by the
            # north robot's right arm throughout the left workspace.
            self.mouse_model_id = 1
        else:
            self.mouse_model_id = int(np.random.choice([0, 1]))
        self.mouse = create_actor(
            scene=self,
            pose=sapien.Pose([float(mouse_xy[0]), float(mouse_xy[1]), 0.743],
                             [0.5, 0.5, 0.5, 0.5]),
            modelname="047_mouse", model_id=self.mouse_model_id,
            convex=True, is_static=False,
        )
        self.mouse.set_name("mouse")
        self.mouse.set_mass(0.05)
        self.add_prohibit_area(self.mouse, padding=0.04)
        self.mouse_xy = mouse_xy.tolist()
        self.mouse_start_z = float(self.mouse.get_pose().p[2])
        self.north_lift_success = False
        self.north_place_success = False
        self.south_clicked = False

    def play_once(self):
        mouse_x = float(self.mouse.get_pose().p[0])
        north_arm = "left" if mouse_x > 0 else "right"
        south_arm = "left" if mouse_x < 0 else "right"
        self.north_arm, self.south_arm = north_arm, south_arm
        print(f"[pass_mouse] mouse_xy={self.mouse.get_pose().p[:2].tolist()}, "
              f"handover_xy={self.handover_xy.tolist()}, model={self.mouse_model_id}, "
              f"north_arm={north_arm}, south_arm={south_arm}", flush=True)

        self.move(self.grasp_actor(
            self.mouse,
            north_arm,
            pre_grasp_dis=0.03,
            grasp_dis=0.02,
            robot=self.north_robot,
        ), robot=self.north_robot)
        print(f"[pass_mouse] north_grasp plan_success={self.plan_success}", flush=True)
        if not self.plan_success:
            return self.info
        current_xy = np.asarray(self.mouse.get_pose().p[:2])
        self.move(self.move_by_displacement(
            north_arm, x=float(self.handover_xy[0] - current_xy[0]),
            y=float(self.handover_xy[1] - current_xy[1]),
            z=0.10,
            move_axis="world", robot=self.north_robot), robot=self.north_robot)
        print(f"[pass_mouse] north_move_above_target "
              f"plan_success={self.plan_success}", flush=True)
        if not self.plan_success:
            return self.info
        self.north_lift_success = self.mouse.get_pose().p[2] > self.mouse_start_z + 0.08
        self.move(self.move_by_displacement(north_arm,
                                            z=self.mouse_start_z - self.mouse.get_pose().p[2],
                                            move_axis="world", robot=self.north_robot),
                  robot=self.north_robot)
        self.move(self.open_gripper(north_arm, robot=self.north_robot), robot=self.north_robot)
        print(f"[pass_mouse] north_release plan_success={self.plan_success}", flush=True)
        self._robot_delay(self.north_robot, 30)
        self.north_place_success = bool(
            self.check_actors_contact("mouse", "table")
            and np.linalg.norm(self.mouse.get_pose().p[:2] - self.handover_xy) < 0.05
        )
        placed_pose = self.mouse.get_pose()
        print(
            f"[pass_mouse] mouse_after_north_release "
            f"position={placed_pose.p.tolist()}, "
            f"quaternion={placed_pose.q.tolist()}, "
            f"target_xy={self.handover_xy.tolist()}, "
            f"on_table={self.check_actors_contact('mouse', 'table')}",
            flush=True,
        )
        self.move(self.move_by_displacement(north_arm, z=0.10,
                                            move_axis="world", robot=self.north_robot),
                  robot=self.north_robot)
        self._robot_delay(self.north_robot, 70)
        self.move(self.back_to_origin(north_arm, robot=self.north_robot), robot=self.north_robot)

        south_click = self.grasp_actor(
            self.mouse, south_arm, pre_grasp_dis=0.10, grasp_dis=0.10,
            robot=self.south_robot,
        )
        self.move(south_click, robot=self.south_robot)
        print(f"[pass_mouse] south_reach plan_success={self.plan_success}", flush=True)
        if not self.plan_success:
            return self.info
        self.move(self.move_by_displacement(south_arm, z=-0.045,
                                            move_axis="world", robot=self.south_robot),
                  robot=self.south_robot)
        print(f"[pass_mouse] south_press plan_success={self.plan_success}", flush=True)
        if not self.plan_success:
            return self.info
        self.south_clicked = bool(self.get_gripper_actor_contact_position(
            self.mouse.get_name(), robot=self.south_robot))
        self.move(self.move_by_displacement(south_arm, z=0.045,
                                            move_axis="world", robot=self.south_robot),
                  robot=self.south_robot)
        print(f"[pass_mouse] south_retract plan_success={self.plan_success}, "
              f"clicked={self.south_clicked}", flush=True)
        if not self.plan_success:
            return self.info
        self.info["info"] = {"{A}": f"047_mouse/base{self.mouse_model_id}"}
        return self.info

    def check_success(self):
        north_lifted = bool(self.north_lift_success)
        south_clicked = bool(self.south_clicked)
        print(f"[check_success] north_lifted={north_lifted}, "
              f"north_placed={self.north_place_success}, "
              f"south_clicked={south_clicked}", flush=True)
        return north_lifted and self.north_place_success and south_clicked
