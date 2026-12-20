"""Hand over a bottle, invert it for inspection, and return it to the table."""

from copy import deepcopy
import numpy as np
import sapien
import transforms3d as t3d
from .base_task import Base_Task
from ..utils import create_actor


class reorient_bottle(Base_Task):

    def setup_demo(self, **kwargs):
        self.randomize_layout = bool(kwargs.get("randomize_layout", True))
        self.layout_side = kwargs.get("layout_side", "random")
        if self.layout_side not in ("positive", "negative", "random"):
            raise ValueError("layout_side must be positive, negative or random")
        self.layout_seed = int(kwargs.get("seed", 0))
        self.bottle_center_xy = np.asarray(
            kwargs.get("bottle_center_xy", [0.1, 0.08]), dtype=float
        )
        if self.bottle_center_xy.shape != (2,) or not np.all(
            np.isfinite(self.bottle_center_xy)
        ):
            raise ValueError("bottle_center_xy must contain two finite coordinates")
        self.target_center_xy = np.asarray(
            kwargs.get("target_center_xy", [0.1, -0.14]), dtype=float
        )
        if self.target_center_xy.shape != (2,) or not np.all(
            np.isfinite(self.target_center_xy)
        ):
            raise ValueError("target_center_xy must contain two finite coordinates")
        self.bottle_xy_jitter = np.asarray(
            kwargs.get("bottle_xy_jitter", [0.01, 0.01]), dtype=float
        )
        if self.bottle_xy_jitter.shape != (2,) or not np.all(
            np.isfinite(self.bottle_xy_jitter)
        ):
            raise ValueError("bottle_xy_jitter must contain two finite coordinates")
        self.target_xy_jitter = np.asarray(
            kwargs.get("target_xy_jitter", [0.01, 0.01]), dtype=float
        )
        if self.target_xy_jitter.shape != (2,) or not np.all(
            np.isfinite(self.target_xy_jitter)
        ):
            raise ValueError("target_xy_jitter must contain two finite coordinates")
        if np.any(self.bottle_xy_jitter < 0) or np.any(self.target_xy_jitter < 0):
            raise ValueError("Position jitter must be nonnegative")
        self.fixed_bottle_xy = kwargs.get("fixed_bottle_xy")
        self.fixed_target_xy = kwargs.get("fixed_target_xy", kwargs.get("target_xy"))
        self.handover_center_xy = np.asarray(
            kwargs.get("handover_xy", [0.1, 0.03]), dtype=float
        )
        if self.handover_center_xy.shape != (2,) or not np.all(
            np.isfinite(self.handover_center_xy)
        ):
            raise ValueError("handover_xy must contain two finite coordinates")
        self.north_grasp_height = float(kwargs.get("north_grasp_height", 0.18))
        self.south_grasp_height = float(kwargs.get("south_grasp_height", 0.14))
        self.negative_south_grasp_height = float(
            kwargs.get("negative_south_grasp_height", 0.15)
        )
        self.handover_height = float(kwargs.get("handover_height", 0.07))
        self.south_grasp_angle = float(kwargs.get("south_grasp_angle", 0.6))
        self.south_grasp_dis = float(kwargs.get("south_grasp_dis", 0.01))
        self.north_grasp_angle = float(kwargs.get("north_grasp_angle", -0.6))
        self.grasp_dis = float(kwargs.get("grasp_dis", 0.01))
        self.pre_grasp_dis = float(kwargs.get("pre_grasp_dis", 0.07))
        self.lift_height = float(kwargs.get("lift_height", 0.07))
        self.inspection_height = float(kwargs.get("inspection_height", 0.36))
        self.inspection_hold_seconds = float(kwargs.get("inspection_hold_seconds", 2.0))
        super()._init_task_env_(**kwargs)
        self.info["layout"] = deepcopy(self.layout_xy)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        for value, name in (
            (self.fixed_bottle_xy, "fixed_bottle_xy"),
            (self.fixed_target_xy, "fixed_target_xy"),
        ):
            if value is not None:
                xy = np.asarray(value, dtype=float)
                if xy.shape != (2,) or not np.all(np.isfinite(xy)):
                    raise ValueError(f"{name} must contain two finite coordinates")
        rng = np.random.default_rng(self.layout_seed)
        bottle_offset = rng.uniform(-self.bottle_xy_jitter, self.bottle_xy_jitter)
        target_offset = rng.uniform(-self.target_xy_jitter, self.target_xy_jitter)
        self.bottle_xy = self.bottle_center_xy.copy()
        self.target_xy = self.target_center_xy.copy()
        if self.randomize_layout:
            self.bottle_xy += bottle_offset
            self.target_xy += target_offset
        side_rng = np.random.default_rng(
            np.random.SeedSequence([self.layout_seed, 2026])
        )
        self.handover_xy = self.handover_center_xy.copy()
        side = self.layout_side
        if side == "random" and self.fixed_bottle_xy is not None:
            side = (
                "positive"
                if np.asarray(self.fixed_bottle_xy, dtype=float)[0] > 0
                else "negative"
            )
        if side == "random":
            side = "positive" if side_rng.integers(2) else "negative"
        self.side_sign = 1 if side == "positive" else -1
        for xy in (self.bottle_xy, self.target_xy, self.handover_xy):
            xy[0] *= self.side_sign
        self.north_arm = "left" if self.side_sign > 0 else "right"
        self.south_arm = "right" if self.side_sign > 0 else "left"
        if self.fixed_bottle_xy is not None:
            self.bottle_xy = np.asarray(self.fixed_bottle_xy, dtype=float)
        if self.fixed_target_xy is not None:
            self.target_xy = np.asarray(self.fixed_target_xy, dtype=float)
        self.layout_xy = {
            "seed": self.layout_seed,
            "side": side,
            "north_arm": self.north_arm,
            "south_arm": self.south_arm,
            "bottle_xy": self.bottle_xy.tolist(),
            "target_xy": self.target_xy.tolist(),
            "handover_xy": self.handover_xy.tolist(),
        }
        self.bottle = create_actor(
            scene=self,
            pose=sapien.Pose(
                [*self.bottle_xy, table_z + 0.002], [0.70710678, 0.70710678, 0, 0]
            ),
            modelname="001_bottle",
            model_id=13,
            convex=True,
            is_static=False,
        )
        self.bottle.set_name("bottle")
        self.bottle.set_mass(0.03)
        self.bottle.config = deepcopy(self.bottle.config)
        rotation = self.bottle.get_pose().to_transformation_matrix()[:3, :3]
        scale = np.asarray(self.bottle.config["scale"])
        contact_to_grasp = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        points = []
        for height, approach, angle in (
            (self.north_grasp_height, [0, -1, 0], self.north_grasp_angle),
            (
                (
                    self.south_grasp_height
                    if self.side_sign > 0
                    else self.negative_south_grasp_height
                ),
                [0, 1, 0],
                self.south_grasp_angle,
            ),
        ):
            x = np.asarray(approach)
            y = np.array([-approach[1], 0, 0])
            grasp_rotation = np.column_stack((x, y, np.cross(x, y)))
            for offset in (0.0, -0.04, 0.04, 0.08):
                c, sin = (
                    np.cos(self.side_sign * (angle + offset)),
                    np.sin(self.side_sign * (angle + offset)),
                )
                point = np.eye(4)
                point[:3, :3] = (
                    np.array([[c, 0, sin], [0, 1, 0], [-sin, 0, c]])
                    @ rotation.T
                    @ grasp_rotation
                    @ contact_to_grasp.T
                )
                point[:3, 3] = rotation.T @ [0, 0, height] / scale
                points.append(point.tolist())
        self.bottle.config["contact_points_pose"] = points
        self.bottle.config["contact_points_group"] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        self.bottle.config["contact_points_mask"] = [True, True]
        bottom = np.eye(4)
        bottom[:3, :3] = rotation.T @ np.diag([1.0, -1.0, -1.0])
        self.bottle.config["functional_matrix"] = [bottom.tolist()]
        self.bottle_middle_pose = [
            *self.handover_xy,
            table_z + self.table_z_bias + self.handover_height,
            0,
            1,
            0,
            0,
        ]
        self.handover_selection = {
            "north_contact_ids": [0, 1, 2, 3],
            "south_contact_ids": [4, 5, 6, 7],
            "middle_pose": self.bottle_middle_pose,
            "north_arm": self.north_arm,
            "south_arm": self.south_arm,
            "south_grasp_height": (
                self.south_grasp_height
                if self.side_sign > 0
                else self.negative_south_grasp_height
            ),
        }
        self.add_prohibit_area(self.bottle, padding=0.06)
        self.north_lifted = self.airborne_handover = self.south_supported = False
        self.inspection_completed = False
        self.stage = "initial"

    def play_once(self):
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        north, south = (self.north_robot, self.south_robot)
        self.info["info"] = {"{A}": "001_bottle/base13"}
        self.stage = "north_clear"
        self.move(
            self.move_by_displacement(self.north_arm, z=0.12, robot=north), robot=north
        )
        if not self.plan_success:
            return self.info
        self.stage = "north_grasp"
        self.move(
            self.grasp_actor(
                self.bottle,
                self.north_arm,
                contact_point_id=[0, 1, 2, 3],
                pre_grasp_dis=self.pre_grasp_dis,
                grasp_dis=self.grasp_dis,
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.stage = "north_lift"
        self.move(
            self.move_by_displacement(self.north_arm, z=self.lift_height, robot=north),
            robot=north,
        )
        self.north_lifted = self.check_success(probe="airborne") and self.check_success(
            north, probe="contact"
        )
        if not (self.plan_success and self.north_lifted):
            return self.info
        self.stage = "north_present"
        self.move(
            self.place_actor(
                self.bottle,
                self.north_arm,
                target_pose=self.bottle_middle_pose,
                functional_point_id=0,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
                constrain="free",
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.stage = "south_grasp"
        self.info["handover"] = self.handover_selection
        self.move(
            self.grasp_actor(
                self.bottle,
                self.south_arm,
                contact_point_id=[4, 5, 6, 7],
                pre_grasp_dis=self.pre_grasp_dis,
                grasp_dis=self.south_grasp_dis,
                robot=south,
            ),
            robot=south,
        )
        self.airborne_handover = (
            self.check_success(probe="airborne")
            and self.check_success(north, probe="contact")
            and self.check_success(south, probe="contact")
        )
        if not (self.plan_success and self.airborne_handover):
            return self.info
        self.stage = "north_release"
        self.move(self.open_gripper(self.north_arm, robot=north), robot=north)
        self.move(
            self.move_by_displacement(
                self.north_arm, z=0.1, move_axis="arm", robot=north
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.move(self.back_to_origin(self.north_arm, robot=north), robot=north)
        self.south_supported = (
            self.check_success(probe="airborne")
            and self.check_success(south, probe="contact")
            and (not self.check_success(north, probe="contact"))
        )
        if not (self.plan_success and self.south_supported):
            return self.info
        self.stage = "south_clear"
        self.move(
            self.move_by_displacement(self.south_arm, z=0.04, robot=south), robot=south
        )
        if not self.plan_success:
            return self.info
        self.stage = "south_transport"
        p = self.bottle.get_pose().p
        self.move(
            self.move_by_displacement(
                self.south_arm,
                x=float(self.target_xy[0] - p[0]),
                y=float(self.target_xy[1] - p[1]),
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.stage = "south_flip"
        upright_pose = np.array(
            self.get_arm_pose(self.south_arm, robot=south), dtype=float
        )
        inspection_pose = upright_pose.copy()
        bottom_offset = inspection_pose[2] - self.bottle.get_pose().p[2]
        inspection_pose[2] = (
            table_z + self.table_z_bias + self.inspection_height - bottom_offset
        )
        inspection_pose[3:] = t3d.quaternions.qmult(inspection_pose[3:], [0, 1, 0, 0])
        self.move(
            self.move_to_pose(self.south_arm, inspection_pose, robot=south), robot=south
        )
        if not self.plan_success:
            return self.info
        self.stage = "south_inspect"
        self._robot_delay(
            south,
            round(self.inspection_hold_seconds / self.scene.get_timestep()),
            save_freq=-1,
        )
        self.inspection_completed = bool(
            self.bottle.get_pose().to_transformation_matrix()[2, 1]
            < -np.cos(np.deg2rad(10))
            and self.check_success(probe="airborne")
            and self.check_success(south, probe="contact")
            and (not self.check_success(north, probe="contact", require_both=False))
        )
        if not self.inspection_completed:
            return self.info
        self.stage = "south_restore"
        self.move(
            self.move_to_pose(self.south_arm, upright_pose, robot=south), robot=south
        )
        if not (
            self.plan_success
            and self.check_success(probe="airborne")
            and self.check_success(south, probe="contact")
        ):
            return self.info
        self.stage = "south_place"
        self.move(
            self.place_actor(
                self.bottle,
                self.south_arm,
                target_pose=[*self.target_xy, table_z + self.table_z_bias, 0, 1, 0, 0],
                functional_point_id=0,
                pre_dis=0.002,
                dis=0.002,
                constrain="free",
                pre_dis_axis="fp",
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.south_arm,
                z=0.1,
                move_axis="world",
                constraint_pose=[1, 1, 1, 0, 0, 0],
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self._robot_delay(south, 100, save_freq=-1)
        self.stage = "finished"
        return self.info

    def check_success(self, robot=None, require_both=True, probe=None):
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        if probe == "contact":
            arm = self.north_arm if robot is self.north_robot else self.south_arm
            joints = robot.left_gripper if arm == "left" else robot.right_gripper
            if not require_both:
                joints = robot.left_gripper + robot.right_gripper
            fingers = [joint.child_link for (joint, *_) in joints]
            touched = set()
            for contact in self.get_step_contacts():
                for index in (0, 1):
                    if contact.bodies[index].entity == self.bottle.actor:
                        for finger_index, finger in enumerate(fingers):
                            if contact.bodies[1 - index] == finger and contact.points:
                                touched.add(finger_index)
            return len(touched) == len(fingers) if require_both else bool(touched)
        if probe == "airborne":
            return bool(
                self.bottle.get_pose().p[2] > table_z + self.table_z_bias + 0.045
                and (not self.check_actors_contact("bottle", "table"))
            )
        p = self.bottle.get_pose().p
        upright = self.bottle.get_pose().to_transformation_matrix()[2, 1] > np.cos(
            np.deg2rad(10)
        )
        body = self.bottle.actor.find_component_by_type(
            sapien.physx.PhysxRigidDynamicComponent
        )
        settled = (
            np.linalg.norm(body.linear_velocity) < 0.03
            and np.linalg.norm(body.angular_velocity) < 0.3
        )
        return bool(
            self.inspection_completed
            and settled
            and (abs(p[2] - (table_z + self.table_z_bias)) < 0.012)
            and upright
            and self.check_actors_contact("bottle", "table")
            and (
                not self.check_success(
                    self.south_robot, probe="contact", require_both=False
                )
            )
            and (
                not self.check_success(
                    self.north_robot, probe="contact", require_both=False
                )
            )
            and (
                (
                    self.south_robot.get_left_gripper_val()
                    if self.south_arm == "left"
                    else self.south_robot.get_right_gripper_val()
                )
                > 0.8
            )
            and (
                (
                    self.north_robot.get_left_gripper_val()
                    if self.north_arm == "left"
                    else self.north_robot.get_right_gripper_val()
                )
                > 0.8
            )
        )
