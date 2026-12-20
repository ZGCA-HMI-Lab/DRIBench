"""North-to-south airborne bottle handover using Base_Task actions."""

from copy import deepcopy

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor, create_box


class handover_bottle(Base_Task):
    def setup_demo(self, **kwargs):
        self.randomize_layout = bool(kwargs.get("randomize_layout", True))
        self.layout_side = kwargs.get("layout_side", "random")
        if self.layout_side not in ("positive", "negative", "random"):
            raise ValueError("layout_side must be positive, negative or random")
        self.layout_seed = int(kwargs.get("seed", 0))
        self.bottle_center_xy = np.asarray(kwargs.get("bottle_center_xy", [0.10, 0.08]), dtype=float)
        self.target_center_xy = np.asarray(kwargs.get("target_center_xy", [0.10, -0.14]), dtype=float)
        self.bottle_xy_jitter = np.asarray(kwargs.get("bottle_xy_jitter", [0.01, 0.01]), dtype=float)
        self.target_xy_jitter = np.asarray(kwargs.get("target_xy_jitter", [0.01, 0.01]), dtype=float)
        for name in ("bottle_center_xy", "target_center_xy", "bottle_xy_jitter", "target_xy_jitter"):
            value = getattr(self, name)
            if value.shape != (2,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain two finite coordinates")
        if np.any(self.bottle_xy_jitter < 0) or np.any(self.target_xy_jitter < 0):
            raise ValueError("Position jitter must be nonnegative")
        self.fixed_bottle_xy = kwargs.get("fixed_bottle_xy")
        # Preserve the old target_xy override for existing debugging scripts.
        self.fixed_target_xy = kwargs.get("fixed_target_xy", kwargs.get("target_xy"))
        self.handover_center_xy = np.asarray(kwargs.get("handover_xy", [0.10, 0.03]), dtype=float)
        for name in ("handover_center_xy", "fixed_bottle_xy", "fixed_target_xy"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=float)
                if value.shape != (2,) or not np.all(np.isfinite(value)):
                    raise ValueError(f"{name} must contain two finite coordinates")
                setattr(self, name, value)
        self.north_grasp_height = float(kwargs.get("north_grasp_height", 0.18))
        self.south_grasp_height = float(kwargs.get("south_grasp_height", 0.14))
        self.negative_south_grasp_height = float(kwargs.get("negative_south_grasp_height", 0.15))
        self.handover_height = float(kwargs.get("handover_height", 0.07))
        self.south_grasp_angle = float(kwargs.get("south_grasp_angle", 0.6))
        self.south_grasp_dis = float(kwargs.get("south_grasp_dis", 0.01))
        self.north_grasp_angle = float(kwargs.get("north_grasp_angle", -0.6))
        self.grasp_dis = float(kwargs.get("grasp_dis", 0.01))
        self.pre_grasp_dis = float(kwargs.get("pre_grasp_dis", 0.07))
        self.lift_height = float(kwargs.get("lift_height", 0.07))
        super()._init_task_env_(**kwargs)
        self.info["layout"] = deepcopy(self.layout_xy)

    def load_actors(self):
        # A local RNG makes planning/replay layouts reproducible regardless of
        # how much randomness scene setup or motion planning consumes.
        rng = np.random.default_rng(self.layout_seed)
        bottle_offset = rng.uniform(-self.bottle_xy_jitter, self.bottle_xy_jitter)
        target_offset = rng.uniform(-self.target_xy_jitter, self.target_xy_jitter)
        self.bottle_xy = self.bottle_center_xy.copy()
        self.target_xy = self.target_center_xy.copy()
        if self.randomize_layout:
            self.bottle_xy += bottle_offset
            self.target_xy += target_offset
        side_rng = np.random.default_rng(np.random.SeedSequence([self.layout_seed, 2026]))
        self.handover_xy = self.handover_center_xy.copy()
        side = self.layout_side
        if side == "random" and self.fixed_bottle_xy is not None:
            side = "positive" if self.fixed_bottle_xy[0] > 0 else "negative"
        if side == "random":
            side = "positive" if side_rng.integers(2) else "negative"
        self.side_sign = 1 if side == "positive" else -1
        for xy in (self.bottle_xy, self.target_xy, self.handover_xy):
            xy[0] *= self.side_sign
        self.north_arm = "left" if self.side_sign > 0 else "right"
        self.south_arm = "right" if self.side_sign > 0 else "left"
        if self.fixed_bottle_xy is not None:
            self.bottle_xy = self.fixed_bottle_xy.copy()
        if self.fixed_target_xy is not None:
            self.target_xy = self.fixed_target_xy.copy()
        self.layout_xy = {
            "seed": self.layout_seed, "side": side,
            "north_arm": self.north_arm, "south_arm": self.south_arm,
            "bottle_xy": self.bottle_xy.tolist(),
            "target_xy": self.target_xy.tolist(),
            "handover_xy": self.handover_xy.tolist(),
        }

        # Actor creation adds table_z_bias; derive the unshifted height from the table.
        table_z = float(self.table.get_pose().p[2] - self.table_z_bias) + 0.001
        self.target_half_size = [0.05, 0.05, 0.005]
        self.bottle = create_actor(
            scene=self, pose=sapien.Pose([*self.bottle_xy, table_z + 0.002],
                                         [0.70710678, 0.70710678, 0, 0]),
            modelname="001_bottle", model_id=13, convex=True, is_static=False,
        )
        self.bottle.set_name("bottle")
        self.bottle.set_mass(0.03)
        self.target_box = create_box(
            scene=self, pose=sapien.Pose([*self.target_xy, table_z + self.target_half_size[2]]),
            half_size=self.target_half_size, color=(0, 0, 1),
            name="target_box", is_static=True,
        )
        # As in handover_block: two predefined, disjoint contact-point groups.
        # These are bottle-local grasp annotations, not world wrist targets.
        self.bottle.config = deepcopy(self.bottle.config)
        rotation = self.bottle.get_pose().to_transformation_matrix()[:3, :3]
        scale = np.asarray(self.bottle.config["scale"])
        contact_to_grasp = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        points = []
        for height, approach, angle in (
                (self.north_grasp_height, [0, -1, 0], self.north_grasp_angle),
                (self.south_grasp_height if self.side_sign > 0 else self.negative_south_grasp_height,
                 [0, 1, 0], self.south_grasp_angle)):
            x = np.asarray(approach)
            y = np.array([-approach[1], 0, 0])
            grasp_rotation = np.column_stack((x, y, np.cross(x, y)))
            for offset in (0.0, -0.04, 0.04, 0.08):
                c, sin = np.cos(self.side_sign * (angle + offset)), np.sin(self.side_sign * (angle + offset))
                point = np.eye(4)
                point[:3, :3] = (np.array([[c, 0, sin], [0, 1, 0], [-sin, 0, c]])
                                 @ rotation.T @ grasp_rotation @ contact_to_grasp.T)
                point[:3, 3] = (rotation.T @ [0, 0, height]) / scale
                points.append(point.tolist())
        self.bottle.config["contact_points_pose"] = points
        self.bottle.config["contact_points_group"] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        self.bottle.config["contact_points_mask"] = [True, True]
        # Bottom functional point faces down, just like handover_block's
        # functional point 0 and the blue target's top functional point 1.
        bottom = np.eye(4)
        bottom[:3, :3] = rotation.T @ np.diag([1.0, -1.0, -1.0])
        self.bottle.config["functional_matrix"] = [bottom.tolist()]
        self.bottle_middle_pose = [*self.handover_xy,
                                   float(self.table.get_pose().p[2]) + 0.001 + self.handover_height,
                                   0, 1, 0, 0]
        self.handover_selection = {"north_contact_ids": [0, 1, 2, 3],
                                   "south_contact_ids": [4, 5, 6, 7],
                                   "middle_pose": self.bottle_middle_pose,
                                   "north_arm": self.north_arm, "south_arm": self.south_arm,
                                   "south_grasp_height": (self.south_grasp_height if self.side_sign > 0
                                                          else self.negative_south_grasp_height)}
        self.add_prohibit_area(self.bottle, padding=0.06)
        self.add_prohibit_area(self.target_box, padding=0.06)
        self.north_lifted = self.airborne_handover = self.south_supported = False
        self.stage = "initial"

    def play_once(self):
        north, south = self.north_robot, self.south_robot
        self.info["info"] = {"{A}": "001_bottle/base13", "{B}": "blue target area"}
        self.stage = "north_clear"
        self.move(self.move_by_displacement(self.north_arm, z=0.12, robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self.stage = "north_grasp"
        self.move(self.grasp_actor(self.bottle, self.north_arm, contact_point_id=[0, 1, 2, 3],
                                  pre_grasp_dis=self.pre_grasp_dis, grasp_dis=self.grasp_dis, robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self.stage = "north_lift"
        self.move(self.move_by_displacement(self.north_arm, z=self.lift_height, robot=north), robot=north)
        self.north_lifted = self.check_success(milestone="north_lifted")
        if not (self.plan_success and self.north_lifted):
            return self.info
        self.stage = "north_present"
        self.move(self.place_actor(
            self.bottle, self.north_arm, target_pose=self.bottle_middle_pose,
            functional_point_id=0, pre_dis=0.0, dis=0.0,
            is_open=False, constrain="free", robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self.stage = "south_grasp"
        self.info["handover"] = self.handover_selection
        self.move(self.grasp_actor(self.bottle, self.south_arm, contact_point_id=[4, 5, 6, 7],
                                  pre_grasp_dis=self.pre_grasp_dis,
                                  grasp_dis=self.south_grasp_dis, robot=south), robot=south)
        self.airborne_handover = self.check_success(milestone="handover")
        if not (self.plan_success and self.airborne_handover):
            return self.info
        self.stage = "north_release"
        self.move(self.open_gripper(self.north_arm, robot=north), robot=north)
        self.move(self.move_by_displacement(self.north_arm, z=0.10, move_axis="arm", robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self.move(self.back_to_origin(self.north_arm, robot=north), robot=north)
        self.south_supported = self.check_success(milestone="south_supported")
        if not (self.plan_success and self.south_supported):
            return self.info
        self.stage = "south_clear"
        self.move(self.move_by_displacement(self.south_arm, z=0.04, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = "south_transport"
        p = self.bottle.get_pose().p
        self.move(self.move_by_displacement(self.south_arm, x=float(self.target_xy[0] - p[0]),
                                            y=float(self.target_xy[1] - p[1]), robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = "south_place"
        self.move(self.place_actor(
            self.bottle, self.south_arm, target_pose=self.target_box.get_functional_point(1, "pose"),
            functional_point_id=0, pre_dis=0.002, dis=0.002,
            constrain="free", pre_dis_axis="fp", robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.move(self.move_by_displacement(
            self.south_arm, z=0.10, move_axis="world", constraint_pose=[1, 1, 1, 0, 0, 0],
            robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self._robot_delay(south, 100)
        self.stage = "finished"
        return self.info

    def check_success(self, milestone=None):
        # Match physical finger bodies: the two robots reuse link names.
        contacts = {}
        scene_contacts = self.get_step_contacts()
        for side, robot, arm in (("north", self.north_robot, self.north_arm),
                                 ("south", self.south_robot, self.south_arm)):
            selected = robot.left_gripper if arm == "left" else robot.right_gripper
            fingers = [joint.child_link for joint, *_ in selected]
            all_fingers = [joint.child_link for joint, *_ in robot.left_gripper + robot.right_gripper]
            touched = set()
            any_contact = False
            for contact in scene_contacts:
                if not contact.points:
                    continue
                for index in (0, 1):
                    if contact.bodies[index].entity != self.bottle.actor:
                        continue
                    other = contact.bodies[1 - index]
                    if other in all_fingers:
                        any_contact = True
                    for finger_index, finger in enumerate(fingers):
                        if other == finger:
                            touched.add(finger_index)
            contacts[side] = {"both": len(touched) == len(fingers), "any": any_contact}
        if milestone is not None:
            airborne = bool(self.bottle.get_pose().p[2] > float(self.table.get_pose().p[2]) + 0.046
                            and not self.check_actors_contact("bottle", "table")
                            and not self.check_actors_contact("bottle", "target_box"))
            if milestone == "north_lifted":
                return airborne and contacts["north"]["both"]
            if milestone == "handover":
                return airborne and contacts["north"]["both"] and contacts["south"]["both"]
            if milestone == "south_supported":
                return airborne and contacts["south"]["both"] and not contacts["north"]["both"]
            raise ValueError(f"Unknown handover milestone: {milestone}")
        p = self.bottle.get_pose().p
        upright = self.bottle.get_pose().to_transformation_matrix()[2, 1] > np.cos(np.deg2rad(10))
        body = self.bottle.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        settled = np.linalg.norm(body.linear_velocity) < 0.03 and np.linalg.norm(body.angular_velocity) < 0.3
        # State-based success also works for policy rollouts, which do not call
        # play_once(). Handover milestones are separately checked by the demo.
        return bool(settled and np.all(np.abs(p[:2] - self.target_box.get_pose().p[:2]) < 0.012)
                    and abs(p[2] - (self.target_box.get_pose().p[2] + self.target_half_size[2])) < 0.012
                    and upright and self.check_actors_contact("bottle", "target_box")
                    and not contacts["south"]["any"]
                    and not contacts["north"]["any"]
                    and (self.south_robot.get_left_gripper_val() if self.south_arm == "left"
                         else self.south_robot.get_right_gripper_val()) > 0.8
                    and (self.north_robot.get_left_gripper_val() if self.north_arm == "left"
                         else self.north_robot.get_right_gripper_val()) > 0.8)

