"""Start the cooker from the north, then put bread in a skillet south."""

import numpy as np
import sapien
import transforms3d as t3d
from .base_task import Base_Task
from ..utils import ArmTag, create_actor, rand_create_sapien_urdf_obj, rand_pose


class put_bread_skillet(Base_Task):
    """North turns on and resets; south places bread in the skillet."""

    SWITCH_MODEL_IDS = (7,)
    BREAD_MODEL_IDS = (0, 1, 3, 5, 6)
    SKILLET_MODEL_IDS = (0, 1, 2, 3)

    def setup_demo(self, **kwargs):
        self._requested_switch_model_id = kwargs.get("switch_model_id")
        self._requested_bread_model_id = kwargs.get("bread_model_id")
        self._requested_skillet_model_id = kwargs.get("skillet_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        self.switch_model_id = int(
            np.random.choice(self.SWITCH_MODEL_IDS)
            if self._requested_switch_model_id is None
            else self._requested_switch_model_id
        )
        if self.switch_model_id not in self.SWITCH_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.bread_model_id = int(
            np.random.choice(self.BREAD_MODEL_IDS)
            if self._requested_bread_model_id is None
            else self._requested_bread_model_id
        )
        if self.bread_model_id not in self.BREAD_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.skillet_model_id = int(
            np.random.choice(self.SKILLET_MODEL_IDS)
            if self._requested_skillet_model_id is None
            else self._requested_skillet_model_id
        )
        if self.skillet_model_id not in self.SKILLET_MODEL_IDS:
            raise ValueError("Invalid model ID")
        switch_on_positive_x = True
        switch_qpos = [0.47985, 0.0, 0.0, -0.87735]
        switch_xy = np.array([0.125, 0.115], dtype=float)
        self.power_switch = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="056_switch",
            modelid=self.switch_model_id,
            xlim=[float(switch_xy[0]), float(switch_xy[0])],
            ylim=[float(switch_xy[1]), float(switch_xy[1])],
            zlim=[table_z + 0.0768, table_z + 0.0768],
            rotate_rand=False,
            qpos=switch_qpos,
            fix_root_link=True,
        )
        self.power_switch.set_name("north_cooker_switch")
        food_on_positive_x = bool(np.random.randint(2))
        bread_x_range = (0.17, 0.21) if food_on_positive_x else (-0.21, -0.17)
        bread_pose = rand_pose(
            xlim=list(bread_x_range),
            ylim=[-0.13, -0.09],
            qpos=[0.707, 0.707, 0.0, 0.0],
            rotate_rand=False,
            rotate_lim=[0.0, 0.0, 0.0],
            zlim=[table_z],
        )
        bread_xy = np.asarray(bread_pose.p[:2], dtype=float)
        skillet_xy = np.array([0.0, np.random.uniform(-0.13, -0.08)], dtype=float)
        self.bread = create_actor(
            scene=self,
            pose=sapien.Pose([*bread_xy, table_z], bread_pose.q),
            modelname="075_bread",
            model_id=self.bread_model_id,
            convex=True,
        )
        self.bread.set_name("south_bread")
        self.bread.set_mass(0.001)
        for component in self.bread.actor.get_components():
            if isinstance(component, sapien.physx.PhysxRigidDynamicComponent):
                component.set_linear_damping(0.5)
                component.set_angular_damping(2.0)
        self.skillet = create_actor(
            scene=self,
            pose=sapien.Pose([*skillet_xy, table_z], [0.0, 0.0, 0.707, 0.707]),
            modelname="106_skillet",
            model_id=self.skillet_model_id,
            convex=True,
            is_static=True,
        )
        self.skillet.set_name("south_skillet")
        self.add_prohibit_area(self.power_switch, padding=0.05)
        self.add_prohibit_area(self.bread, padding=0.05)
        self.add_prohibit_area(self.skillet, padding=0.07)
        self.north_arm = ArmTag("left" if switch_on_positive_x else "right")
        self.south_arm = ArmTag("right" if food_on_positive_x else "left")
        self.switch_turned = False
        self.north_reset = False
        self.bread_placed = False
        self.layout_xy = {
            "switch": switch_xy.tolist(),
            "bread": bread_xy.tolist(),
            "skillet": skillet_xy.tolist(),
        }
        self.skillet_target_pose = np.array(
            [0.0, -0.1, table_z + self.table_z_bias, 0.0, 0.0, 0.707, 0.707]
        )

    def play_once(self):
        self.info["info"] = {
            "{A}": f"056_switch/base{self.switch_model_id}",
            "{B}": f"075_bread/base{self.bread_model_id}",
            "{C}": f"106_skillet/base{self.skillet_model_id}",
            "{a}": str(self.north_arm),
            "{b}": str(self.south_arm),
        }
        robot = self.north_robot
        self.move(self.close_gripper(self.north_arm, pos=0.0, robot=robot), robot=robot)
        if not self.plan_success:
            return self.info
        try:
            grasp = self.grasp_actor(
                self.power_switch,
                self.north_arm,
                pre_grasp_dis=0.07,
                contact_point_id=0,
                robot=robot,
            )
        except AssertionError as error:
            if "target_pose cannot be None" not in str(error):
                raise
            self.plan_success = False
            return self.info
        actions = grasp[2] if grasp is not None else []
        if not actions or any(
            (
                action.action == "move" and action.target_pose is None
                for action in actions
            )
        ):
            self.plan_success = False
            return self.info
        self.move(grasp, robot=robot)
        self.switch_turned = bool(
            self.plan_success and self.check_success(probe="switch")
        )
        if not self.switch_turned:
            self.plan_success = False
            return self.info
        self.move(self.open_gripper(self.north_arm, robot=robot), robot=robot)
        if not self.plan_success:
            return self.info
        self.move(self.back_to_origin(self.north_arm, robot=robot), robot=robot)
        self._robot_delay(robot, 20)
        self.north_reset = bool(self.plan_success and self.check_success(probe="home"))
        if not self.north_reset:
            self.plan_success = False
        if not self.north_reset:
            return self.info
        robot = self.south_robot
        skillet_component = self.skillet.actor.find_component_by_type(
            sapien.physx.PhysxRigidStaticComponent
        )
        skillet_shapes = skillet_component.get_collision_shapes()
        skillet_groups = [shape.get_collision_groups() for shape in skillet_shapes]
        for shape in skillet_shapes:
            shape.set_collision_groups([0, 0, 0, 0])
        # Insert far enough to grip the thin bread below its upper edge.
        bread_pre = self.get_grasp_pose(
            self.bread, self.south_arm, contact_point_id=0, pre_dis=0.07, robot=robot
        )
        if bread_pre is None:
            self.plan_success = False
            for shape, groups in zip(skillet_shapes, skillet_groups):
                shape.set_collision_groups(groups)
            return self.info
        bread_grasp = list(bread_pre)
        approach_dis = 0.05 if self.bread_model_id == 0 else 0.04
        rot = t3d.quaternions.quat2mat(bread_grasp[-4:])
        bread_grasp[:3] = (
            np.asarray(bread_grasp[:3])
            + np.asarray([approach_dis, 0.0, 0.0]) @ np.linalg.inv(rot)
        ).tolist()
        bread_actions = []
        for actions in (
            self.move_to_pose(self.south_arm, bread_pre, robot=robot),
            self.move_to_pose(self.south_arm, bread_grasp, robot=robot),
            self.close_gripper(self.south_arm, pos=0.0, robot=robot),
        ):
            bread_actions.extend(actions[2])
        self.move((robot, self.south_arm, bread_actions), robot=robot)
        if not self.plan_success:
            for shape, groups in zip(skillet_shapes, skillet_groups):
                shape.set_collision_groups(groups)
            return self.info
        self.move(
            self.move_by_displacement(self.south_arm, z=0.1, robot=robot), robot=robot
        )
        if not self.plan_success:
            for shape, groups in zip(skillet_shapes, skillet_groups):
                shape.set_collision_groups(groups)
            return self.info
        for shape, groups in zip(skillet_shapes, skillet_groups):
            shape.set_collision_groups(groups)
        self.move(
            self.place_actor(
                self.bread,
                self.south_arm,
                target_pose=self.skillet.get_functional_point(0),
                constrain="free",
                pre_dis=0.06,
                dis=0.04,
                robot=robot,
            ),
            robot=robot,
        )
        self._robot_delay(robot, 40)
        self.bread_placed = bool(
            self.plan_success and self.check_success(probe="bread")
        )
        return self.info

    def check_success(self, probe=None):
        if probe == "switch":
            limit = self.power_switch.get_qlimits()[0]
            return bool(
                float(self.power_switch.get_qpos()[0]) >= float(limit[1]) - 0.05
            )
        if probe == "home":
            robot = self.north_robot
            current = np.asarray(
                (
                    robot.get_left_ee_pose()
                    if self.north_arm == "left"
                    else robot.get_right_ee_pose()
                ),
                dtype=float,
            )
            target = np.asarray(
                (
                    robot.left_original_pose
                    if self.north_arm == "left"
                    else robot.right_original_pose
                ),
                dtype=float,
            )
            position_ok = np.linalg.norm(current[:3] - target[:3]) < 0.04
            orientation_ok = abs(float(np.dot(current[3:], target[3:]))) > 0.98
            return bool(position_ok and orientation_ok)
        if probe == "bread":
            target = np.asarray(self.skillet.get_functional_point(0), dtype=float)
            position = np.asarray(self.bread.get_pose().p, dtype=float)
            return bool(np.linalg.norm(position[:2] - target[:2]) < 0.1)
        if hasattr(self, "power_switch"):
            self.switch_turned = self.check_success(probe="switch")
        if hasattr(self, "bread") and hasattr(self, "south_arm"):
            self.bread_placed = self.check_success(probe="bread")
        return bool(self.switch_turned and self.north_reset and self.bread_placed)


__all__ = ["put_bread_skillet"]
