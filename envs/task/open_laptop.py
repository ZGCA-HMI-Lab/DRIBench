"""South laptop-opening and north switch-turning task."""

import numpy as np

from .base_task import Base_Task
from ..utils import ArmTag, get_face_prod, rand_create_sapien_urdf_obj


class open_laptop(Base_Task):
    """Turn a north-side switch, then open a laptop with the south robot."""

    def setup_demo(self, **kwargs):
        self._requested_laptop_model_id = kwargs.get("laptop_model_id")
        self._requested_switch_model_id = kwargs.get("switch_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create one articulated object in each robot's half of the table."""
        table_x, table_y = self.table_xy_bias
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        laptop_x_range, laptop_y_range = (-0.075, -0.040), (-0.175, -0.150)
        switch_x_range, switch_y_range = (0.115, 0.133), (0.132, 0.142)
        for name, valid_ids in (("laptop", (3, 8)), ("switch", (7,))):
            requested = getattr(self, f"_requested_{name}_model_id")
            model_id = int(np.random.choice(valid_ids)) if requested is None else int(requested)
            if model_id not in valid_ids:
                raise ValueError(f"{name}_model_id must be one of {valid_ids}, got {model_id}")
            setattr(self, f"{name}_model_id", model_id)

        # Keep the laptop in the south-left arm's validated workspace.  The
        # model identity remains randomized across the supported variants.
        self.south_laptop = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="015_laptop",
            modelid=self.laptop_model_id,
            xlim=[
                table_x + laptop_x_range[0],
                table_x + laptop_x_range[1],
            ],
            ylim=[
                table_y + laptop_y_range[0],
                table_y + laptop_y_range[1],
            ],
            zlim=[table_z],
            rotate_rand=False,
            qpos=[0.72388, 0.0, 0.0, 0.68992],
            fix_root_link=True,
        )
        self.south_laptop.set_name("south_laptop")
        laptop_limit = self.south_laptop.get_qlimits()[0]
        self.south_laptop.set_qpos(
            [laptop_limit[0] + (laptop_limit[1] - laptop_limit[0]) * 0.2]
        )
        self.south_laptop.set_mass(0.01)
        self.south_laptop.set_properties(1, 0)

        # Put the switch in the north-left workspace, opposite the south-left
        # laptop workspace.  Separating the active arms along x prevents the
        # idle south robot from blocking the north robot's first trajectory.
        self.north_switch = rand_create_sapien_urdf_obj(
            scene=self,
            modelname="056_switch",
            modelid=self.switch_model_id,
            xlim=[
                table_x + switch_x_range[0],
                table_x + switch_x_range[1],
            ],
            ylim=[
                table_y + switch_y_range[0],
                table_y + switch_y_range[1],
            ],
            zlim=[table_z + 0.0768, table_z + 0.0768],
            rotate_rand=False,
            qpos=[0.47985, 0.0, 0.0, -0.87735],
            fix_root_link=True,
        )
        self.north_switch.set_name("north_switch")

        self.add_prohibit_area(self.south_laptop, padding=0.08)
        self.add_prohibit_area(self.north_switch, padding=0.05)

        laptop_face = get_face_prod(
            self.south_laptop.get_pose().q, [1, 0, 0], [1, 0, 0]
        )
        self.south_arm = ArmTag("left" if laptop_face > 0 else "right")

        # Select the arm on the same side as the switch.  Choosing from face
        # yaw can assign the opposite arm and force a cross-body approach.
        # North's physical mapping is mirrored.
        switch_x = float(self.north_switch.get_pose().p[0])
        self.north_arm = ArmTag("left" if switch_x >= table_x else "right")

    def play_once(self):
        self.move(
            self.close_gripper(self.north_arm, pos=0.0, robot=self.north_robot),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info

        stages = (
            (self.north_switch, self.north_arm, self.north_robot,
             dict(pre_grasp_dis=0.04, contact_point_id=0), 1),
            (self.south_laptop, self.south_arm, self.south_robot,
             dict(pre_grasp_dis=0.08, contact_point_id=0), 1),
            (self.south_laptop, self.south_arm, self.south_robot,
             dict(pre_grasp_dis=0.0, grasp_dis=0.0, contact_point_id=1), 15),
        )
        for stage, (actor, arm, robot, grasp_args, attempts) in enumerate(stages):
            for _ in range(attempts):
                try:
                    actions = self.grasp_actor(actor, arm_tag=arm, robot=robot, **grasp_args)
                except AssertionError as error:
                    if "target_pose cannot be None" not in str(error):
                        raise
                    self.plan_success = False
                    return self.info
                if actions is None or len(actions) != 3 or any(
                    action.action == "move" and action.target_pose is None
                    for action in (actions[2] or [])
                ):
                    self.plan_success = False
                    return self.info
                self.move(actions, robot=robot)
                if not self.plan_success:
                    return self.info
                if stage == 0 and not self.check_success(probe="switch"):
                    self.plan_success = False
                    return self.info
                if stage == 2 and self.check_success(probe="laptop_contact", target=0.5):
                    break

        self.info["info"] = {
            "{A}": f"056_switch/base{self.switch_model_id}",
            "{B}": f"015_laptop/base{self.laptop_model_id}",
            "{a}": str(self.north_arm),
            "{b}": str(self.south_arm),
        }
        return self.info

    def check_success(self, probe=None, target=0.4):
        switch_limit = self.north_switch.get_qlimits()[0]
        switch_turned = float(self.north_switch.get_qpos()[0]) >= float(switch_limit[1]) - 0.05
        if probe == "switch":
            return bool(switch_turned)

        laptop_limit = self.south_laptop.get_qlimits()[0]
        laptop_opened = float(self.south_laptop.get_qpos()[0]) >= (
            laptop_limit[0] + (laptop_limit[1] - laptop_limit[0]) * target
        )
        if probe == "laptop_contact":
            rotate_pose = self.south_laptop.get_contact_point(1)
            tip_pose = (
                self.south_robot.get_left_tcp_pose()
                if self.south_arm == "left"
                else self.south_robot.get_right_tcp_pose()
            )
            distance = np.linalg.norm(np.asarray(tip_pose[:3]) - np.asarray(rotate_pose[:3]))
            return bool(laptop_opened and distance < 0.1)
        return bool(laptop_opened and switch_turned)


