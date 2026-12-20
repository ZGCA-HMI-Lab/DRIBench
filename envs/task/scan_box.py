"""South presents a tea box, north scans it, south packs it onto a plate."""

import numpy as np
import sapien
import transforms3d as t3d
from .base_task import Base_Task
from ..utils import ArmTag, create_actor


class scan_box(Base_Task):
    """Calibrated for tea-box/scanner/plate base0, with randomized pickup XY."""

    TRANSLATION_CONSTRAINT = [1, 1, 1, 0, 0, 0]
    TEA_REGIONS = (((-0.17, -0.15), (-0.2, -0.18)), ((0.0, 0.02), (-0.01, 0.0)))

    def setup_demo(self, **kwargs):
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        self.north_arm = ArmTag("left")
        self.scan_completed = False
        self.scanner_returned = False
        self.north_reset = False
        self.stage = "initial"
        tea_u, tea_v, scanner_u, scanner_v = np.random.uniform(size=4)
        self.tea_region = int(np.random.randint(len(self.TEA_REGIONS)))
        x_range, y_range = self.TEA_REGIONS[self.tea_region]
        tea_x = x_range[0] + tea_u * (x_range[1] - x_range[0])
        tea_y = y_range[0] + tea_v * (y_range[1] - y_range[0])
        self.tea_box = create_actor(
            self,
            pose=sapien.Pose([tea_x, tea_y, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="112_tea-box",
            model_id=0,
            convex=True,
        )
        self.tea_box.set_name("scan_pack_tea_box")
        self.tea_box.set_mass(0.05)
        self.south_arm = ArmTag("left" if self.tea_box.get_pose().p[0] < 0 else "right")
        self.plate = create_actor(
            self,
            pose=sapien.Pose([0.09, -0.18, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="003_plate",
            model_id=0,
            scale=[0.025, 0.025, 0.025],
            convex=True,
            is_static=True,
        )
        self.plate.set_name("scan_pack_plate")
        self.scanner = create_actor(
            self,
            pose=sapien.Pose(
                [0.08 + scanner_u * 0.02, 0.14 + scanner_v * 0.02, table_z],
                [0.707, 0.707, 0, 0],
            ),
            modelname="024_scanner",
            model_id=0,
            convex=True,
        )
        self.scanner.set_name("scan_pack_scanner")
        self.scanner.set_mass(0.05)
        for actor in (self.tea_box, self.plate, self.scanner):
            self.add_prohibit_area(actor, padding=0.08)

    def play_once(self):
        south, north = (self.south_robot, self.north_robot)
        sa, na = (self.south_arm, self.north_arm)
        self.scanner_start_pose = self.scanner.get_pose()
        self.info["info"] = {
            "{A}": "112_tea-box/base0",
            "{B}": "024_scanner/base0",
            "{C}": "003_plate/base0",
            "{a}": str(sa),
            "{b}": str(na),
        }
        self.stage = "tea_grasp"
        self.move(
            self.grasp_actor(self.tea_box, sa, pre_grasp_dis=0.08, robot=south),
            robot=south,
        )
        self.stage = "tea_lift"
        self.move(
            self.move_by_displacement(
                sa,
                z=0.1 if sa == "right" else 0.16,
                move_axis="world",
                constraint_pose=self.TRANSLATION_CONSTRAINT,
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.stage = "present"
        self.move(
            self.place_actor(
                self.tea_box,
                sa,
                target_pose=[-0.03, 0, 0.95, 0.707, 0.707, 0, 0],
                pre_dis=0,
                dis=0,
                is_open=False,
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.stage = "scanner_grasp"
        self.move(
            self.grasp_actor(
                self.scanner,
                na,
                pre_grasp_dis=0.08,
                grasp_dis=0.0,
                contact_point_id=0,
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        scanner_grasp_pose = np.asarray(self.get_arm_pose(na, robot=north)).copy()
        self.stage = "scanner_lift"
        self.move(
            self.move_by_displacement(
                na,
                z=0.14,
                move_axis="world",
                constraint_pose=self.TRANSLATION_CONSTRAINT,
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.stage = "scan"
        self.move(
            self.place_actor(
                self.scanner,
                na,
                target_pose=self.tea_box.get_functional_point(1),
                functional_point_id=0,
                pre_dis=0.06,
                dis=0.06,
                pre_dis_axis="fp",
                constrain="free",
                is_open=False,
                robot=north,
            ),
            robot=north,
        )
        self.scan_completed = self.scan_completed or self.check_success(probe="scan")
        if not self.plan_success or not self.scan_completed:
            return self.info
        self.stage = "scanner_return"
        return_pose = scanner_grasp_pose.copy()
        return_pose[2] += 0.14
        self.move(
            self.move_to_pose(na, target_pose=return_pose, robot=north), robot=north
        )
        if not self.plan_success:
            return self.info
        self.stage = "scanner_lower"
        self.move(
            self.move_by_displacement(
                na,
                z=float(scanner_grasp_pose[2] - self.get_arm_pose(na, robot=north)[2]),
                move_axis="world",
                constraint_pose=self.TRANSLATION_CONSTRAINT,
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.move(self.open_gripper(na, robot=north), robot=north)
        self.stage = "scanner_clear"
        self.move(
            self.move_by_displacement(
                na,
                z=0.1,
                move_axis="world",
                constraint_pose=self.TRANSLATION_CONSTRAINT,
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.stage = "north_reset"
        self.move(self.back_to_origin(na, robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self.scanner_returned = self.check_success(probe="returned")
        self.north_reset = bool(
            np.linalg.norm(
                np.asarray(self.get_arm_pose(na, robot=north)[:3])
                - np.asarray(north.left_original_pose[:3])
            )
            < 0.02
        )
        self.stage = "pack"
        target = np.asarray(self.plate.get_functional_point(0)).copy()
        target[3:] = [1, 0, 0, 0]
        self.move(
            self.place_actor(
                self.tea_box,
                sa,
                target_pose=target,
                pre_dis=0.13,
                dis=0.035,
                pre_dis_axis=[0.0, 0.0, -1.0],
                robot=south,
            ),
            robot=south,
        )
        self.stage = "south_clear"
        self.move(
            self.move_by_displacement(
                sa,
                z=0.1,
                move_axis="world",
                constraint_pose=self.TRANSLATION_CONSTRAINT,
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self._robot_delay(south, 120, save_freq=-1)
        self.stage = "done"
        return self.info

    def check_success(self, probe=None):
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        if probe == "scan":
            target = np.asarray(self.tea_box.get_pose().p)
            fp = np.asarray(self.scanner.get_functional_point(0))
            direction = t3d.quaternions.quat2mat(fp[3:])[:, 2]
            delta = target - fp[:3]
            distance = float(delta @ direction)
            return bool(
                0.0 < distance < 0.07
                and np.linalg.norm(delta - distance * direction) < 0.025
                and (abs(target[0]) < 0.12)
                and (abs(target[1]) < 0.12)
                and (target[2] > table_z + 0.12)
                and (
                    self.south_robot.is_left_gripper_close()
                    if self.south_arm == "left"
                    else self.south_robot.is_right_gripper_close()
                )
                and self.north_robot.is_left_gripper_close()
                and self.get_gripper_actor_contact_position(
                    self.tea_box.get_name(), robot=self.south_robot
                )
                and self.get_gripper_actor_contact_position(
                    self.scanner.get_name(), robot=self.north_robot
                )
            )
        if probe == "returned":
            return bool(
                np.linalg.norm(self.scanner.get_pose().p - self.scanner_start_pose.p)
                < 0.025
                and self.north_robot.is_left_gripper_open()
                and self.check_actors_contact(self.scanner.get_name(), "table")
                and (
                    not self.get_gripper_actor_contact_position(
                        self.scanner.get_name(), robot=self.north_robot
                    )
                )
            )
        self.scan_completed = self.scan_completed or self.check_success(probe="scan")
        delta = self.tea_box.get_pose().p - self.plate.get_pose().p
        return bool(
            self.scan_completed
            and np.linalg.norm(delta[:2]) < 0.045
            and (0.0 < delta[2] < 0.055)
            and (
                self.south_robot.is_left_gripper_open()
                if self.south_arm == "left"
                else self.south_robot.is_right_gripper_open()
            )
            and self.check_actors_contact(
                self.tea_box.get_name(), self.plate.get_name()
            )
            and (
                not self.get_gripper_actor_contact_position(
                    self.tea_box.get_name(), robot=self.south_robot
                )
            )
        )
