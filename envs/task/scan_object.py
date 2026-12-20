"""North bell click followed by a south object-scanning task."""

import numpy as np
import sapien
import transforms3d as t3d
from .base_task import Base_Task
from ..utils import ArmTag, create_actor


class scan_object(Base_Task):
    """Click a bell in the north, then scan an object in the south."""

    BELL_MODEL_IDS = (0, 1)
    SCANNER_MODEL_IDS = (0,)
    OBJECT_MODEL_IDS = (0, 1, 2, 3, 4, 5)
    SCAN_ALIGNMENT_TOLERANCE = 0.08

    def setup_demo(self, **kwargs):
        self._requested_bell_model_id = kwargs.get("bell_model_id")
        self._requested_scanner_model_id = kwargs.get("scanner_model_id")
        self._requested_object_model_id = kwargs.get("object_model_id")
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create separated north bell and south scanner workspaces."""
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        scanner_on_left = bool(np.random.randint(2) == 0)
        left_x = float(np.random.uniform(-0.1, -0.07))
        right_x = float(np.random.uniform(0.07, 0.1))
        scanner_x = left_x if scanner_on_left else right_x
        object_x = right_x if scanner_on_left else left_x
        self.scanner_model_id = int(
            np.random.choice(self.SCANNER_MODEL_IDS)
            if self._requested_scanner_model_id is None
            else self._requested_scanner_model_id
        )
        if self.scanner_model_id not in self.SCANNER_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.object_model_id = int(
            np.random.choice(self.OBJECT_MODEL_IDS)
            if self._requested_object_model_id is None
            else self._requested_object_model_id
        )
        if self.object_model_id not in self.OBJECT_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.bell_model_id = int(
            np.random.choice(self.BELL_MODEL_IDS)
            if self._requested_bell_model_id is None
            else self._requested_bell_model_id
        )
        if self.bell_model_id not in self.BELL_MODEL_IDS:
            raise ValueError("Invalid model ID")
        self.scanner = create_actor(
            scene=self,
            pose=sapien.Pose(
                [scanner_x, float(np.random.uniform(-0.15, -0.11)), table_z],
                [0.0, 0.0, 0.707, 0.707],
            ),
            modelname="024_scanner",
            model_id=self.scanner_model_id,
            convex=True,
        )
        self.scanner.set_name("south_scanner")
        self.scan_object = create_actor(
            scene=self,
            pose=sapien.Pose(
                [object_x, float(np.random.uniform(-0.15, -0.11)), table_z],
                [0.5, 0.5, 0.5, 0.5],
            ),
            modelname="112_tea-box",
            model_id=self.object_model_id,
            convex=True,
        )
        self.scan_object.set_name("south_scan_object")
        bell_xy = [
            float(np.random.uniform(0.08, 0.12)),
            float(np.random.uniform(0.14, 0.17)),
        ]
        self.north_bell = create_actor(
            scene=self,
            pose=sapien.Pose([bell_xy[0], bell_xy[1], table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="050_bell",
            model_id=self.bell_model_id,
            convex=True,
            is_static=True,
        )
        self.north_bell.set_name("north_bell")
        for actor, padding in (
            (self.scanner, 0.07),
            (self.scan_object, 0.07),
            (self.north_bell, 0.05),
        ):
            self.add_prohibit_area(actor, padding=padding)
        self.north_arm = ArmTag("left")
        self.south_scanner_arm = ArmTag("left" if scanner_x < 0 else "right")
        self.south_object_arm = self.south_scanner_arm.opposite
        self.north_bell_clicked = False
        self.south_scan_completed = False

    def play_once(self):
        self.info["info"] = {
            "{A}": f"050_bell/base{self.bell_model_id}",
            "{B}": f"112_tea-box/base{self.object_model_id}",
            "{C}": f"024_scanner/base{self.scanner_model_id}",
            "{a}": str(self.north_arm),
            "{b}": str(self.south_object_arm),
            "{c}": str(self.south_scanner_arm),
        }
        robot = self.north_robot
        self.move(
            self.grasp_actor(
                self.north_bell,
                self.north_arm,
                pre_grasp_dis=0.1,
                grasp_dis=0.1,
                contact_point_id=0,
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.north_arm, z=-0.045, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        self.north_bell_clicked = self.check_success(probe="bell")
        self.move(
            self.move_by_displacement(
                self.north_arm, z=0.045, move_axis="world", robot=robot
            ),
            robot=robot,
        )
        if not self.plan_success or not self.north_bell_clicked:
            return self.info
        robot = self.south_robot
        self.move(
            self.grasp_actor(
                self.scanner, self.south_scanner_arm, pre_grasp_dis=0.08, robot=robot
            ),
            self.grasp_actor(
                self.scan_object, self.south_object_arm, pre_grasp_dis=0.08, robot=robot
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                self.south_scanner_arm,
                x=0.05 if self.south_scanner_arm == "right" else -0.05,
                z=0.13,
                robot=robot,
            ),
            self.move_by_displacement(
                self.south_object_arm,
                x=0.05 if self.south_object_arm == "right" else -0.05,
                z=0.13,
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        object_target_pose = (
            [-0.03, -0.02, 0.95, 0.707, 0.0, -0.707, 0.0]
            if self.south_object_arm == "left"
            else [0.03, -0.02, 0.95, 0.707, 0.0, 0.707, 0.0]
        )
        self.move(
            self.place_actor(
                self.scan_object,
                self.south_object_arm,
                target_pose=object_target_pose,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.place_actor(
                self.scanner,
                self.south_scanner_arm,
                target_pose=self.scan_object.get_functional_point(1),
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.05,
                is_open=False,
                robot=robot,
            ),
            robot=robot,
        )
        if not self.plan_success:
            return self.info
        self.south_scan_completed = self.check_success(probe="scan")
        return self.info

    def check_success(self, probe=None):
        if probe == "bell":
            target = np.asarray(self.north_bell.get_contact_point(0)[:3], dtype=float)
            for position in self.get_gripper_actor_contact_position(
                self.north_bell.get_name(), robot=self.north_robot
            ):
                position = np.asarray(position, dtype=float)
                if (
                    np.all(np.abs(position[:2] - target[:2]) < [0.035, 0.035])
                    and abs(position[2] - target[2]) < 0.04
                ):
                    return True
            return False
        if probe == "scan":
            object_position = np.asarray(self.scan_object.get_pose().p)
            scanner_pose = np.asarray(self.scanner.get_functional_point(0))
            target_vector = t3d.quaternions.quat2mat(scanner_pose[-4:]) @ np.array(
                [0.0, 0.0, -1.0]
            )
            object_to_scanner = scanner_pose[:3] - object_position
            distance = float(np.dot(target_vector, object_to_scanner))
            projected_object = object_position + distance * target_vector
            return bool(
                np.all(
                    np.abs(projected_object - scanner_pose[:3])
                    < self.SCAN_ALIGNMENT_TOLERANCE
                )
                and 0.0 < distance < 0.07
                and self.south_robot.is_left_gripper_close()
                and self.south_robot.is_right_gripper_close()
            )
        if not self.north_bell_clicked:
            self.north_bell_clicked = self.check_success(probe="bell")
        self.south_scan_completed = self.check_success(probe="scan")
        return bool(self.north_bell_clicked and self.south_scan_completed)


__all__ = ["scan_object"]
