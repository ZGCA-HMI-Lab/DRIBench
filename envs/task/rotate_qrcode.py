"""Fixed initial scene for the dual QR-code task."""

import sapien
import numpy as np
from .base_task import Base_Task
from ..utils import cal_quat_dis, create_actor


class rotate_qrcode(Base_Task):
    """Place a QR-code board south and a bottle north on the tabletop."""

    def setup_demo(self, **kwargs):
        self._requested_qrcode_model_id = kwargs.pop("qrcode_model_id", None)
        self._requested_bottle_model_id = kwargs.pop("bottle_model_id", None)
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        """Create the two randomly positioned tabletop actors.

        In this scene ``y < 0`` is the south side and ``y > 0`` is the north
        side. The z coordinate is local to the tabletop; ``create_actor``
        applies the task's table-height bias.
        """
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        object_orientation = [0.5, 0.5, 0.5, 0.5]
        qrcode_xy = [
            float(np.random.uniform(-0.2, -0.05)),
            float(np.random.uniform(-0.12, 0)),
        ]
        bottle_xy = [
            float(np.random.uniform(0.13, 0.15)),
            float(np.random.uniform(0.07, 0.09)),
        ]
        self.qrcode_model_id = (
            int(self._requested_qrcode_model_id)
            if self._requested_qrcode_model_id is not None
            else int(np.random.choice([0, 1, 2]))
        )
        self.bottle_model_id = (
            int(self._requested_bottle_model_id)
            if self._requested_bottle_model_id is not None
            else 22
        )
        self.qrcode = create_actor(
            scene=self,
            pose=sapien.Pose([qrcode_xy[0], qrcode_xy[1], table_z], object_orientation),
            modelname="070_paymentsign",
            model_id=self.qrcode_model_id,
            convex=True,
            is_static=False,
        )
        self.qrcode.set_name("qrcode")
        self.qrcode.set_mass(0.05)
        self.bottle = create_actor(
            scene=self,
            pose=sapien.Pose(
                [bottle_xy[0], bottle_xy[1], table_z], [0.66, 0.66, -0.25, -0.25]
            ),
            modelname="001_bottle",
            model_id=self.bottle_model_id,
            convex=True,
            is_static=False,
        )
        self.bottle.set_name("bottle")
        self.bottle.set_mass(0.01)
        self.add_prohibit_area(self.qrcode, padding=0.06)
        self.add_prohibit_area(self.bottle, padding=0.04)

    def play_once(self):
        """Rotate the south QR code in place, then lift the north bottle."""
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        south_qrcode_arm = "left" if self.qrcode.get_pose().p[0] < 0 else "right"
        north_bottle_arm = "left" if self.bottle.get_pose().p[0] > 0 else "right"
        self.south_qrcode_arm = south_qrcode_arm
        self.north_bottle_arm = north_bottle_arm
        self.move(
            self.grasp_actor(
                self.qrcode,
                south_qrcode_arm,
                pre_grasp_dis=0.05,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        self.move(
            self.grasp_actor(
                self.bottle,
                north_bottle_arm,
                pre_grasp_dis=0.08,
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        self.move(
            self.move_by_displacement(
                south_qrcode_arm, z=0.07, move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        self.move(
            self.move_by_displacement(
                north_bottle_arm, z=0.1, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        target_x = -0.2 if self.qrcode.get_pose().p[0] < 0 else 0.2
        qrcode_target_pose = [
            target_x,
            -0.15,
            table_z + self.table_z_bias,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.move(
            self.place_actor(
                self.qrcode,
                south_qrcode_arm,
                target_pose=qrcode_target_pose,
                pre_dis=0.07,
                dis=0.01,
                is_open=True,
                robot=self.south_robot,
                constrain="align",
            ),
            robot=self.south_robot,
        )
        self.info["info"] = {
            "{A}": f"070_paymentsign/base{self.qrcode_model_id}",
            "{B}": f"001_bottle/base{self.bottle_model_id}",
        }
        return self.info

    def check_success(self):
        """Check QR-code rotation, QR-code table placement, and bottle lift."""
        if self.stage_success_tag:
            return True
        qrcode_pose = self.qrcode.get_pose()
        target_qrcode_quat = np.asarray([0.707, 0.707, 0.0, 0.0])
        qrcode_rotated = cal_quat_dis(qrcode_pose.q, target_qrcode_quat) <= 0.05
        qrcode_on_table = self.check_actors_contact(self.qrcode.get_name(), "table")
        bottle_off_table = not self.check_actors_contact(
            self.bottle.get_name(), "table"
        )
        self.stage_success_tag = bool(
            qrcode_rotated and qrcode_on_table and bottle_off_table
        )
        return self.stage_success_tag


__all__ = ["rotate_qrcode"]
