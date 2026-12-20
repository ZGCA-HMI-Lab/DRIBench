"""Sequential table setting: north places a cup, then south places a tea box."""

import numpy as np
import sapien
from .base_task import Base_Task
from ..utils import create_actor


class table_setting(Base_Task):
    """North places a cup on a plate, then south places tea beside it."""

    CUP_MODEL_ID = 0
    PLATE_MODEL_ID = 0
    TEA_BOX_MODEL_IDS = (0, 1, 2, 3, 4, 5)

    def setup_demo(self, **kwargs):
        self._requested_tea_box_model_id = kwargs.get("tea_box_model_id")
        self.cup_x_regions = tuple(kwargs.get("cup_x_regions", ((-0.13, -0.11),)))
        self.cup_y_range = tuple(kwargs.get("cup_y_range", (0.19, 0.21)))
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor helpers add table_z_bias; derive the table height before that bias.
        table_z = (
            round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        )
        self.tea_box_model_id = int(
            np.random.choice(self.TEA_BOX_MODEL_IDS)
            if self._requested_tea_box_model_id is None
            else self._requested_tea_box_model_id
        )
        if self.tea_box_model_id not in self.TEA_BOX_MODEL_IDS:
            raise ValueError("Invalid model ID")
        plate_pose = sapien.Pose([0.0, 0.0, table_z], [0.5, 0.5, 0.5, 0.5])
        self.plate = create_actor(
            scene=self,
            pose=plate_pose,
            modelname="003_plate",
            model_id=self.PLATE_MODEL_ID,
            scale=[0.025, 0.025, 0.025],
            convex=True,
            is_static=True,
        )
        self.plate.set_name("plate")
        cup_x_range = self.cup_x_regions[
            int(np.random.randint(len(self.cup_x_regions)))
        ]
        cup_xy = [
            float(np.random.uniform(*cup_x_range)),
            float(np.random.uniform(*self.cup_y_range)),
        ]
        tea_xy = [
            float(
                np.random.choice(
                    [np.random.uniform(-0.15, -0.1), np.random.uniform(0.1, 0.15)]
                )
            ),
            float(np.random.uniform(-0.23, -0.19)),
        ]
        upright = [0.5, 0.5, 0.5, 0.5]
        self.cup = create_actor(
            scene=self,
            pose=sapien.Pose([*cup_xy, table_z], upright),
            modelname="021_cup",
            model_id=self.CUP_MODEL_ID,
            convex=True,
            is_static=False,
        )
        self.cup.set_name("table_setting_cup")
        self.cup.set_mass(0.05)
        self.tea_box = create_actor(
            scene=self,
            pose=sapien.Pose([*tea_xy, table_z], upright),
            modelname="112_tea-box",
            model_id=self.tea_box_model_id,
            convex=True,
            is_static=False,
        )
        self.tea_box.set_name("tea_box")
        self.tea_box.set_mass(0.05)
        self.add_prohibit_area(self.cup, padding=0.05)
        self.add_prohibit_area(self.tea_box, padding=0.05)
        self.cup_start_z = float(self.cup.get_pose().p[2])
        self.tea_box_start_z = float(self.tea_box.get_pose().p[2])
        self.cup_placed = False
        self.tea_box_placed = False
        self.cup_target = np.asarray(
            self.plate.get_functional_point(0, "list"), dtype=float
        )
        self.cup_target[0] = 0.0
        self.cup_target[1] = 0.04
        self.tea_target = np.array(
            [0.0, -0.04, table_z + self.table_z_bias, 0.5, 0.5, 0.5, 0.5]
        )

    def play_once(self):
        arm = "left" if self.cup.get_pose().p[0] > 0 else "right"
        self.move(
            self.grasp_actor(
                self.cup,
                arm,
                pre_grasp_dis=0.05,
                grasp_dis=0.0,
                contact_point_id=0 if arm == "right" else 2,
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                arm, z=0.08, move_axis="world", robot=self.north_robot
            ),
            robot=self.north_robot,
        )
        if not self.plan_success:
            return self.info
        plate_component = self.plate.actor.find_component_by_type(
            sapien.physx.PhysxRigidStaticComponent
        )
        plate_shapes = plate_component.get_collision_shapes()
        plate_groups = [shape.get_collision_groups() for shape in plate_shapes]
        for shape in plate_shapes:
            shape.set_collision_groups([0, 0, 0, 0])
        p = self.cup.get_pose().p.copy()
        self.move(
            self.move_by_displacement(
                arm,
                x=float(self.cup_target[0] - p[0]),
                y=float(self.cup_target[1] - p[1]),
                move_axis="world",
                robot=self.north_robot,
            ),
            robot=self.north_robot,
        )
        if self.plan_success:
            p = self.cup.get_pose().p.copy()
            self.move(
                self.move_by_displacement(
                    arm,
                    z=float(self.cup_target[2] + 0.05 - p[2]),
                    move_axis="world",
                    robot=self.north_robot,
                ),
                robot=self.north_robot,
            )
        for shape, groups in zip(plate_shapes, plate_groups):
            shape.set_collision_groups(groups)
        if not self.plan_success:
            return self.info
        self.move(
            self.open_gripper(arm, robot=self.north_robot), robot=self.north_robot
        )
        self._robot_delay(self.north_robot, 40)
        self.cup_placed = bool(
            np.linalg.norm(self.cup.get_pose().p[:2] - np.asarray(self.cup_target[:2]))
            < 0.04
        )
        if self.cup_placed:
            self.plan_success = True
            self.move(
                self.back_to_origin(arm, robot=self.north_robot), robot=self.north_robot
            )
            self.plan_success = True
        if not self.cup_placed:
            return self.info
        arm = "left" if self.tea_box.get_pose().p[0] < 0 else "right"
        self.move(
            self.grasp_actor(
                self.tea_box,
                arm,
                pre_grasp_dis=0.08,
                grasp_dis=0.0,
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                arm, z=0.12, move_axis="world", robot=self.south_robot
            ),
            robot=self.south_robot,
        )
        if not self.plan_success:
            return self.info
        plate_component = self.plate.actor.find_component_by_type(
            sapien.physx.PhysxRigidStaticComponent
        )
        plate_shapes = plate_component.get_collision_shapes()
        plate_groups = [shape.get_collision_groups() for shape in plate_shapes]
        for shape in plate_shapes:
            shape.set_collision_groups([0, 0, 0, 0])
        p = self.tea_box.get_pose().p.copy()
        self.move(
            self.move_by_displacement(
                arm,
                x=float(self.tea_target[0] - p[0]),
                y=float(self.tea_target[1] - p[1]),
                move_axis="world",
                robot=self.south_robot,
            ),
            robot=self.south_robot,
        )
        if self.plan_success:
            p = self.tea_box.get_pose().p.copy()
            self.move(
                self.move_by_displacement(
                    arm,
                    z=float(self.tea_target[2] + 0.05 - p[2]),
                    move_axis="world",
                    robot=self.south_robot,
                ),
                robot=self.south_robot,
            )
        for shape, groups in zip(plate_shapes, plate_groups):
            shape.set_collision_groups(groups)
        if not self.plan_success:
            return self.info
        self.move(
            self.open_gripper(arm, robot=self.south_robot), robot=self.south_robot
        )
        self._robot_delay(self.south_robot, 40)
        self.tea_box_placed = bool(
            np.linalg.norm(
                self.tea_box.get_pose().p[:2] - np.asarray(self.tea_target[:2])
            )
            < 0.1
        )
        if not self.tea_box_placed:
            return self.info
        self.info["info"] = {
            "{A}": f"003_plate/base{self.PLATE_MODEL_ID}",
            "{B}": f"021_cup/base{self.CUP_MODEL_ID}",
            "{C}": f"112_tea-box/base{self.tea_box_model_id}",
        }
        return self.info

    def check_success(self):
        return bool(self.cup_placed and self.tea_box_placed)


__all__ = ["table_setting"]
