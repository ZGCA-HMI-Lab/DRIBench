"""Dual task: click the north bell and strike a south block with a hammer."""
import sapien
import numpy as np
from .base_task import Base_Task
from ..utils import create_actor, create_box


class beat_block_hammer(Base_Task):
    def setup_demo(self, **kwargs):
        bell_model_ids = (0, 1)
        self.bell_model_id = int(kwargs.get("bell_model_id", 0))
        if self.bell_model_id not in bell_model_ids:
            raise ValueError(f"bell_model_id must be one of {bell_model_ids}")
        # One layout is sampled per episode, so replaying a seed gives the
        # same hammer/block initial positions.
        rng = np.random.default_rng(int(kwargs.get("seed", 0)))
        hammer_x_ranges = ((-0.18, -0.08), (0.08, 0.18))
        hammer_range = hammer_x_ranges[int(rng.integers(len(hammer_x_ranges)))]
        self.hammer_xy = np.array([rng.uniform(*hammer_range), -0.06])
        self.block_xy = np.array([
            rng.uniform(-0.05, 0.05),
            rng.uniform(-0.12, -0.08),
        ])
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        # Actor creation adds table_z_bias; use the nominal surface here.
        table_z = float(self.table.get_pose().p[2] - self.table_z_bias) + 0.001
        self.initial_positions = {
            "bell": [0.05, 0.18, table_z],
            "hammer": self.hammer_xy.tolist(),
            "block": self.block_xy.tolist(),
        }
        self.bell = create_actor(
            scene=self,
            pose=sapien.Pose([0.05, 0.18, table_z], [0.5, 0.5, 0.5, 0.5]),
            modelname="050_bell",
            model_id=self.bell_model_id,
            convex=True,
            is_static=True,
        )
        self.bell.set_name("north_bell")
        self.add_prohibit_area(self.bell, padding=0.05)
        self.bell_clicked = False

        self.hammer = create_actor(
            scene=self,
            pose=sapien.Pose(
                [*self.hammer_xy, table_z + 0.042], [0, 0, 0.995, 0.105]
            ),
            modelname="020_hammer",
            model_id=0,
            convex=True,
            is_static=False,
        )
        self.hammer.set_name("south_hammer")
        self.hammer.set_mass(0.001)
        block_half_size = (0.025, 0.025, 0.025)
        self.block = create_box(
            scene=self,
            pose=sapien.Pose(
                [*self.block_xy, table_z + block_half_size[2]], [1, 0, 0, 0]
            ),
            half_size=block_half_size,
            color=(1, 0, 0),
            name="south_block",
            is_static=True,
        )
        self.add_prohibit_area(self.hammer, padding=0.10)
        self.add_prohibit_area(self.block, padding=0.05)
        self.hammer_placed = False

    def play_once(self):
        north_robot = self.north_robot
        north_arm = "right" if self.bell.get_pose().p[0] < 0 else "left"
        click = self.grasp_actor(
            self.bell, north_arm, pre_grasp_dis=0.10, grasp_dis=0.10,
            contact_point_id=0, robot=north_robot,
        )
        if click is None or not click[2]:
            self.plan_success = False
            return self.info
        self.move(click, robot=north_robot)
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                north_arm, z=-0.045, move_axis="world", robot=north_robot
            ),
            robot=north_robot,
        )
        target = np.asarray(self.bell.get_contact_point(0)[:3], dtype=float)
        clicked = any(
            np.all(np.abs(np.asarray(p)[:2] - target[:2]) < 0.035)
            and abs(np.asarray(p)[2] - target[2]) < 0.04
            for p in self.get_gripper_actor_contact_position(
                self.bell.get_name(), robot=north_robot
            )
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                north_arm, z=0.045, move_axis="world", robot=north_robot
            ),
            robot=north_robot,
        )
        self.move(self.back_to_origin(north_arm, robot=north_robot), robot=north_robot)
        self.bell_clicked = bool(clicked and self.plan_success)
        self.north_arm = north_arm
        if not self.bell_clicked:
            return self.info

        south_robot = self.south_robot
        # Choose the arm on the hammer's side, rather than the central block's.
        south_arm = "left" if self.hammer.get_pose().p[0] < 0 else "right"
        grasp = self.grasp_actor(
            self.hammer, south_arm, pre_grasp_dis=0.12, grasp_dis=0.01,
            contact_point_id=0, robot=south_robot,
        )
        if grasp is None or not grasp[2]:
            self.plan_success = False
            return self.info
        self.move(grasp, robot=south_robot)
        if not self.plan_success:
            return self.info
        self.move(
            self.move_by_displacement(
                south_arm, z=0.07, move_axis="arm", robot=south_robot
            ),
            robot=south_robot,
        )
        if not self.plan_success:
            return self.info
        self.move(
            self.place_actor(
                self.hammer,
                target_pose=self.block.get_functional_point(1, "pose"),
                arm_tag=south_arm, functional_point_id=0,
                pre_dis=0.06, dis=0.0, is_open=False, robot=south_robot,
            ),
            robot=south_robot,
        )
        self.hammer_placed = bool(self.plan_success and self.check_success())
        self.south_arm = south_arm
        self.info["info"] = {
            "{A}": f"050_bell/base{self.bell_model_id}", "{a}": north_arm,
            "{B}": "020_hammer/base0", "{b}": south_arm,
        }
        return self.info

    def check_success(self):
        hammer_p = self.hammer.get_functional_point(0, "pose").p
        block_p = self.block.get_functional_point(1, "pose").p
        # Retain the bell event after the north arm has returned to origin.
        if not self.bell_clicked:
            target = np.asarray(self.bell.get_contact_point(0)[:3], dtype=float)
            self.bell_clicked = any(
                np.all(np.abs(np.asarray(p)[:2] - target[:2]) < 0.035)
                and abs(np.asarray(p)[2] - target[2]) < 0.04
                for p in self.get_gripper_actor_contact_position(
                    self.bell.get_name(), robot=self.north_robot
                )
            )
        return bool(
            self.bell_clicked
            and np.all(np.abs(hammer_p[:2] - block_p[:2]) < 0.04)
            and self.check_actors_contact(
                self.hammer.get_name(), self.block.get_name()
            )
        )
