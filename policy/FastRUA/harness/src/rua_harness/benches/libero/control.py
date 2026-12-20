"""Moving LIBERO's Panda through its official controller (server side).

Every step sends LIBERO's 7-dim action of robosuite's BASIC composite controller with the arm under
OSC_POSE (delta input, base frame) and the gripper under GRIP:

    arm[0:6] (OSC_POSE deltas) | gripper[6] (sign)

The arm and the gripper move as :mod:`rua_harness.benches.arm` describes.
"""

from __future__ import annotations

import numpy as np

from ..arm import DT, Arm
from . import protocol as P

if abs(DT - P.STEP_S) > 1e-9:
    raise RuntimeError("the arm control assumes LIBERO's control period")

#: lowest the grasp point may be asked to go (arm frame: the table or floor the robot works on is
#: near z = 0 in every LIBERO scene)
FLOOR_Z = -0.05


class Robot(Arm):
    """The arm and gripper of one episode.  Rebuild after every reset."""

    def __init__(self, sim, log=None):
        robot = sim.rs.robots[0]
        if int(sim.rs.action_dim) != 7:
            raise RuntimeError(f"unexpected action dim {sim.rs.action_dim}")
        if hasattr(robot, "composite_controller"):
            osc, gripper = robot.composite_controller.part_controllers["right"], robot.gripper["right"]
        else:
            from types import SimpleNamespace

            # robosuite 1.4's single-arm OSC takes pose deltas in world axes.
            old = robot.controller
            osc = SimpleNamespace(name=old.name, input_type="delta" if old.use_delta else "absolute",
                                  origin_ori=np.eye(3), kp=old.kp, kd=old.kd,
                                  input_min=old.input_min, input_max=old.input_max,
                                  output_min=old.output_min, output_max=old.output_max)
            gripper = robot.gripper
        super().__init__(sim, osc, gripper, log=log)

    def action(self, arm6: np.ndarray, grip: float, **extra) -> np.ndarray:
        out = np.zeros(7)
        out[0:6] = arm6
        out[6] = grip
        return out
