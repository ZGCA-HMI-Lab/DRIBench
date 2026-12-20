"""Airborne south-to-north tea-box handover and physical face stamping."""
from copy import deepcopy
from functools import partial
from itertools import product

import numpy as np
import sapien
import transforms3d as t3d

from .base_task import Base_Task
from ..utils import create_actor, create_box


class stamp_box(Base_Task):
    def setup_demo(self, **kwargs):
        self._monitor_ready = False
        self.options = kwargs
        self.events = dict(shared_grasp=False, north_only=False, stamped=False,
                           stamp_withdrawn=False)
        # The reactive evaluator queries readiness before its first physics
        # step. No robot holds the box in the initial settled scene; the
        # per-step observer replaces these values after physics advances.
        self.airborne = False
        self.tea_grips = {side: dict(left=False, right=False) for side in ('south', 'north')}
        self.event_steps = {}
        self.event_evidence = {}
        self.last_stamp_contact = None
        self.physics_steps = 0
        self.counts = dict(shared=0, north=0, stamp=0, settled=0)
        self.stage = 'initial'
        # Base_Task invokes this observer after every physics step, including
        # replay and policy actions. Binding it here keeps four task methods.
        self._after_simulation_step = partial(self.check_success, update=True)
        super()._init_task_env_(**kwargs)
        self._monitor_ready = True
        self.info['layout'] = deepcopy(self.layout)

    def load_actors(self):
        table_z = float(self.table.get_pose().p[2] - self.table_z_bias) + 0.001
        rng = np.random.default_rng(int(self.options.get('seed', 0)))
        tea_ranges = np.asarray(self.options.get('tea_xy_range', [[-0.17, 0.17], [-0.20, -0.16]]), dtype=float)
        stamp_ranges = np.asarray(self.options.get('stamp_xy_range', [[-0.10, 0.10], [-0.20, -0.14]]), dtype=float)
        for bounds in (tea_ranges, stamp_ranges):
            if bounds.shape != (2, 2) or not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
                raise ValueError('XY ranges must contain finite [min, max] bounds for X and Y')
        for name in ('tea_position', 'stamp_position'):
            if name in self.options:
                position = np.asarray(self.options[name], dtype=float)
                if position.shape != (3,) or not np.all(np.isfinite(position)):
                    raise ValueError(f'{name} must contain three finite coordinates')
        for _ in range(1000):
            tea = np.asarray(self.options.get('tea_position', [*rng.uniform(tea_ranges[:, 0], tea_ranges[:, 1]), table_z]))
            stamp = np.asarray(self.options.get('stamp_position', [*rng.uniform(stamp_ranges[:, 0], stamp_ranges[:, 1]), table_z]))
            if np.linalg.norm(tea[:2] - stamp[:2]) >= 0.105:
                break
        else:
            raise ValueError('Cannot sample tea and stamp at least 10.5 cm apart')
        self.tea_position, self.stamp_position = tea.tolist(), stamp.tolist()
        self.south_arm = 'left' if tea[0] < 0 else 'right'
        self.north_arm = 'right' if tea[0] < 0 else 'left'
        self.stamp_arm = 'left' if stamp[0] < 0 else 'right'
        self.layout = dict(tea_position=self.tea_position, stamp_position=self.stamp_position,
                           south_arm=self.south_arm, north_arm=self.north_arm, stamp_arm=self.stamp_arm,
                           target_xy=[0.0, 0.16],
                           handover_xy=list(self.options.get('handover_xy', [0.0, 0.0])))
        # Finite rubber fingertip contact patches resist twisting under gravity.
        # This changes contact friction only; no grasp constraints/attachments.
        for robot, arm in ((self.south_robot, 'left'), (self.south_robot, 'right'), (self.north_robot, self.north_arm)):
            for joint, *_ in getattr(robot, f'{arm}_gripper'):
                for shape in joint.child_link.collision_shapes:
                    shape.patch_radius = 0.006
                    shape.min_patch_radius = 0.003
        self.tea_box = create_actor(self, pose=sapien.Pose(
            self.tea_position,
            [0.5, 0.5, 0.5, 0.5]), modelname='112_tea-box', model_id=0, convex=True)
        self.tea_box.set_name('handover_tea_box')
        self.tea_box.set_mass(0.05)
        self.stamp = create_actor(self, pose=sapien.Pose(
            self.stamp_position,
            [0.5, 0.5, 0.5, 0.5]), modelname='100_seal', model_id=0, convex=True)
        self.stamp.set_name('handover_stamp')
        self.stamp.set_mass(0.05)
        self.target = create_box(self, pose=sapien.Pose([0.0, 0.16, table_z + 0.005]),
                                 half_size=[0.085, 0.075, 0.005], color=[0.1, 0.7, 0.2],
                                 name='acceptance_area', is_static=True)
        for actor in (self.tea_box, self.stamp, self.target):
            self.add_prohibit_area(actor, padding=0.05)
            actor.config = deepcopy(actor.config)
        c = np.asarray(self.tea_box.config['center']) * self.tea_box.config['scale']
        h = np.asarray(self.tea_box.config['extents']) * self.tea_box.config['scale'] / 2
        self.tea_center, self.tea_half = c, h
        self.tea_corners = np.array([c + h * v for v in map(np.array, product([-1, 1], repeat=3))])
        # Designated face is local -X; in the initial upright pose it faces south.
        self.face_x = c[0] - h[0]
        face = np.eye(4)
        face[:3, :3] = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        face[:3, 3] = np.array([self.face_x, c[1], c[2]]) / self.tea_box.config['scale']
        self.tea_box.config['functional_matrix'].append(face.tolist())
        # A lower, north-facing grasp leaves the top grasp and south face free.
        rotation = self.tea_box.get_pose().to_transformation_matrix()[:3, :3]
        grasp = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
        if self.north_arm == 'left':
            grasp = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        conversion = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        cp = np.eye(4)
        angle = self.options.get('north_grasp_angle', 0.0)
        tilt = t3d.axangles.axangle2mat([1, 0, 0], angle)
        cp[:3, :3] = rotation.T @ tilt @ grasp @ conversion.T
        cp[:3, 3] = np.array(self.options.get('north_contact', [0.65, 0.45, 0]))
        self.tea_box.config['contact_points_pose'].append(cp.tolist())
        for point in self.tea_box.config['contact_points_pose'][0:4]:
            point[0][3] = self.options.get('south_contact_x', -0.4)
        # Bottom of the stamp, with outward local -Y normal.
        fp = np.eye(4)
        fp[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        sc = np.asarray(self.stamp.config['center']) * self.stamp.config['scale']
        sh = np.asarray(self.stamp.config['extents']) * self.stamp.config['scale'] / 2
        self.stamp_center, self.stamp_half = sc, sh
        self.stamp_bottom = sc[1] - sh[1]
        fp[:3, 3] = [0, self.stamp_bottom / self.stamp.config['scale'][1], 0]
        self.stamp.config['functional_matrix'] = [fp.tolist()]

    def play_once(self):
        (south, north) = (self.south_robot, self.north_robot)
        (sa, na) = (self.south_arm, self.north_arm)
        self.info['info'] = {'{A}': '112_tea-box/base0', '{B}': '100_seal/base0', '{C}': 'green acceptance area'}
        self.stage = 'tea_grasp'
        self.move(
            self.grasp_actor(
                self.tea_box,
                sa,
                pre_grasp_dis=0.08,
                contact_point_id=[0, 1, 2, 3],
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.stage = 'tea_lift'
        self.move(
            self.move_by_displacement(
                sa,
                z=self.options.get('tea_lift_height', 0.12),
                constraint_pose=[1, 1, 1, 0, 0, 0],
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        if not self.airborne or not self.tea_grips['south'][sa]:
            return self.info
        p = self.tea_box.get_pose().p
        middle = self.options.get('handover_xy', [0.0, 0.0])
        self.stage = 'handover_present'
        self.move(
            self.move_by_displacement(sa, x=middle[0] - p[0], y=middle[1] - p[1], robot=south),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.stage = 'north_grasp'
        self.move(
            self.grasp_actor(
                self.tea_box,
                na,
                contact_point_id=8,
                pre_grasp_dis=0.07,
                grasp_dis=self.options.get('north_grasp_dis', 0.0),
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        if not (self.events['shared_grasp'] and self.airborne and self.tea_grips['north'][na] and self.tea_grips['south'][sa]):
            return self.info
        self.stage = 'south_release'
        self.move(self.open_gripper(sa, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = 'south_clear'
        self.move(self.move_by_displacement(sa, z=0.03, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = 'south_clear_back'
        self.move(self.move_by_displacement(sa, y=-0.18, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        if not self.plan_success or not self.events['north_only'] or (not self.airborne) or (not self.tea_grips['north'][na]):
            return self.info
        self.stage = 'north_clear_back'
        self.move(
            self.move_by_displacement(
                na,
                y=self.options.get('north_handover_retreat', 0.05),
                move_axis='world',
                constraint_pose=[1, 1, 1, 0, 0, 0],
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        if not self.airborne or not self.tea_grips['north'][na]:
            return self.info
        self.stage = 'south_reset'
        self.move(self.back_to_origin(sa, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        face_pose = self.tea_box.get_functional_point(2, 'pose')
        facing_south = face_pose.p.tolist() + [0.70710678, 0.70710678, 0, 0]
        self.stage = 'north_present_face'
        self.move(
            self.place_actor(
                self.tea_box,
                na,
                target_pose=facing_south,
                functional_point_id=2,
                pre_dis=0,
                dis=0,
                is_open=False,
                constrain='align',
                actor_axis=[0, 1, 0],
                align_axis=[0, 0, 1],
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        sa = self.stamp_arm
        self.stage = 'stamp_grasp'
        self.move(self.grasp_actor(self.stamp, sa, pre_grasp_dis=0.08, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        stamp_ee = np.asarray(self.get_arm_pose(sa, robot=south)).copy()
        self.stage = 'stamp_lift'
        self.move(self.move_by_displacement(sa, z=0.15, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        tea = self.tea_box.get_pose().to_transformation_matrix()
        face = self.tea_center.copy()
        face[0] = self.face_x
        point = tea[:3, :3] @ face + tea[:3, 3]
        r = np.column_stack((tea[:3, 2], -tea[:3, 1], tea[:3, 0]))
        target = point.tolist() + t3d.quaternions.mat2quat(r).tolist()
        self.stage = 'stamp_approach'
        self.move(
            self.place_actor(
                self.stamp,
                sa,
                target_pose=target,
                functional_point_id=0,
                pre_dis=0.06,
                dis=0.006,
                pre_dis_axis='fp',
                constrain='free',
                is_open=False,
                robot=south,
            ),
            robot=south,
        )
        if not self.plan_success:
            return self.info
        self.stage = 'stamp_press'
        self.move(self.move_by_displacement(sa, y=0.012, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self._robot_delay(south, 30)
        if not self.events['stamped']:
            return self.info
        self.stage = 'stamp_withdraw'
        self.move(self.move_by_displacement(sa, y=-0.12, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        raised = stamp_ee.copy()
        raised[2] += 0.15
        self.stage = 'stamp_return'
        self.move(self.move_to_pose(sa, target_pose=raised, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = 'stamp_lower'
        self.move(self.move_to_pose(sa, target_pose=stamp_ee, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = 'stamp_release'
        self.move(self.open_gripper(sa, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        self.stage = 'south_retreat'
        self.move(self.move_by_displacement(sa, z=0.12, robot=south), robot=south)
        if not self.plan_success:
            return self.info
        if not self.plan_success or not self.events['stamp_withdrawn']:
            return self.info
        # Stand the long axis upright in two stages to limit wrist rotation.
        (north, na) = (self.north_robot, self.north_arm)
        if not all(self.events.values()) or not self.tea_grips['north'][na]:
            return self.info
        p = self.tea_box.get_pose().p
        face_z = self.tea_box.get_functional_point(2, 'pose').p[2]
        place_z = self.table.get_pose().p[2] + 0.061
        self.stage = 'north_orient_half'
        self.move(
            self.place_actor(
                self.tea_box,
                na,
                target_pose=[float(p[0]), float(p[1]), float((face_z + place_z) / 2), 0.3826834324, 0.9238795325, 0, 0],
                functional_point_id=2,
                pre_dis=0,
                dis=0,
                is_open=False,
                constrain='free',
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        p = self.tea_box.get_pose().p
        self.stage = 'north_orient_place'
        self.move(
            self.place_actor(
                self.tea_box,
                na,
                target_pose=[float(p[0]), float(p[1]), self.table.get_pose().p[2] + 0.061, 0, 1, 0, 0],
                functional_point_id=2,
                pre_dis=0,
                dis=0,
                is_open=False,
                constrain='align',
                actor_axis=[0, 1, 0],
                align_axis=[0, -1, 0],
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        p = self.tea_world_corners.mean(axis=0)
        t = self.target.get_pose().p
        self.stage = 'north_transport'
        self.move(
            self.move_by_displacement(na, x=t[0] - p[0], y=t[1] - p[1], robot=north),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.stage = 'north_lower'
        self.move(
            self.move_by_displacement(
                na,
                z=t[2] + 0.007 - self.tea_world_corners[:, 2].min(),
                robot=north,
            ),
            robot=north,
        )
        if not self.plan_success:
            return self.info
        self.stage = 'north_release'
        self.move(self.open_gripper(na, robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self.stage = 'north_retreat'
        self.move(self.move_by_displacement(na, y=0.1, robot=north), robot=north)
        if not self.plan_success:
            return self.info
        self._robot_delay(north, 150)
        self.stage = 'finished'
        return self.info

    def check_success(self, update=False):
        """Observe ordered physical events on simulation steps; query without ticking."""
        if not update or not self._monitor_ready:
            return self.counts['settled'] >= 50
        self.physics_steps += 1
        tea_pose = self.tea_box.get_pose()
        tea = tea_pose.to_transformation_matrix()
        self.tea_world_corners = self.tea_corners @ tea[:3, :3].T + tea_pose.p
        # Zero-impulse overlap is insufficient for a grasp or stamp. Preserve
        # link identity and require both fingers of the same arm to hold an actor.
        contacts = [
            (contact, [point for point in contact.points
                       if np.linalg.norm(point.impulse) > 1e-7])
            for contact in self.get_step_contacts()
        ]
        grips, touching = {}, {}
        for name, actor in (('tea', self.tea_box), ('stamp', self.stamp)):
            grips[name] = {}
            touching[name] = {}
            for side, robot in (('south', self.south_robot), ('north', self.north_robot)):
                grips[name][side] = {}
                touching[name][side] = False
                for arm in ('left', 'right'):
                    fingers = [joint.child_link for joint, *_
                               in getattr(robot, f'{arm}_gripper')]
                    touched = set()
                    for contact, points in contacts:
                        if not points:
                            continue
                        for index in (0, 1):
                            if contact.bodies[index].entity == actor.actor:
                                touched.update(
                                    finger_id for finger_id, finger in enumerate(fingers)
                                    if contact.bodies[1 - index] == finger
                                )
                    grips[name][side][arm] = bool(fingers) and len(touched) == len(fingers)
                    touching[name][side] |= bool(touched)
        self.tea_grips = grips['tea']
        north = any(grips['tea']['north'].values())
        south = any(grips['tea']['south'].values())
        south_any = touching['tea']['south']
        stamp_held = any(grips['stamp']['south'].values())
        tea_target_contact = any(
            {body.entity for body in contact.bodies} == {self.tea_box.actor, self.target.actor}
            and bool(points) for contact, points in contacts
        )
        tea_stamp_contact = any(
            {body.entity for body in contact.bodies} == {self.tea_box.actor, self.stamp.actor}
            and bool(points) for contact, points in contacts
        )
        table_z = float(self.table.get_pose().p[2] - self.table_z_bias) + 0.001
        lowest_z = self.tea_world_corners[:, 2].min()
        clearance = float(lowest_z - table_z - self.table_z_bias)
        self.airborne = bool(
            lowest_z > table_z + self.table_z_bias + 0.025
            and not self.check_actors_contact(self.tea_box.get_name(), 'table')
            and not tea_target_contact
        )
        air = self.airborne
        in_middle = np.all(np.abs(tea_pose.p[:2]) < [0.22, 0.12])
        # Evaluate and latch in order, retaining the original consecutive-step
        # thresholds. A normal success query never advances these counters.
        for event in ('shared_grasp', 'north_only', 'stamped', 'stamp_withdrawn'):
            if event == 'shared_grasp':
                self.counts['shared'] = self.counts['shared'] + 1 if air and in_middle and north and south else 0
                observed = self.counts['shared'] >= 5
            elif event == 'north_only':
                self.counts['north'] = self.counts['north'] + 1 if air and north and not south_any else 0
                observed = self.events['shared_grasp'] and self.counts['north'] >= 15
            elif event == 'stamped':
                stamping = False
                if self.events['north_only'] and air and north and not south_any and stamp_held:
                    stamp = self.stamp.get_pose().to_transformation_matrix()
                    face_normal, end_normal = -tea[:3, 0], -stamp[:3, 1]
                    if face_normal[1] <= -0.75 and face_normal @ end_normal <= -0.9:
                        for contact, points in contacts:
                            if {body.entity for body in contact.bodies} != {self.tea_box.actor, self.stamp.actor}:
                                continue
                            for point in points:
                                a = tea[:3, :3].T @ (point.position - tea[:3, 3])
                                b = stamp[:3, :3].T @ (point.position - stamp[:3, 3])
                                if (abs(a[0] - self.face_x) < 0.004
                                        and np.all(np.abs(a[1:] - self.tea_center[1:]) < self.tea_half[1:] - 0.003)
                                        and abs(b[1] - self.stamp_bottom) < 0.004
                                        and np.all(np.abs(b[[0, 2]] - self.stamp_center[[0, 2]])
                                                   < self.stamp_half[[0, 2]] + 0.001)):
                                    self.last_stamp_contact = dict(
                                        point_world=np.asarray(point.position).tolist(),
                                        point_tea_local=a.tolist(), point_stamp_local=b.tolist(),
                                        impulse=np.asarray(point.impulse).tolist(),
                                        face_normal=face_normal.tolist(), stamp_normal=end_normal.tolist())
                                    stamping = True
                                    break
                            if stamping:
                                break
                self.counts['stamp'] = self.counts['stamp'] + 1 if stamping else 0
                observed = self.counts['stamp'] >= 3
            else:
                observed = (
                    self.events['stamped'] and air and north and not south_any and stamp_held
                    and not tea_stamp_contact
                    and np.linalg.norm(self.stamp.get_pose().p - tea_pose.p) > 0.13
                )
            if observed and not self.events[event]:
                self.events[event] = True
                self.event_steps[event] = self.physics_steps
                self.event_evidence[event] = dict(
                    tea_position=tea_pose.p.tolist(), clearance=clearance
                )
                if event == 'stamped':
                    self.event_evidence[event]['contact'] = deepcopy(self.last_stamp_contact)
        body = self.tea_box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        target = self.target.get_pose().p
        settled = (
            all(self.events.values()) and tea_target_contact
            and np.all(np.abs(self.tea_world_corners[:, :2] - target[:2]) < [0.085, 0.075])
            and np.linalg.norm(body.linear_velocity) < 0.02
            and np.linalg.norm(body.angular_velocity) < 0.2
            and not touching['tea']['north'] and not south_any
            and not touching['stamp']['south'] and not touching['stamp']['north']
            and all(robot.get_left_gripper_val() > 0.8 and robot.get_right_gripper_val() > 0.8
                    for robot in (self.north_robot, self.south_robot))
        )
        self.counts['settled'] = self.counts['settled'] + 1 if settled else 0
        return self.counts['settled'] >= 50


__all__ = ['stamp_box']
