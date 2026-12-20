"""Physical south-to-north mug handover followed by handle suspension."""
from functools import partial

import numpy as np
import sapien

from .base_task import Base_Task
from ..utils import create_actor


class hanging_mug(Base_Task):
    def setup_demo(self, **kwargs):
        self._monitor_ready = False
        self.options = kwargs
        self.events = dict(south_lifted=False, north_received=False)
        self.shared_steps = 0
        # Base_Task calls this observer after each physics step, including replay.
        self._after_simulation_step = partial(self.check_success, update=True)
        super()._init_task_env_(**kwargs)
        self.info['layout'] = self.layout
        self._robot_links = set()
        for robot in (self.south_robot, self.north_robot):
            for entity in (robot.left_entity, robot.right_entity):
                self._robot_links.update(entity.get_links())
        self._finger_groups = {
            (side, arm): {joint.child_link for joint, *_ in getattr(robot, f'{arm}_gripper')}
            for side, robot in (('south', self.south_robot), ('north', self.north_robot))
            for arm in ('left', 'right')
        }
        self._monitor_ready = True

    def load_actors(self):
        # Actor creation adds table_z_bias; use the unshifted table height here.
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        seed = int(self.options.get('seed', 0))
        bounds = np.asarray(self.options.get('mug_abs_x_range', [0.08, 0.12]), dtype=float)
        if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or (not 0 < bounds[0] <= bounds[1]):
            raise ValueError('mug_abs_x_range must contain two positive, ordered finite bounds')
        y_bounds = np.asarray(self.options.get('mug_y_range', [-0.19, -0.15]), dtype=float)
        if y_bounds.shape != (2,) or not np.all(np.isfinite(y_bounds)) or (not y_bounds[0] <= y_bounds[1] < 0):
            raise ValueError('mug_y_range must contain two ordered finite bounds on the south side')
        rng = np.random.default_rng(seed)
        sign = int(rng.choice([-1, 1]))
        self.mug_position = np.asarray(self.options.get('mug_position', [sign * rng.uniform(*bounds), rng.uniform(*y_bounds), table_z]), dtype=float)
        if self.mug_position.shape != (3,) or not np.all(np.isfinite(self.mug_position)) or self.mug_position[0] == 0:
            raise ValueError('mug_position must have finite xyz coordinates and a nonzero x')
        self.side_sign = 1 if self.mug_position[0] > 0 else -1
        (self.south_arm, self.north_arm) = ('right', 'left') if self.side_sign > 0 else ('left', 'right')
        # Preserve the original handover height independently of the scene bias.
        self.handover_position = [0.1 * self.side_sign, 0.04, table_z + 0.139]
        self.rack_position = self.options.get('rack_position', [0.0, 0.15, table_z])
        self.rack_quaternion = self.options.get('rack_quaternion', [0.5, 0.5, -0.5, -0.5])
        self.south_contact_ids = self.options.get('south_contact_ids', [1] if self.side_sign > 0 else [0])
        self.north_contact_ids = self.options.get('north_contact_ids', [3] if self.side_sign > 0 else [5])
        self.layout = dict(seed=seed, mug_position=self.mug_position.tolist(), rack_position=list(self.rack_position), rack_quaternion=list(self.rack_quaternion), mug_abs_x_range=bounds.tolist(), mug_y_range=y_bounds.tolist(), south_arm=self.south_arm, north_arm=self.north_arm, handover_position=self.handover_position, south_contact_ids=self.south_contact_ids, north_contact_ids=self.north_contact_ids)
        for robot in (self.south_robot, self.north_robot):
            for entity in {robot.left_entity, robot.right_entity}:
                entity.solver_position_iterations = self.options.get('solver_position_iterations', 32)
                entity.solver_velocity_iterations = self.options.get('solver_velocity_iterations', 8)
        for (robot, arm) in ((self.south_robot, self.south_arm), (self.north_robot, self.north_arm)):
            for (joint, *_) in getattr(robot, f'{arm}_gripper'):
                for shape in joint.child_link.collision_shapes:
                    shape.patch_radius = 0.006
                    shape.min_patch_radius = 0.003
        setattr(self.south_robot, f'{self.south_arm}_rotate_lim', self.options.get('south_rotate_lim', [0.0, 0.0]))
        setattr(self.north_robot, f'{self.north_arm}_rotate_lim', self.options.get('north_rotate_lim', [0.7, 0.7]))
        if 'north_grasp_towards' in self.options:
            setattr(self.north_robot, f'{self.north_arm}_grasp_towards', np.asarray(self.options['north_grasp_towards']))
        self.mug = create_actor(self, pose=sapien.Pose(self.mug_position, self.options.get('mug_quaternion', [0.7071068, 0.7071068, 0, 0])), modelname='039_mug', model_id=0, convex=True)
        self.mug.set_name('handover_mug')
        self.rack = create_actor(self, pose=sapien.Pose(self.rack_position, self.rack_quaternion), modelname='040_rack', model_id=0, convex=True, is_static=True)
        self.rack.set_name('hanging_rack')
        for actor in (self.mug, self.rack):
            self.add_prohibit_area(actor, padding=0.08)
        body = self.mug.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.solver_position_iterations = self.options.get('solver_position_iterations', 32)
        body.solver_velocity_iterations = self.options.get('solver_velocity_iterations', 8)
        # Collision vertices measure physical clearance when the mug tilts.
        self.corners = np.concatenate([np.asarray(shape.vertices) * shape.scale @ shape.local_pose.to_transformation_matrix()[:3, :3].T + shape.local_pose.p for shape in body.collision_shapes])
        rack_body = self.rack.actor.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
        fp = np.asarray(self.rack.config['functional_matrix'][0], dtype=float)
        fp_position = fp[:3, 3] * self.rack.config['scale']
        self._hook_shapes = set()
        for shape in rack_body.collision_shapes:
            vertices = np.asarray(shape.vertices) * shape.scale @ shape.local_pose.to_transformation_matrix()[:3, :3].T + shape.local_pose.p
            if np.min(np.linalg.norm(vertices - fp_position, axis=1)) < 0.025:
                self._hook_shapes.add(shape)
        if len(self._hook_shapes) != 1:
            raise ValueError('Expected the existing rack tip to identify exactly one hook collision shape')

    def play_once(self):
        (s, n) = (self.south_robot, self.north_robot)
        (sa, na) = (self.south_arm, self.north_arm)
        self.info['info'] = {'{A}': '039_mug/base0', '{B}': '040_rack/base0'}
        self.move(self.move_by_displacement(na, z=0.15, robot=n), robot=n)
        if not self.plan_success:
            return self.info
        south_dis = self.options.get('south_grasp_dis', 0.0)
        self.move(self.grasp_actor(self.mug, sa, contact_point_id=self.south_contact_ids, pre_grasp_dis=0.06, grasp_dis=south_dis, robot=s), robot=s)
        if not self.plan_success:
            return self.info
        self.move(self.move_by_displacement(sa, z=self.options.get('lift_height', 0.08), constraint_pose=[1, 1, 1, 0, 0, 0], robot=s), robot=s)
        if not self.plan_success:
            return self.info
        if not self.events['south_lifted']:
            return self.info
        target = self.handover_position
        self.move(self.place_actor(self.mug, sa, target_pose=[*target, 1, 0, 0, 0], constrain='align', pre_dis=0.0, dis=0.0, is_open=False, robot=s), robot=s)
        if not self.plan_success:
            return self.info
        if not self.check_success(probe='south_grip') or not self.check_success(probe='airborne'):
            return self.info
        body = self.mug.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        for _ in range(8):
            self._robot_delay(s, 25)
            if np.linalg.norm(body.linear_velocity) < 0.02 and np.linalg.norm(body.angular_velocity) < 0.2:
                break
        north_ids = self.north_contact_ids
        north_dis = self.options.get('north_grasp_dis', -0.025)
        (_, _, approach_actions) = self.grasp_actor(self.mug, na, contact_point_id=north_ids, pre_grasp_dis=0.06, grasp_dis=north_dis, robot=n)
        self.move((n, na, approach_actions[:-1]), robot=n)
        if not self.plan_success:
            return self.info
        self._robot_delay(s, 25)
        self.move(self.grasp_actor(self.mug, na, contact_point_id=north_ids, pre_grasp_dis=north_dis, grasp_dis=north_dis, robot=n), robot=n)
        if not self.plan_success:
            return self.info
        for _ in range(self.options.get('handover_hold_iterations', 2)):
            for (side, robot, arm) in (('south', s, sa), ('north', n, na)):
                self.move(self.move_to_pose(arm, self.get_arm_pose(arm, robot=robot), robot=robot), robot=robot)
                if not self.plan_success:
                    return self.info
        for _ in range(25):
            self._robot_delay(n, 25)
            if self.shared_steps * self.scene.get_timestep() >= 0.04 and self.check_success(probe='south_grip') and self.check_success(probe='north_grip'):
                break
        else:
            return self.info
        self.move(self.open_gripper(sa, pos=self.options.get('south_release_pos', 0.6), robot=s), robot=s)
        if not self.plan_success:
            return self.info
        self.move(self.move_by_displacement(sa, x=-0.03 * self.side_sign, z=0.05, constraint_pose=[1, 1, 1, 0, 0, 0], robot=s), robot=s)
        if not self.plan_success:
            return self.info
        retreat = self.options.get('south_retreat_xy', [-0.1 * self.side_sign, -0.25])
        self.move(self.move_by_displacement(sa, x=retreat[0], y=retreat[1], z=-0.05, constraint_pose=[1, 1, 1, 0, 0, 0], robot=s), robot=s)
        if not self.plan_success:
            return self.info
        if not self.events['north_received'] or (not self.check_success(probe='north_grip')):
            return self.info
        align_axis = self.options.get('hang_align_axis', [float(self.side_sign), 0.0, 2.0])
        constrain = self.options.get('hang_constraint', 'align')
        transport_constrain = self.options.get('hang_transport_constraint', 'free')
        approach_dis = self.options.get('hang_pre_dis', 0.09)
        orient_dis = min(0.04, approach_dis)
        target = self.rack.get_functional_point(0, 'pose')
        pre_axis = 'fp'
        if self.options.get('hang_reverse_normal', self.side_sign > 0):
            target = target * sapien.Pose(q=[0, 0, 1, 0])
            pre_axis = [0.0, 0.0, -1.0]
        self.move(self.move_by_displacement(na, z=0.05, constraint_pose=[1, 1, 1, 0, 0, 0], robot=n), robot=n)
        if not self.plan_success:
            return self.info
        orient_target = sapien.Pose(target.p + np.array([0.18 * self.side_sign, 0.0, 0.0]), target.q)
        self.move(self.place_actor(self.mug, na, target_pose=orient_target, functional_point_id=0, constrain=constrain, pre_dis=orient_dis, dis=orient_dis, actor_axis=[0, 1, 0], align_axis=align_axis, pre_dis_axis=pre_axis, is_open=False, robot=n), robot=n)
        if not self.plan_success:
            return self.info
        self._robot_delay(n, 40)
        shaft = self.rack.get_functional_point(0, 'matrix')[:3, 2]
        clearance = -(approach_dis - orient_dis) * shaft
        self.move(self.move_by_displacement(na, x=clearance[0], y=clearance[1], z=clearance[2], constraint_pose=[1, 1, 1, 0, 0, 0], robot=n), robot=n)
        if not self.plan_success:
            return self.info
        self.move(self.place_actor(self.mug, na, target_pose=target, functional_point_id=0, constrain=transport_constrain, pre_dis=approach_dis, dis=approach_dis, actor_axis=[0, 1, 0], align_axis=align_axis, pre_dis_axis=pre_axis, is_open=False, robot=n), robot=n)
        if not self.plan_success:
            return self.info
        self._robot_delay(n, 40)
        self.move(self.place_actor(self.mug, na, target_pose=target, functional_point_id=0, constrain=transport_constrain, pre_dis=0.04, dis=self.options.get('hang_dis', -0.035), actor_axis=[0, 1, 0], align_axis=align_axis, pre_dis_axis=pre_axis, is_open=False, robot=n), robot=n)
        if not self.plan_success:
            return self.info
        for _ in range(25):
            self._robot_delay(n, 25)
            if np.linalg.norm(body.linear_velocity) < 0.015 and np.linalg.norm(body.angular_velocity) < 0.15:
                break
        self.move(self.open_gripper(na, pos=self.options.get('north_release_pos', 0.6), robot=n), robot=n)
        if not self.plan_success:
            return self.info
        self.move(self.move_by_displacement(na, z=self.options.get('north_retreat_distance', 0.03), move_axis='arm', robot=n), robot=n)
        if not self.plan_success:
            return self.info
        self.move(self.open_gripper(na, robot=n), robot=n)
        if not self.plan_success:
            return self.info
        for _ in range(8):
            self._robot_delay(n, 125)
            if self.check_success():
                break
        return self.info

    def check_success(self, update=False, probe=None):
        if not self._monitor_ready:
            return False
        # Count real contacts and distinguish the two robots by physical bodies.
        contacts = []
        for contact in self.get_step_contacts():
            points = [point for point in contact.points
                      if point.separation <= 0.0015 and np.linalg.norm(point.impulse) > 1e-7]
            if points and any(body.entity == self.mug.actor for body in contact.bodies):
                contacts.append((contact, points))
        touched = {contact.bodies[1 - index] for contact, _ in contacts for index in (0, 1)
                   if contact.bodies[index].entity == self.mug.actor}
        south_fingers = self._finger_groups['south', self.south_arm]
        north_fingers = self._finger_groups['north', self.north_arm]
        south = bool(south_fingers) and south_fingers <= touched
        north = bool(north_fingers) and north_fingers <= touched
        pose = self.mug.get_pose()
        table_z = round(float(self.table.get_pose().p[2] - self.table_z_bias), 6) + 0.001
        clearance = float((self.corners @ pose.to_transformation_matrix()[:3, :3].T + pose.p)[:, 2].min()
                          - table_z - self.table_z_bias)
        off_table = clearance > 0.005 and not any(body.entity.name == 'table' for body in touched)
        air = off_table and clearance > 0.025 and not any(body.entity == self.rack.actor for body in touched)
        if probe is not None:
            return {'south_grip': south, 'north_grip': north, 'airborne': air}[probe]
        if update:
            # Record pickup followed by receipt; neither needs a duration threshold.
            self.events['south_lifted'] |= air and south
            self.events['north_received'] |= self.events['south_lifted'] and air and north
            # This counter only preserves the existing trajectory's release timing.
            shared = air and abs(pose.p[1]) < 0.12 and south and north
            self.shared_steps = self.shared_steps + 1 if shared else 0
        if not all(self.events.values()) or not off_table or touched & self._robot_links:
            return False
        body = self.mug.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if np.linalg.norm(body.linear_velocity) >= 0.02 or np.linalg.norm(body.angular_velocity) >= 0.2:
            return False
        # The released mug must be supported by its handle on the existing hook.
        handle = self.mug.get_functional_point(0, 'matrix')
        for contact, points in contacts:
            if {body.entity for body in contact.bodies} != {self.mug.actor, self.rack.actor}:
                continue
            rack_index = 0 if contact.bodies[0].entity == self.rack.actor else 1
            if contact.shapes[rack_index] not in self._hook_shapes:
                continue
            for point in points:
                local = handle[:3, :3].T @ (point.position - handle[:3, 3])
                if -0.008 < local[0] < 0.035 and abs(local[1]) < 0.045 and abs(local[2]) < 0.014:
                    return True
        return False
