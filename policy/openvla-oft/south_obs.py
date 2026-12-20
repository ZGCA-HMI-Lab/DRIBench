"""NumPy-only observation contract shared by local and RPC evaluation."""
import numpy as np


def encode_obs(observation, instruction=None):
    cameras = observation['observation']
    result = {}
    # Insertion order is the training order used by get_vla_action.
    for target, source, alias in (
        ('full_image', 'south_head_camera', 'head_camera'),
        ('left_wrist_image', 'south_fl_wrist_camera', 'left_camera'),
        ('right_wrist_image', 'south_fr_wrist_camera', 'right_camera'),
    ):
        image = np.asarray(cameras[source if source in cameras else alias]['rgb'])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f'{source} must be uint8 HWC RGB, got {image.shape}/{image.dtype}')
        result[target] = image
    states = observation['joint_state']
    if 'south_robot' in states:
        south = states['south_robot']
        state = np.concatenate([np.asarray(south[key]).reshape(-1) for key in
                                ('fl_arm', 'fl_gripper', 'fr_arm', 'fr_gripper')])
    else:
        state = np.asarray(states['vector'])
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f'Expected finite south joint_state (14,), got {state.shape}')
    instruction = instruction if instruction is not None else observation.get('language')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('A nonempty task instruction is required')
    result.update(state=state, instruction=instruction)
    return result


def validate_actions(actions, expected_steps=None):
    actions = np.asarray(actions, dtype=np.float32)
    if (actions.ndim != 2 or actions.shape[1] != 14 or not 1 <= len(actions) <= 25
            or not np.isfinite(actions).all()):
        raise ValueError(f'Expected finite action chunk (1..25, 14), got {actions.shape}')
    if expected_steps is not None and len(actions) != expected_steps:
        raise ValueError(f'Expected {expected_steps} actions, got {len(actions)}')
    return actions


def execute_actions(task_env, actions):
    for action in validate_actions(actions):
        if task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim:
            break
        task_env.take_action(action)
