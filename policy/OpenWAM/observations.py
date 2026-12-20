"""NumPy-only south observation contract shared by local and RPC evaluation."""
import numpy as np


def encode_observation(observation):
    if 'images' in observation:
        images, state = observation['images'], observation['state']
    else:
        cameras = observation['observation']
        images = {}
        for source, alias, target in (
            ('south_head_camera', 'head_camera', 'head_camera'),
            ('south_fl_wrist_camera', 'left_camera', 'left_wrist_camera'),
            ('south_fr_wrist_camera', 'right_camera', 'right_wrist_camera')):
            images[target] = cameras[source if source in cameras else alias]['rgb']
        states = observation['joint_state']
        if 'south_robot' in states:
            south = states['south_robot']
            state = np.concatenate([np.asarray(south[key]).reshape(-1) for key in
                                    ('fl_arm', 'fl_gripper', 'fr_arm', 'fr_gripper')])
        else:
            state = states['vector']
    state = np.asarray(state, dtype=np.float32).copy()
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f'Expected actual south joint state [14], got {state.shape}')
    checked = {}
    for key in ('head_camera', 'left_wrist_camera', 'right_wrist_camera'):
        image = np.asarray(images[key])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f'Expected uint8 HWC RGB: {key}')
        checked[key] = image
    return dict(images=checked, state=state, prompt=observation.get('prompt', ''))
