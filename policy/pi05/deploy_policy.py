"""South robot observation and control adapter for pi0.5."""
import numpy as np


def encode_obs(observation):
    cameras = observation['observation']
    names = [('south_head_camera', 'head_camera'),
             ('south_fr_wrist_camera', 'right_camera'),
             ('south_fl_wrist_camera', 'left_camera')]
    images = [cameras[source if source in cameras else alias]['rgb'] for source, alias in names]
    states = observation['joint_state']
    if 'south_robot' in states:
        south = states['south_robot']
        state = np.concatenate([np.asarray(south[name]).reshape(-1) for name in
                                ('fl_arm', 'fl_gripper', 'fr_arm', 'fr_gripper')])
    else:
        state = np.asarray(states['vector'])
    state = state.astype(np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError(f'Invalid south joint_state: {state.shape}')
    return images, state


def get_model(usr_args):
    from .pi_model import PI0
    return PI0(usr_args['train_config_name'], usr_args['model_name'],
               usr_args['checkpoint_id'], usr_args['pi0_step'])


def eval(TASK_ENV, model, observation):
    images, state = encode_obs(observation)
    actions = model.predict({'images': images, 'state': state, 'prompt': TASK_ENV.get_instruction()})
    for action in actions:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action)


def reset_model(model):
    model.reset_obsrvationwindows()
