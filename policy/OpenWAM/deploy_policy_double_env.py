"""Simulator-side OpenWAM RPC adapter. Requires only NumPy, not torch."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('_openwam_south_observations', Path(__file__).with_name('observations.py'))
observations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observations)


def eval(TASK_ENV, model, observation):
    before = TASK_ENV.take_action_cnt
    packet = observations.encode_observation(observation)
    packet['prompt'] = TASK_ENV.get_instruction()
    actions = np.asarray(model.call(func_name='predict', obs=packet), dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 14 or not len(actions) or not np.isfinite(actions).all():
        raise ValueError(f'Expected finite OpenWAM physical joint actions [T,14], got {actions.shape}')
    for action in actions:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action, action_type='qpos')
    if before == 0 or before // 100 != TASK_ENV.take_action_cnt // 100:
        print(f'OpenWAM south actions: {TASK_ENV.take_action_cnt}/{TASK_ENV.step_lim}', flush=True)
