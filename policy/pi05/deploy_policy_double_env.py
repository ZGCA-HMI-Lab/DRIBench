"""Simulator-side pi0.5 RPC adapter; no JAX or training dependencies."""
import importlib.util
from pathlib import Path

# Load only the NumPy observation adapter, without importing the policy package.
spec = importlib.util.spec_from_file_location('_pi05_south_obs', Path(__file__).with_name('deploy_policy.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def eval(TASK_ENV, model, observation):
    before = TASK_ENV.take_action_cnt
    images, state = module.encode_obs(observation)
    actions = model.call(func_name='predict', obs={
        'images': images, 'state': state, 'prompt': TASK_ENV.get_instruction(),
    })
    for action in actions:
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
        TASK_ENV.take_action(action)
    if before == 0 or before // 100 != TASK_ENV.take_action_cnt // 100:
        print(f'pi0.5 south actions: {TASK_ENV.take_action_cnt}/{TASK_ENV.step_lim}', flush=True)
