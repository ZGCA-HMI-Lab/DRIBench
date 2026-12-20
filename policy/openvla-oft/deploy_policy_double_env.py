"""Simulator-side OpenVLA-OFT RPC adapter; requires only NumPy."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('_oft_south_obs', Path(__file__).with_name('south_obs.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def eval(TASK_ENV, model, observation):
    before = TASK_ENV.take_action_cnt
    request = module.encode_obs(observation, TASK_ENV.get_instruction())
    actions = model.call(func_name='predict_rpc', obs=request)
    module.execute_actions(TASK_ENV, actions)
    if before == 0 or before // 100 != TASK_ENV.take_action_cnt // 100:
        print(f'OpenVLA-OFT south actions: {TASK_ENV.take_action_cnt}/{TASK_ENV.step_lim}', flush=True)
