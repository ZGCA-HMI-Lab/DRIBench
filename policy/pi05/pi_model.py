"""Local pi0.5 inference for the south robot, isolated from the simulator env."""
from pathlib import Path
import time

import numpy as np
from openpi.policies import policy_config
from openpi.training import config


class PI0:
    def __init__(self, train_config_name, model_name, checkpoint_id, pi0_step):
        checkpoint = (Path(__file__).resolve().parent / 'checkpoints' /
                      train_config_name / model_name / str(checkpoint_id))
        if not (checkpoint / 'params/_METADATA').is_file():
            raise FileNotFoundError(f'Missing trained parameters: {checkpoint}')
        train_config = config.get_config(train_config_name)
        print(f'Loading pi0.5 checkpoint: {checkpoint}', flush=True)
        self.policy = policy_config.create_trained_policy(train_config, checkpoint)
        self.pi0_step = int(pi0_step)
        if not 1 <= self.pi0_step <= train_config.model.action_horizon:
            raise ValueError('pi0_step must be within the trained action horizon')
        self.observation_window = None
        self.instruction = None
        self.inference_count = 0
        print(f'Loaded pi0.5 checkpoint: {checkpoint}', flush=True)

    def set_language(self, instruction):
        self.instruction = str(instruction)

    def update_observation_window(self, img_arr, state):
        # Preserve the legacy array order: head, right wrist, left wrist.
        self.observation_window = {
            'state': np.asarray(state, dtype=np.float32),
            'images': {name: np.moveaxis(np.asarray(image, dtype=np.uint8), -1, 0)
                       for name, image in zip(('cam_high', 'cam_right_wrist', 'cam_left_wrist'), img_arr)},
            'prompt': self.instruction,
        }
        if self.observation_window['state'].shape != (14,):
            raise ValueError('pi0.5 south state must have 14 dimensions')

    def get_action(self):
        if self.observation_window is None:
            raise RuntimeError('Update observation before inference')
        started = time.monotonic()
        actions = np.asarray(self.policy.infer(self.observation_window)['actions'], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
            raise ValueError(f'Invalid south action chunk: {actions.shape}')
        self.inference_count += 1
        if self.inference_count == 1 or self.inference_count % 20 == 0:
            print(f'pi0.5 inference {self.inference_count}: {time.monotonic() - started:.3f}s, '
                  f'actions={actions.shape}, execute={self.pi0_step}', flush=True)
        return actions

    def predict(self, observation):
        self.set_language(observation['prompt'])
        self.update_observation_window(observation['images'], observation['state'])
        return self.get_action()[:self.pi0_step]

    def reset_obsrvationwindows(self):
        self.observation_window = None
        self.instruction = None
        self.inference_count = 0
