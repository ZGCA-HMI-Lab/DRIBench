"""South robot OpenVLA-OFT adapter; model dependencies are loaded lazily."""
import os
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np

from .south_obs import encode_obs, execute_actions, validate_actions


@dataclass
class InferenceConfig:
    pretrained_checkpoint: str
    use_l1_regression: bool = True
    use_diffusion: bool = False
    use_film: bool = True
    use_lora: bool = True
    use_proprio: bool = True
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    num_images_in_input: int = 3
    center_crop: bool = True
    unnorm_key: str = 'aloha_robotwin_south_all'
    num_open_loop_steps: int = 8
    lora_rank: int = 32

    def __post_init__(self):
        if not self.pretrained_checkpoint or not self.unnorm_key:
            raise ValueError('checkpoint_path and unnorm_key are required')
        if not 1 <= self.num_open_loop_steps <= 25:
            raise ValueError('num_open_loop_steps must be in [1, 25]')
        if self.num_images_in_input != 3 or not self.use_proprio:
            raise ValueError('The south adapter requires three images and proprioception')
        if not self.use_l1_regression or self.use_diffusion:
            raise ValueError('The south adapter currently supports L1 regression')
        if self.load_in_8bit and self.load_in_4bit:
            raise ValueError('Choose at most one quantization mode')


class Model:
    def __init__(self, cfg):
        # RPC argv has no robot name. Set the platform before any prismatic import.
        platform = os.environ.setdefault('OPENVLA_ROBOT_PLATFORM', 'ALOHA')
        if platform.upper() != 'ALOHA':
            raise ValueError('South evaluation requires OPENVLA_ROBOT_PLATFORM=ALOHA')
        from prismatic.vla.constants import ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK
        if (ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK) != (14, 14, 25):
            raise RuntimeError('prismatic was imported with incompatible robot constants')
        from experiments.robot.openvla_utils import (
            get_vla, get_processor, get_action_head, get_proprio_projector, get_vla_action,
        )
        self.cfg = cfg
        self._get_vla_action = get_vla_action
        self.vla = get_vla(cfg)
        stats = self.vla.norm_stats.get(cfg.unnorm_key)
        if stats is None:
            raise ValueError(f'Unknown unnorm_key {cfg.unnorm_key!r}; available: {list(self.vla.norm_stats)}')
        for key in ('action', 'proprio'):
            for bound in ('min', 'max'):
                values = np.asarray(stats[key][bound])
                if values.shape != (14,) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid {key}/{bound} statistics; expected finite (14,)')
            if np.any(np.asarray(stats[key]['min']) > np.asarray(stats[key]['max'])):
                raise ValueError(f'Invalid bounds for {key}')
        self.processor = get_processor(cfg)
        self.action_head = get_action_head(cfg, self.vla.llm_dim)
        self.proprio_projector = get_proprio_projector(cfg, self.vla.llm_dim, PROPRIO_DIM)

    def predict(self, observation):
        # get_vla_action normalizes state in-place; keep the caller's state intact.
        obs = dict(observation)
        obs['state'] = np.asarray(obs['state'], dtype=np.float32).copy()
        if obs['state'].shape != (14,) or not np.isfinite(obs['state']).all():
            raise ValueError('Expected finite state (14,)')
        if not isinstance(obs.get('instruction'), str) or not obs['instruction'].strip():
            raise ValueError('A nonempty task instruction is required')
        actions = self._get_vla_action(
            cfg=self.cfg, vla=self.vla, processor=self.processor, obs=obs,
            task_label=obs['instruction'].lower(), action_head=self.action_head,
            proprio_projector=self.proprio_projector, use_film=self.cfg.use_film,
        )
        return validate_actions(actions, expected_steps=25)[:self.cfg.num_open_loop_steps]

    def get_action(self, observation):
        return self.predict(encode_obs(observation))

    def predict_rpc(self, observation):
        # Small action chunks use native JSON numbers across environments. This
        # avoids exposing an encoded ndarray dictionary to the simulator.
        return self.predict(observation).tolist()


def get_model(usr_args):
    config = {key: usr_args[key] for key in InferenceConfig.__dataclass_fields__ if key in usr_args}
    config['pretrained_checkpoint'] = usr_args['checkpoint_path']
    if config['pretrained_checkpoint']:
        metadata = Path(config['pretrained_checkpoint']) / 'training_mode.json'
        if metadata.is_file():
            mode = json.loads(metadata.read_text())
            for key in ('use_lora', 'use_film', 'use_proprio', 'num_images_in_input'):
                if key in usr_args and usr_args[key] != mode[key]:
                    raise ValueError(f'{key} conflicts with checkpoint training_mode.json')
                config[key] = mode[key]
    return Model(InferenceConfig(**config))


def reset_model(model=None):
    # Each request supplies all inputs; no chunk queue or history is shared by sessions.
    pass


def eval(TASK_ENV, model, observation):
    request = encode_obs(observation, TASK_ENV.get_instruction())
    execute_actions(TASK_ENV, model.predict(request))
