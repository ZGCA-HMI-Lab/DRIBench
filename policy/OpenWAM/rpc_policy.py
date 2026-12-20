"""Official OpenWAM engine exposed through DRIBench's shared model RPC service."""
from pathlib import Path

import numpy as np

from .observations import encode_observation


class SouthRPCPolicy:
    def __init__(self, server, replan_steps=8, seed=42):
        from openwam.deploy.obs_preprocess import ObsPreprocessor
        self.engine = server.engine
        self.preprocessor = ObsPreprocessor.from_cfg(server.cfg, self.engine)
        self.replan_steps = int(replan_steps)
        if not 1 <= self.replan_steps <= 32:
            raise ValueError('replan_steps must be in [1,32]')
        self.seed = int(seed)

    def predict(self, observation):
        from PIL import Image
        from openwam.dataloader.transforms.multiview import format_prompt_for_inference
        packet = encode_observation(observation)
        sizes = {'head_camera': (320, 256), 'left_wrist_camera': (160, 128), 'right_wrist_camera': (160, 128)}
        packet['images'] = {key: Image.fromarray(image).resize(sizes[key], Image.Resampling.LANCZOS)
                            for key, image in packet['images'].items()}
        packet['prompt'] = format_prompt_for_inference(packet['prompt'])
        processed = self.preprocessor.preprocess(packet)
        # Never retain an episode's action queue or visual history in a server
        # shared by two simulator clients. Text embeddings are prompt-keyed.
        self.engine._vace_cache.clear()
        result = self.engine.generate(dict(first_frame_image=[processed['image']],
            prompt=processed['prompt'], proprio=processed['state'], seed=self.seed, tiled=False))
        actions = result['actions']
        if hasattr(actions, 'detach'):
            actions = actions.detach().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (32, 14) or not np.isfinite(actions).all():
            raise ValueError(f'Expected 32 finite physical joint actions, got {actions.shape}')
        return actions[:self.replan_steps].copy()

    def reset(self):
        # predict is request-local; a second client's reset cannot discard
        # pending actions held by the first simulator.
        pass


def get_model(usr_args):
    import openwam
    from omegaconf import OmegaConf
    from openwam.deploy.server import build_server_from_config
    expected = Path(__file__).resolve().parent / 'openwam/__init__.py'
    if Path(openwam.__file__).resolve() != expected:
        raise RuntimeError(f'Wrong OpenWAM source: {openwam.__file__}')
    path = Path(usr_args['checkpoint_path']).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Expected a pinned checkpoint file from eval_multi_gpu.py: {path}')
    deploy_cfg = OmegaConf.create(dict(
        inference=dict(denoise_steps=int(usr_args.get('num_inference_steps', 10)),
                       denoise_mode='sync', inference_mode='sync', cfg_scale=1.0),
        optimization=dict(decode_video=False, dit_cache=dict(enabled=False),
                          compile=dict(enabled=bool(usr_args.get('compile_enabled', False))),
                          prompt_embed_cache=dict(enabled=True, maxsize=32))))
    print(f'Loading OpenWAM evaluation checkpoint: {path}', flush=True)
    server = build_server_from_config(deploy_cfg, str(path.parent),
        device=usr_args.get('device', 'cuda:0'), ckpt_name=path.name)
    contract = server.engine.architecture.repr_contract
    if contract.get('dataset_type') != 'robotwin_south' or contract.get('action_dim') != 14:
        raise ValueError(f'Wrong OpenWAM checkpoint representation: {contract}')
    print(f'OpenWAM evaluation checkpoint: {path}', flush=True)
    return SouthRPCPolicy(server, usr_args.get('replan_steps', 8), usr_args.get('inference_seed', 42))


def reset_model(model):
    model.reset()
