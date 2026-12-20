"""RoboTwin south deployment, using the official FastWAM implementation."""
from pathlib import Path

import numpy as np

from .experiments.robotwin.fastwam_policy import deploy_policy as upstream
from fastwam.datasets.lerobot.south_dataset import build_south_image, encode_south_observation


class SouthPolicy(upstream.WorldActionRobotWinPolicy):
    def predict(self, observation):
        # Each RPC carries its own observation and instruction. Keep action queues
        # in simulator clients so concurrent tasks cannot consume each other's actions.
        actions = self._infer_action_chunk(observation, observation["prompt"])
        return actions[:self.replan_steps].copy()

    def step(self, task_env, observation):
        super().step(task_env, observation)
        interval = getattr(self, "progress_every", 0)
        if interval > 0 and self.step_count % interval == 0:
            print(f"FastWAM south actions: {self.step_count}/{task_env.step_lim}", flush=True)

    def _build_robotwin_image_tensor(self, observation):
        return build_south_image(observation).to(device=self.model.device, dtype=self.model.torch_dtype)

    def _infer_action_chunk(self, observation, instruction):
        actions = super()._infer_action_chunk(encode_obs(observation), instruction)
        if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite absolute joint actions [T,14], got {actions.shape}")
        return actions


def encode_obs(observation):
    if observation is None:
        return None
    encoded = encode_south_observation(observation)
    # RPC arrays are views over immutable bytes; normalization expects a writable tensor.
    encoded["joint_action"]["vector"] = encoded["joint_action"]["vector"].copy()
    return encoded


def get_model(usr_args):
    import fastwam
    expected = Path(__file__).resolve().parent / "src/fastwam/__init__.py"
    if Path(fastwam.__file__).resolve() != expected:
        raise RuntimeError(f"Wrong FastWAM source: {fastwam.__file__}; use script/eval_single_gpu.py --policy Fastwam")
    args = dict(usr_args)
    checkpoint = args.get("checkpoint_path")
    if not checkpoint or not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Missing FastWAM checkpoint_path: {checkpoint}")
    args["ckpt_setting"] = str(Path(checkpoint).resolve())
    # Keep the upstream factory and lifecycle; specialize only south observations.
    model = upstream.get_model(args, policy_class=SouthPolicy)
    model.progress_every = int(args.get("progress_every", 100))
    model.execute_chunk = upstream._parse_bool(args.get("execute_chunk", True))
    return model


def eval(TASK_ENV, model, observation):
    model.step(TASK_ENV, observation)
    # The outer evaluator renders once per callback. Buffered actions have no
    # observation dependency, so execute the remaining replan window here.
    while getattr(model, "execute_chunk", True) and model.pending_actions:
        if getattr(TASK_ENV, "eval_success", False):
            break
        limit = getattr(TASK_ENV, "step_lim", None)
        if limit is not None and TASK_ENV.take_action_cnt >= limit:
            break
        model.step(TASK_ENV, None)


def reset_model(model):
    model.reset()
